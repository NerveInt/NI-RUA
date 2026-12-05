"""RoboDojo 尾期 MP4 视频独立编码模块。

将原本在 Isaac Sim Worker 进程内同步执行的 ffmpeg 编码拆出，支持：
1. Worker 侧快速封存 `video_job.json` 作业清单，立即释放 GPU/仿真槽位；
2. 独立子进程或 `python -m ni_rua.robot.backends.robodojo.video_encode` 在后台 CPU 完成编码；
3. 编码真实通过 ffprobe 核验后才写 `video.json`、`observer.video_exported` 与 `artifact_complete_at`，
   编码失败如实记录错误，绝不伪造 `artifact_complete_at`。
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
from typing import Any

from ....core.storage.images import camera_path

VIDEO_JOB_SCHEMA = "ni_rua.video_job.v1"


def _load_job(job_or_path: dict[str, Any] | str | Path) -> dict[str, Any]:
    if isinstance(job_or_path, dict):
        return job_or_path
    return json.loads(Path(job_or_path).read_text())


def encode_video_job(job_or_path: dict[str, Any] | str | Path) -> dict[str, Any]:
    """按作业清单编码多相机 MP4，复现原 `save_video` 的 ffmpeg 参数、ffprobe 核验与临时帧清理语义。"""
    import cv2

    job = _load_job(job_or_path)
    recorded_frames = job.get("recorded_frames") or []
    if not recorded_frames:
        raise ValueError("no recorded frames in video job")
    directory = Path(job["output_dir"])
    directory.mkdir(parents=True, exist_ok=True)
    cameras = list(job.get("cameras") or recorded_frames[0]["cameras"])
    fps = float(job.get("fps", 5.0))
    fps_arg = str(int(fps)) if fps.is_integer() else str(fps)

    def _encode_camera(camera: dict[str, Any]) -> dict[str, Any]:
        name, width, height = camera["camera_id"], camera["width"], camera["height"]
        path = directory / f"{name}.mp4"
        log_path = directory / f"{name}.ffmpeg.log"
        command = [
            "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-n",
            "-f", "rawvideo", "-pixel_format", "bgr24", "-video_size", f"{width}x{height}", "-framerate", fps_arg,
            "-i", "pipe:0", "-an", "-c:v", "libx264", "-preset", "fast", "-crf", "18", "-threads", "2",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path),
        ]
        mapping = []
        try:
            with log_path.open("xb") as log:
                pipe_broken = False
                with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=log) as encoder:
                    try:
                        for frame in recorded_frames:
                            source = next(item for item in frame["cameras"] if item["camera_id"] == name)
                            image = cv2.imread(str(camera_path(source)))
                            if image is None or image.shape != (height, width, 3):
                                raise ValueError(f"missing or mismatched RGB frame: {camera_path(source)}")
                            encoder.stdin.write(image.tobytes())
                            mapping.append({
                                "video_frame": len(mapping),
                                "pts_s": len(mapping) / fps,
                                "sim_step": frame["sim_step"],
                                "step_domain": frame["step_domain"],
                                "sim_time_s": frame["sim_time_s"],
                                "source_rgb": str(camera_path(source)),
                                "source_retained": True,
                                "source_sha256": source.get("image_encoding", {}).get("sha256"),
                                "raw_observation_id": frame["raw_observation_id"],
                                "frame_id": source["frame_id"],
                            })
                    except BrokenPipeError:
                        pipe_broken = True
                    finally:
                        if encoder.stdin is not None:
                            try:
                                encoder.stdin.close()
                            except BrokenPipeError:
                                pipe_broken = True
                if encoder.returncode or pipe_broken:
                    raise RuntimeError(f"ffmpeg exited with status {encoder.returncode}")
                probe = json.loads(subprocess.check_output([
                    "ffprobe", "-v", "error",
                    "-select_streams", "v:0", "-count_frames",
                    "-show_entries", "stream=codec_name,pix_fmt,nb_read_frames",
                    "-of", "json", str(path),
                ], stderr=log))["streams"][0]
                if probe["codec_name"] != "h264" or probe["pix_fmt"] != "yuv420p" or int(probe["nb_read_frames"]) != len(mapping):
                    raise ValueError("encoded video codec, pixel format or frame count mismatch")
        except Exception as error:
            raise RuntimeError(f"video encoding failed: {path}; inspect {log_path}: {error}") from error
        return {
            "camera_id": name,
            "video_path": str(path),
            "frames": len(mapping),
            "fps": fps,
            "codec": "h264",
            "pixel_format": "yuv420p",
            "faststart": True,
            "encoder_log_path": str(log_path),
            "timing": "5 fps observation sequence; frame mapping carries actual nonuniform simulation times",
            "frame_mapping": mapping,
        }

    with ThreadPoolExecutor(max_workers=max(1, min(3, len(cameras)))) as pool:
        futures = [pool.submit(_encode_camera, camera) for camera in cameras]
        videos = [future.result() for future in futures]

    manifest: dict[str, Any] = {
        "audience": job.get("audience", "observer_only"),
        "data_origin": job.get("data_origin", "robodojo_runtime"),
        "videos": videos,
    }
    # 先封存已核验的视频清单，再清理仅供录屏的临时帧；正式观测帧完整保留。
    (directory / "manifest.json").write_text(json.dumps(manifest, indent=2))
    cleanup_errors = []
    for frame in recorded_frames:
        if frame.get("video_only"):
            for camera in frame["cameras"]:
                try:
                    camera_path(camera).unlink(missing_ok=True)
                except OSError as error:
                    cleanup_errors.append(dict(path=str(camera_path(camera)), error=type(error).__name__))
            try:
                camera_path(frame["cameras"][0]).parent.rmdir()
            except OSError:
                pass
    for video in videos:
        for frame in video["frame_mapping"]:
            frame["source_retained"] = Path(frame["source_rgb"]).exists()
    manifest["temporary_frame_cleanup_errors"] = cleanup_errors
    (directory / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="独立执行 RoboDojo 尾期 MP4 视频编码作业。")
    parser.add_argument("--job", required=True, help="video_job.json 路径")
    args = parser.parse_args(argv)
    encode_video_job(args.job)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
