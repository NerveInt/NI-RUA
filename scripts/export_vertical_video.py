#!/usr/bin/env python3
"""Export a 9:16 portrait (1080x1920) vertical composite video for SO-101 dual-camera runs.

Stacks the two 4:3 camera views vertically (``fixed`` overview on top, ``wrist``
close-up below) at exact 4:3 aspect ratio (1080x810 each, zero cropping), paired
with a mobile-readable native FreeType header (Model + Tokens + Cost) and bottom
timeline HUD (112 + 810 + 2 + 810 + 186 = 1920 px).

Usage::

    mamba run -n ni-rua python scripts/export_vertical_video.py RUN_DIR OUT_VERTICAL.mp4
    mamba run -n ni-rua python scripts/export_vertical_video.py RUN_DIR --preview-frame 300 --preview-out v_preview.png
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile

import numpy as np
from PIL import Image, ImageDraw

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from ni_rua.robot.backends.so101.motion_video_composite import (
    DEFAULT_CRF,
    DEFAULT_THREADS,
    _Source,
    _build_timeline,
    _resolve_cameras,
    _spawn_encoder,
    _verify_encoded_video,
    find_recording_dir,
)
from ni_rua.robot.backends.so101.motion_video_hud import (
    BG_HUD,
    BLACK,
    BORDER_TOP,
    DIVIDER,
    MOVE_ACTIVE_FILL,
    MOVE_ACTIVE_GLOW,
    MOVE_ACTIVE_REM,
    MOVE_PLAYED,
    MOVE_PLAYED_BORDER,
    MOVE_PLAYED_TOP,
    MOVE_TEXT,
    MOVE_UPCOMING,
    MOVE_UPCOMING_BORDER,
    NEEDLE_CAP,
    NEEDLE_HALO,
    NEEDLE_LINE,
    TEXT_MUTED,
    TEXT_PRIMARY,
    TEXT_SECONDARY,
    THINK_BORDER,
    THINK_FILL_FUTURE,
    THINK_FILL_PAST,
    THINK_PILL_BG,
    THINK_PILL_TEXT,
    THINK_TEXT,
    TRACK_BG,
    TRACK_BORDER,
    WHITE,
    HudFonts,
    _collides,
    _draw_spans,
    _hatched,
    _spans_width,
    _text_width,
    fmt_clock,
    fmt_cost,
    fmt_tokens,
    short_action_id,
    stamp_patch,
)
from ni_rua.robot.backends.so101.motion_video_metadata import (
    read_sqlite_snapshot,
    resolve_header_metadata,
)

VERT_WIDTH = 1080
VERT_HEIGHT = 1920
VERT_HEADER_H = 112
VERT_CAM_H = 810
VERT_DIVIDER_H = 2
VERT_FOOTER_H = 186
assert VERT_HEADER_H + VERT_CAM_H + VERT_DIVIDER_H + VERT_CAM_H + VERT_FOOTER_H == VERT_HEIGHT


def render_vertical_header(header_summary: dict, fonts: HudFonts) -> np.ndarray:
    img = Image.new("RGB", (VERT_WIDTH, VERT_HEADER_H), BLACK)
    draw = ImageDraw.Draw(img)
    pad = 28

    label = str(header_summary.get("label") or "NI-RUA")
    tokens_txt = fmt_tokens(header_summary.get("total_tokens"))
    cost_txt = fmt_cost(header_summary.get("cost_usd"), header_summary.get("currency"))

    # Row 1: Model identity
    title_font = fonts.get(34, bold=True)
    while _text_width(title_font, label) > VERT_WIDTH - 2 * pad and title_font.size > 20:
        title_font = fonts.get(title_font.size - 2, bold=True)
    draw.text((pad, 50), label, font=title_font, fill=WHITE, anchor="ls")

    # Row 2: Tokens + Cost (mobile-legible)
    kv_reg = fonts.get(25, bold=False)
    kv_bold = fonts.get(25, bold=True)
    spans = [
        ("Tokens: ", TEXT_SECONDARY, kv_reg),
        (tokens_txt, TEXT_PRIMARY, kv_bold),
        ("      Cost: ", TEXT_SECONDARY, kv_reg),
        (cost_txt, TEXT_PRIMARY, kv_bold),
    ]
    x = float(pad)
    for text, color, font in spans:
        draw.text((x, 94), text, font=font, fill=color, anchor="ls")
        x += _text_width(font, text)

    # Subtle bottom separator
    draw.rectangle((0, VERT_HEADER_H - 2, VERT_WIDTH - 1, VERT_HEADER_H - 1), fill=BORDER_TOP)
    return np.asarray(img)


def make_vertical_camera_pill(camera_id: str, fonts: HudFonts) -> np.ndarray:
    font = fonts.get(22, bold=True)
    text = str(camera_id)
    w = int(round(_text_width(font, text))) + 24
    h = 34
    pill = Image.new("RGB", (w, h), BLACK)
    ImageDraw.Draw(pill).text((12, 24), text, font=font, fill=WHITE, anchor="ls")
    return np.asarray(pill)


class VerticalTimelineHud:
    """Native 1080x186 FreeType timeline footer tuned for 9:16 portrait readability."""

    def __init__(self, timeline: dict, total_clip_frames: int, fps: float, *, fonts: HudFonts) -> None:
        self.width = VERT_WIDTH
        self.height = VERT_FOOTER_H
        self.fonts = fonts
        self.task_start_s = float(timeline["task_start_s"])
        self.total_task_s = float(timeline["total_task_s"])
        self.total_motion_s = float(timeline["total_motion_s"])
        self.total_thinking_s = float(timeline["total_thinking_s"])
        self.intervals = list(timeline["raw_intervals"])
        self.span_s = max(self.total_task_s, 1e-6)
        self.total_clip_s = max(0.0, float(total_clip_frames) / max(float(fps), 1e-6))

        if self.total_task_s > 0.0:
            self.move_pct = round(100.0 * self.total_motion_s / self.total_task_s, 1)
            self.think_pct = round(max(0.0, 100.0 - self.move_pct), 1)
        else:
            self.move_pct, self.think_pct = 100.0, 0.0

        self.moves: list[dict] = []
        prev_think = None
        for iv in self.intervals:
            if iv["kind"] == "thinking":
                prev_think = iv
            elif iv["kind"] == "motion":
                self.moves.append({**iv, "move_number": len(self.moves) + 1, "preceding": prev_think})
                prev_think = None
        self.by_segment = {int(m["segment_index"]): m for m in self.moves if m.get("segment_index") is not None}

        self.bx0 = 28
        self.bx1 = self.width - 28
        self.bw = self.bx1 - self.bx0
        self.bar_y0, self.bar_y1 = 114, 144

        self.f_row1 = fonts.get(20, bold=True)
        self.f_row2 = fonts.get(18, bold=True)
        self.f_small = fonts.get(15, bold=True)
        self.f_tag = fonts.get(14, bold=True)

        self.skip_labels = self._plan_skip_labels()
        self.tick_labels = self._plan_ticks()
        self._cached_seg: int | None = None
        self._cached_img: Image.Image | None = None
        self._cached_active_box: tuple[int, int] | None = None

    def x_at(self, rel_s: float) -> int:
        frac = min(1.0, max(0.0, rel_s / self.span_s))
        return self.bx0 + int(round(frac * self.bw))

    def move_box(self, move: dict) -> tuple[int, int]:
        x0, x1 = self.x_at(move["start_s"]), self.x_at(move["end_s"])
        if x1 - x0 < 4:
            c = (x0 + x1) // 2
            x0 = max(self.bx0, min(self.bx1 - 4, c - 2))
            x1 = min(self.bx1, x0 + 4)
        return x0, x1

    def _plan_skip_labels(self):
        font, placed, occupied = self.f_small, [], []
        thinking = sorted(
            (iv for iv in self.intervals if iv["kind"] == "thinking" and iv["duration_s"] >= 1.0),
            key=lambda iv: (-iv["duration_s"], iv["start_s"]),
        )
        for iv in thinking:
            x0, x1 = self.x_at(iv["start_s"]), self.x_at(iv["end_s"])
            if x1 - x0 < 18:
                continue
            xc = (x0 + x1) / 2.0
            dur = iv["duration_s"]
            dur_txt = f"{dur:.0f}s" if dur >= 10.0 else f"{dur:.1f}s"
            text = f"Skip {dur_txt}"
            tw = _text_width(font, text)
            lx = max(float(self.bx0), min(float(self.bx1) - tw, xc - tw / 2.0))
            if lx <= xc <= lx + tw and not _collides(occupied, lx, lx + tw, 12.0):
                occupied.append((lx, lx + tw))
                placed.append((text, lx, int(round(xc))))
        return placed

    def _plan_ticks(self):
        font, labels, occupied = self.f_small, [], []
        s_txt, e_txt = fmt_clock(0.0), fmt_clock(self.total_task_s)
        sw, ew = _text_width(font, s_txt), _text_width(font, e_txt)
        occupied += [(float(self.bx0), float(self.bx0) + sw), (float(self.bx1) - ew, float(self.bx1))]
        labels += [
            (s_txt, float(self.bx0), self.bx0, TEXT_PRIMARY),
            (e_txt, float(self.bx1) - ew, self.bx1, TEXT_PRIMARY),
        ]
        transitions = []
        for idx, m in enumerate(self.moves):
            prev_gap = m["preceding"]["duration_s"] if m["preceding"] else 0.0
            if m["start_s"] > 0.5:
                transitions.append((max(prev_gap, m["duration_s"]), m["start_s"]))
            if self.total_task_s - m["end_s"] > 0.5:
                transitions.append((m["duration_s"], m["end_s"]))
        for _, rel_s in sorted(transitions, key=lambda item: (-item[0], item[1])):
            tx, text = self.x_at(rel_s), fmt_clock(rel_s)
            tw = _text_width(font, text)
            lx = max(float(self.bx0), min(float(self.bx1) - tw, tx - tw / 2.0))
            if not _collides(occupied, lx, lx + tw, 16.0):
                occupied.append((lx, lx + tw))
                labels.append((text, lx, tx, TEXT_SECONDARY))
        return labels

    def _hatch_layer(self, current_start_s: float) -> Image.Image:
        scale = 2
        h2 = (self.bar_y1 - self.bar_y0 - 2) * scale
        layer = Image.new("RGB", (self.width * scale, h2), TRACK_BG)
        for iv in self.intervals:
            if iv["kind"] != "thinking":
                continue
            x0, x1 = self.x_at(iv["start_s"]) * scale, self.x_at(iv["end_s"]) * scale
            if x1 <= x0:
                continue
            fill = THINK_FILL_PAST if iv["end_s"] <= current_start_s + 1e-4 else THINK_FILL_FUTURE
            layer.paste(_hatched(x1 - x0, h2, fill, 18, 3, phase=x0), (x0, 0))
        return layer.resize((self.width, h2 // scale), Image.Resampling.BOX)

    def _segment_layer(self, segment_index: int) -> tuple[Image.Image, tuple[int, int] | None]:
        if self._cached_seg == segment_index and self._cached_img is not None:
            return self._cached_img, self._cached_active_box

        move = self.by_segment.get(segment_index)
        cur_start = move["start_s"] if move else 0.0
        cur_num = move["move_number"] if move else 0
        image = Image.new("RGB", (self.width, self.height), BG_HUD)
        draw = ImageDraw.Draw(image)
        draw.rectangle((0, 0, self.width - 1, 1), fill=BORDER_TOP)
        draw.rectangle((self.bx0, 42, self.bx1, 42), fill=DIVIDER)

        # Row 2 (y=68): active move info + right-aligned legend
        if move is not None:
            pre = move["preceding"]
            pre_dur = float(pre["duration_s"]) if pre else 0.0
            has_pre = pre is not None and pre_dur >= 0.05
            pre_color = THINK_TEXT if has_pre else TEXT_SECONDARY
            short_aid = short_action_id(move.get("action_id"))
            num_moves = max(1, len(self.moves))
            draw.ellipse((self.bx0, 56, self.bx0 + 12, 68), fill=MOVE_ACTIVE_FILL, outline=MOVE_ACTIVE_GLOW)
            spans = [
                (
                    f"MOVE #{move['move_number']}/{num_moves} ({short_aid}): "
                    f"{fmt_clock(move['start_s'], tenths=True)}-{fmt_clock(move['end_s'], tenths=True)} "
                    f"({move['duration_s']:.1f}s)",
                    MOVE_TEXT,
                ),
                ("  |  ", TEXT_MUTED),
                (f"Skip {pre_dur:.1f}s" if has_pre else "Skip 0.0s", pre_color),
            ]
            left_end = _draw_spans(draw, self.bx0 + 20, 68, spans, self.f_row2, max_x=float(self.bx1))

            # Legend on right of row 2
            sw_w, sw_h, gap_i, gap_g = 22, 14, 8, 18
            legend = (("Motion", MOVE_TEXT, "move"), ("Thinking", THINK_TEXT, "think"))
            leg_w = sum(sw_w + gap_i + _text_width(self.f_row2, t) for t, _, _ in legend) + gap_g
            leg_x = self.bx1 - leg_w
            if leg_x >= left_end + 16:
                x = leg_x
                for text, color, kind in legend:
                    ix = int(round(x))
                    if kind == "move":
                        draw.rectangle((ix, 55, ix + sw_w, 55 + sw_h), fill=MOVE_PLAYED, outline=MOVE_ACTIVE_GLOW)
                    else:
                        sw = _hatched((sw_w + 1) * 2, (sw_h + 1) * 2, THINK_FILL_PAST, 12, 3)
                        image.paste(sw.resize((sw_w + 1, sw_h + 1), Image.Resampling.BOX), (ix, 55))
                        draw.rectangle((ix, 55, ix + sw_w, 55 + sw_h), outline=THINK_BORDER)
                    x += sw_w + gap_i
                    draw.text((x, 68), text, font=self.f_row2, fill=color, anchor="ls")
                    x += _text_width(self.f_row2, text) + gap_g

        # Row 3a: Skip callouts above bar
        for text, lx, xc in self.skip_labels:
            draw.text((lx, 102), text, font=self.f_small, fill=THINK_TEXT, anchor="ls")
            draw.rectangle((xc, 106, xc, 111), fill=THINK_BORDER)

        # Row 3b: Progress bar
        image.paste(self._hatch_layer(cur_start), (0, self.bar_y0 + 1))
        draw.rectangle((0, self.bar_y0, self.bx0 - 1, self.bar_y1), fill=BG_HUD)
        draw.rectangle((self.bx1 + 1, self.bar_y0, self.width - 1, self.bar_y1), fill=BG_HUD)
        for iv in self.intervals:
            if iv["kind"] != "thinking":
                continue
            x0, x1 = self.x_at(iv["start_s"]), self.x_at(iv["end_s"])
            if x1 <= x0:
                continue
            draw.rectangle((x0, self.bar_y0 + 1, x1, self.bar_y0 + 1), fill=THINK_BORDER)
            draw.rectangle((x0, self.bar_y1 - 1, x1, self.bar_y1 - 1), fill=THINK_BORDER)
            tw = _text_width(self.f_tag, "THINK")
            if x1 - x0 >= tw + 36:
                tx = (x0 + x1 - tw) / 2.0
                draw.rectangle((tx - 5, self.bar_y0 + 6, tx + tw + 5, self.bar_y1 - 6), fill=THINK_PILL_BG)
                draw.text((tx, self.bar_y1 - 9), "THINK", font=self.f_tag, fill=THINK_PILL_TEXT, anchor="ls")

        active_box = None
        for m in self.moves:
            x0, x1 = self.move_box(m)
            if m["move_number"] < cur_num:
                draw.rectangle((x0, self.bar_y0 + 1, x1, self.bar_y1 - 1), fill=MOVE_PLAYED, outline=MOVE_PLAYED_BORDER)
                draw.rectangle((x0, self.bar_y0 + 1, x1, self.bar_y0 + 2), fill=MOVE_PLAYED_TOP)
            elif m["move_number"] > cur_num:
                draw.rectangle((x0, self.bar_y0 + 1, x1, self.bar_y1 - 1), fill=MOVE_UPCOMING, outline=MOVE_UPCOMING_BORDER)
            else:
                active_box = (x0, x1)
                draw.rectangle((x0, self.bar_y0 + 1, x1, self.bar_y1 - 1), fill=MOVE_ACTIVE_REM)
            if m["move_number"] != cur_num:
                self._move_tag(draw, x0, x1)
        draw.rectangle((self.bx0, self.bar_y0, self.bx1, self.bar_y1), outline=TRACK_BORDER)

        # Row 4: Ticks & clock labels
        for m in self.moves:
            for tx in self.move_box(m):
                draw.rectangle((tx, self.bar_y1 + 1, tx, self.bar_y1 + 6), fill=MOVE_PLAYED_BORDER)
        for text, lx, tx, color in self.tick_labels:
            draw.rectangle((tx, self.bar_y1 + 1, tx, self.bar_y1 + 7), fill=color)
            draw.text((lx, 170), text, font=self.f_small, fill=color, anchor="ls")

        self._cached_seg = segment_index
        self._cached_img = image
        self._cached_active_box = active_box
        return image, active_box

    def _move_tag(self, draw: ImageDraw.ImageDraw, x0: int, x1: int) -> None:
        tw = _text_width(self.f_tag, "MOVE")
        if x1 - x0 >= tw + 12:
            draw.text(
                ((x0 + x1 - tw) / 2.0, self.bar_y1 - 9),
                "MOVE",
                font=self.f_tag,
                fill=TEXT_PRIMARY,
                anchor="ls",
                stroke_width=2,
                stroke_fill=NEEDLE_HALO,
            )

    def render(self, segment_index: int, display_monotonic_s: float, clip_s: float) -> np.ndarray:
        base, active_box = self._segment_layer(segment_index)
        image = base.copy()
        draw = ImageDraw.Draw(image)
        task_s = min(self.total_task_s, max(0.0, float(display_monotonic_s) - self.task_start_s))
        nx = self.x_at(task_s)

        # Row 1 (y=30): Live elapsed + Motion / Thinking summary
        left_spans = [
            ("Elapsed: ", TEXT_SECONDARY),
            (f"{fmt_clock(task_s, tenths=True)} / {fmt_clock(self.total_task_s, tenths=True)}", TEXT_PRIMARY),
        ]
        left_end = _draw_spans(draw, self.bx0, 30, left_spans, self.f_row1, max_x=float(self.bx1))
        right_spans = [
            (f"Motion: {self.total_motion_s:.0f}s ({self.move_pct:.0f}%)", MOVE_TEXT),
            ("  |  ", TEXT_MUTED),
            (f"Think: {self.total_thinking_s:.0f}s ({self.think_pct:.0f}%)", THINK_TEXT),
            ("  |  ", TEXT_MUTED),
            (f"Clip: {fmt_clock(clip_s)}/{fmt_clock(self.total_clip_s)}", TEXT_SECONDARY),
        ]
        rw = _spans_width(right_spans, self.f_row1)
        if self.bx1 - rw >= left_end + 16:
            _draw_spans(draw, self.bx1 - rw, 30, right_spans, self.f_row1)
        else:
            short_right = right_spans[:3]
            rw2 = _spans_width(short_right, self.f_row1)
            if self.bx1 - rw2 >= left_end + 12:
                _draw_spans(draw, self.bx1 - rw2, 30, short_right, self.f_row1)

        # Active move sweep
        if active_box is not None:
            x0, x1 = active_box
            sweep = max(x0 + 1, min(x1, nx))
            draw.rectangle((x0, self.bar_y0 + 1, sweep, self.bar_y1 - 1), fill=MOVE_ACTIVE_FILL)
            self._move_tag(draw, x0, x1)
            draw.rectangle((x0, self.bar_y0, x1, self.bar_y1), outline=MOVE_ACTIVE_GLOW, width=2)

        # Live needle
        draw.rectangle((nx - 2, self.bar_y0 - 5, nx + 2, self.bar_y1 + 5), fill=NEEDLE_HALO)
        draw.rectangle((nx - 1, self.bar_y0 - 5, nx, self.bar_y1 + 5), fill=NEEDLE_LINE)
        for tip_y, base_y in ((self.bar_y0 + 1, self.bar_y0 - 8), (self.bar_y1 - 1, self.bar_y1 + 8)):
            draw.polygon([(nx - 7, base_y), (nx + 7, base_y), (nx, tip_y)], fill=NEEDLE_CAP, outline=NEEDLE_HALO)
        return np.asarray(image)


def _resize_camera_frame(frame: np.ndarray, target_w: int, target_h: int) -> np.ndarray:
    img = Image.fromarray(frame)
    resized = img.resize((target_w, target_h), Image.Resampling.LANCZOS)
    return np.asarray(resized)


def export_vertical(
    run_dir: Path,
    dst: Path | None,
    *,
    recording: Path | None = None,
    camera_order: tuple[str, str] = ("fixed", "wrist"),
    model_label: str | None = None,
    header_label: str | None = None,
    tokens_override: int | None = None,
    cost_override: float | None = None,
    price_card: str | None = None,
    crf: int = DEFAULT_CRF,
    threads: int = DEFAULT_THREADS,
    preview_frame: int | None = None,
    preview_out: Path | None = None,
) -> dict:
    if recording is not None:
        recording_dir, resolved_run = recording, run_dir
    else:
        recording_dir, resolved_run = find_recording_dir(run_dir)

    report = json.loads((recording_dir / "manifest.json").read_text(encoding="utf-8"))
    cameras, _missing, resolved_dir = _resolve_cameras(report, recording_dir)
    if len(cameras) < 2:
        raise RuntimeError(f"vertical export requires 2 cameras, found {len(cameras)}")

    # Reorder cameras to put overview (fixed) on top and wrist on bottom by default.
    by_id = {c["camera_id"]: c for c in cameras}
    ordered = [by_id[cid] for cid in camera_order if cid in by_id]
    for c in cameras:
        if c not in ordered:
            ordered.append(c)
    ordered = ordered[:2]

    sqlite_events, runtime_state = read_sqlite_snapshot(resolved_run) if resolved_run is not None else ([], {})
    header_summary = resolve_header_metadata(
        resolved_dir,
        run_dir=resolved_run,
        model_override=model_label,
        label_override=header_label,
        tokens_override=tokens_override,
        cost_override=cost_override,
        include_header=True,
        runtime_state=runtime_state,
        events=sqlite_events,
        price_card=price_card,
    ) or {"label": "NI-RUA", "total_tokens": None, "cost_usd": None, "currency": None}

    ffmpeg_bin = shutil.which("ffmpeg")
    ffprobe_bin = shutil.which("ffprobe")
    if not ffmpeg_bin or not ffprobe_bin:
        raise RuntimeError("ffmpeg and ffprobe must be on PATH")

    fonts = HudFonts()
    header_img = render_vertical_header(header_summary, fonts)
    pills = [make_vertical_camera_pill(c["camera_id"], fonts) for c in ordered]

    sources: list[_Source] = []
    encoder = None
    is_preview = preview_frame is not None
    out_path = Path(dst).expanduser() if dst is not None else None
    if not is_preview and out_path is None:
        raise ValueError("dst is required unless --preview-frame is given")

    tmp_dir = tempfile.TemporaryDirectory(prefix="ni-rua-vertical-")
    try:
        log_path = Path(tmp_dir.name) / "ffmpeg.log"
        enc_target = Path(tmp_dir.name) / "out.mp4" if is_preview else out_path.with_suffix(".partial.mp4")
        if out_path is not None:
            out_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("w") as log:
            sources = [_Source(c, ffmpeg_bin, log) for c in ordered]
            timeline = _build_timeline(report, sources, resolved_dir, events=sqlite_events, run_root=resolved_run)
            fps = max(s.fps for s in sources)
            segments = sorted({seg for s in sources for seg in s.segments})
            refs = [max(sources, key=lambda s, seg=seg: s.count(seg)) for seg in segments]
            total_frames = sum(ref.count(seg) for seg, ref in zip(segments, refs))

            hud = VerticalTimelineHud(timeline, total_frames, fps, fonts=fonts)
            canvas = np.zeros((VERT_HEIGHT, VERT_WIDTH, 3), dtype=np.uint8)
            canvas[0:VERT_HEADER_H, :] = header_img
            div_y = VERT_HEADER_H + VERT_CAM_H
            canvas[div_y:div_y + VERT_DIVIDER_H, :] = BORDER_TOP
            cam_ys = (VERT_HEADER_H, div_y + VERT_DIVIDER_H)
            footer_y = cam_ys[1] + VERT_CAM_H

            encoder = _spawn_encoder(ffmpeg_bin, enc_target, VERT_WIDTH, VERT_HEIGHT, fps, crf, threads, log)
            frame_idx = 0
            for seg, ref in zip(segments, refs):
                seg_meta = timeline["by_segment_index"].get(seg)
                seg_s0 = seg_meta["start_monotonic_s"] if seg_meta else 0.0
                seg_s1 = seg_meta["end_monotonic_s"] if seg_meta else 0.0
                for row_idx, rseg in enumerate(ref.segments):
                    if rseg != seg:
                        continue
                    stamp = ref.times[row_idx]
                    for s_i, (src, cy, pill) in enumerate(zip(sources, cam_ys, pills)):
                        _, img = src.seek(row_idx) if src is ref else src.at(seg, stamp)
                        if img is not None:
                            canvas[cy:cy + VERT_CAM_H, :] = _resize_camera_frame(img, VERT_WIDTH, VERT_CAM_H)
                        else:
                            canvas[cy:cy + VERT_CAM_H, :] = BLACK
                        stamp_patch(canvas, pill, 18, cy + 18)

                    disp_t = min(seg_s1, max(seg_s0, stamp)) if seg_meta else stamp
                    canvas[footer_y:VERT_HEIGHT, :] = hud.render(seg, disp_t, frame_idx / fps)

                    if is_preview:
                        if frame_idx == int(preview_frame):
                            out_png = Path(preview_out or "vertical_preview.png").expanduser()
                            out_png.parent.mkdir(parents=True, exist_ok=True)
                            Image.fromarray(canvas).save(out_png)
                            return {
                                "status": "complete",
                                "preview_path": str(out_png),
                                "width": VERT_WIDTH,
                                "height": VERT_HEIGHT,
                                "fps": fps,
                                "frames": total_frames,
                                "header_summary": header_summary,
                            }
                    else:
                        encoder.stdin.write(canvas.tobytes())
                    frame_idx += 1

            encoder.stdin.close()
            if not is_preview:
                if encoder.wait(timeout=600):
                    raise RuntimeError(f"ffmpeg_failed: {log_path.read_text()}")
                _verify_encoded_video(ffprobe_bin, enc_target, VERT_WIDTH, VERT_HEIGHT, frame_idx, log)
                os.replace(enc_target, out_path)
                return {
                    "status": "complete",
                    "video_path": str(out_path),
                    "width": VERT_WIDTH,
                    "height": VERT_HEIGHT,
                    "fps": fps,
                    "frames": frame_idx,
                    "duration_s": round(frame_idx / fps, 3),
                    "header_summary": header_summary,
                }
            raise ValueError(f"preview_frame {preview_frame} out of range (total frames: {frame_idx})")
    finally:
        for s in sources:
            s.close()
        if encoder is not None:
            if encoder.poll() is None:
                encoder.kill()
            encoder.wait()
        tmp_dir.cleanup()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dir", help="NI-RUA run archive directory or sealed recording directory")
    parser.add_argument("dst", nargs="?", help="Output 9:16 vertical MP4 path")
    parser.add_argument("--recording", help="Recording dir; default: newest private/robot/videos/*/manifest.json")
    parser.add_argument("--cameras", default="fixed,wrist", help="Top,bottom camera order (default: fixed,wrist)")
    parser.add_argument("--model-label", help="Override prettified model name")
    parser.add_argument("--header-label", help="Override full header label")
    parser.add_argument("--tokens", type=int, help="Explicit total token count override")
    parser.add_argument("--cost-usd", type=float, help="Explicit USD cost override")
    parser.add_argument("--price-card", help="Explicit price-card JSON path")
    parser.add_argument("--crf", type=int, default=DEFAULT_CRF)
    parser.add_argument("--threads", type=int, default=DEFAULT_THREADS)
    parser.add_argument("--preview-frame", type=int, help="Render single preview frame to PNG")
    parser.add_argument("--preview-out", default="vertical_preview.png")
    args = parser.parse_args(argv)

    cams = tuple(c.strip() for c in args.cameras.split(",") if c.strip())
    if len(cams) != 2:
        raise SystemExit("--cameras must specify two comma-separated camera ids, e.g. fixed,wrist")

    res = export_vertical(
        Path(args.run_dir).expanduser(),
        Path(args.dst).expanduser() if args.dst else None,
        recording=Path(args.recording).expanduser() if args.recording else None,
        camera_order=(cams[0], cams[1]),
        model_label=args.model_label,
        header_label=args.header_label,
        tokens_override=args.tokens,
        cost_override=args.cost_usd,
        price_card=args.price_card,
        crf=args.crf,
        threads=args.threads,
        preview_frame=args.preview_frame,
        preview_out=Path(args.preview_out).expanduser() if args.preview_frame is not None else None,
    )
    header = res.get("header_summary") or {}
    info = (
        f"{res['width']}x{res['height']} fps={res['fps']:.5f} frames={res['frames']} "
        f"tokens={fmt_tokens(header.get('total_tokens'))} "
        f"cost={fmt_cost(header.get('cost_usd'), header.get('currency'))}"
    )
    if args.preview_frame is not None:
        print(f"preview {res['preview_path']}: {info}")
    else:
        print(f"wrote {res['video_path']}: {info}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
