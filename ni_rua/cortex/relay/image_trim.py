"""固定块边界追加式图像裁剪与观察者轻量埋点辅助函数。

设计要点：
- 仅在 `[0, watermark)` 区间按固定块大小 `IMAGE_TRIM_BLOCK_SIZE` 整块替换为确定性占位文本，
  `start_idx` 恒为 0，绝不在历史中段逐张或回退改写，保证已裁剪前缀在后续轮次字节级不变（KV 缓存前缀稳定）。
- 裁剪时始终保留至少 `IMAGE_TRIM_MIN_KEEP_LATEST` 张最新观测图像，且仅替换 `input_image` 部件，
  计划修订、错误诊断等所有文本信息完整保留。
- 观察者埋点提取函数均为只读纯函数，绝不修改上游请求体或向模型上下文注入任何字段。
"""

from __future__ import annotations

#: 固定块大小（每块包含的内联图像张数；裁剪边界严格对齐到其整数倍，约对应 1–2 轮多视角观测）。
IMAGE_TRIM_BLOCK_SIZE = 4

#: 常规超限裁剪时最少保留的最新内联图像张数，确保最新观测与近期视觉上下文完整。
IMAGE_TRIM_MIN_KEEP_LATEST = 8

#: 单次水位推进的最少整块步幅（默认 1 块兼容既有单测；调大可减少长局重复击穿次数）。
IMAGE_TRIM_DEFAULT_MIN_STRIDE_BLOCKS = 1

#: 图像裁剪策略枚举：默认旧版中段滑窗 `legacy_window`，保留 `fixed_block` 供显式配置与消融对比。
IMAGE_TRIM_STRATEGY_FIXED_BLOCK = "fixed_block"
IMAGE_TRIM_STRATEGY_LEGACY_WINDOW = "legacy_window"
IMAGE_TRIM_STRATEGIES = (IMAGE_TRIM_STRATEGY_FIXED_BLOCK, IMAGE_TRIM_STRATEGY_LEGACY_WINDOW)


def resolve_trim_target_images(
    limit: int,
    *,
    target_images: int | None = None,
    min_keep_latest: int = IMAGE_TRIM_MIN_KEEP_LATEST,
) -> int:
    """解析超限裁剪后的目标保留图像张数；未显式指定时保持默认 `limit * 2 // 3`。"""
    if not limit or limit <= 0:
        return 0
    if target_images is None:
        return limit * 2 // 3
    if type(target_images) is not int or target_images < min_keep_latest or target_images >= limit:
        raise ValueError("model_proxy_invalid_image_trim_target_images")
    return target_images


def advance_fixed_block_watermark(
    *,
    locations,
    wire,
    current_watermark: int,
    block_size: int,
    min_keep_latest: int,
    render_fn,
    image_count_fn,
    bytes_over: bool,
    count_over: bool,
    target_bytes: int,
    target_images: int,
    working,
    encoded: bytes,
    image_stats,
    min_stride_blocks: int = IMAGE_TRIM_DEFAULT_MIN_STRIDE_BLOCKS,
):
    """按固定块大小整块前推裁剪水位，直至满足载荷/张数目标或触及保留上限。

    当 `min_stride_blocks > 1` 时，单次触发至少前推 `min_stride_blocks * block_size`（受 `max_wm` 封顶），
    用于长对话下减少同一局内反复触发裁剪导致的多次全量 KV 击穿。
    返回 `(watermark, working, encoded, image_stats)`；调用方保证 `start_idx == 0`。
    """
    total_images = len(locations)
    max_blocks = max(0, (total_images - min_keep_latest) // block_size)
    max_wm = max_blocks * block_size
    watermark = current_watermark
    if watermark >= max_wm:
        return watermark, working, encoded, image_stats

    stride_floor_wm = min(max_wm, watermark + max(1, int(min_stride_blocks)) * block_size)

    # 先按固定块累加估算需释放的字节与张数，避免逐块重复 JSON 序列化
    need_bytes = max(0, len(encoded) - target_bytes) if bytes_over else 0
    need_images = max(0, image_count_fn(working) - target_images) if count_over else 0
    saved_bytes, removed_images = 0, 0
    candidate_wm = watermark
    while candidate_wm + block_size <= max_wm and (
        candidate_wm < stride_floor_wm or saved_bytes < need_bytes or removed_images < need_images
    ):
        for idx in range(candidate_wm, candidate_wm + block_size):
            parts, part_idx = locations[idx]
            saved_bytes += wire.image_part_size(parts[part_idx])
            removed_images += 1
        candidate_wm += block_size

    if candidate_wm > watermark:
        watermark = candidate_wm
        working, encoded, image_stats = render_fn(0, watermark)

    # 若占位符或同请求重内联影响导致仍略超目标，再按完整块微调
    while watermark + block_size <= max_wm and (
        (bytes_over and len(encoded) > target_bytes)
        or (count_over and image_count_fn(working) > target_images)
    ):
        watermark += block_size
        working, encoded, image_stats = render_fn(0, watermark)

    return watermark, working, encoded, image_stats


def force_advance_fixed_block_watermark(
    *,
    total_images: int,
    current_watermark: int,
    block_size: int,
    min_keep_latest: int,
    retry_index: int,
) -> int:
    """上游明确拒图（如 `image_compression_failed`）时，按固定块对齐强制前推水位。"""
    if total_images <= 0:
        return 0
    keep = max(min_keep_latest, 16 - retry_index * 4)
    raw_wm = max(current_watermark + block_size, total_images - keep)
    aligned_wm = ((raw_wm + block_size - 1) // block_size) * block_size
    return min(total_images, aligned_wm)


def extract_parallel_tool_calls_declared(request) -> bool | None:
    """只读提取请求中是否显式声明并行工具调用；未声明返回 None。"""
    if not isinstance(request, dict):
        return None
    declared = request.get("parallel_tool_calls")
    if isinstance(declared, bool):
        return declared
    tool_choice = request.get("tool_choice")
    if isinstance(tool_choice, dict):
        disabled = tool_choice.get("disable_parallel_tool_use")
        if isinstance(disabled, bool):
            return not disabled
    return None
