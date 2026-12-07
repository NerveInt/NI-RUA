"""单次模型请求内的精确图像去重，保留原始图像并以单调不可变锚点避免前缀漂移。"""
from copy import deepcopy
import hashlib
import json

IMAGE_REUSE_POLICY = "exact_image_part_current_request_v1"


def responses_image_slots(request):
    """Default part locator: image parts of a Responses request, in context order.

    Yields ``(parts, index, inline_data)`` for every ``input_image`` part inside an ``input``
    message's ``content`` list or a ``function_call_output`` / ``custom_tool_call_output``
    ``output`` list. ``inline_data`` is the ``image_url`` string when it is a
    ``data:image/`` URL, else None (a displayed image that is never deduplicated). Yields
    nothing when ``input`` is not a list. Generated lazily, so the caller may replace the
    part at ``parts[index]`` before the next slot is produced.
    """
    items = request.get("input")
    if not isinstance(items, list):
        return
    for item in items:
        if not isinstance(item, dict):
            continue
        if item.get("type", "message") == "message":
            key = "content"
        elif item.get("type") in ("function_call_output", "custom_tool_call_output"):
            key = "output"
        else:
            continue
        parts = item.get(key)
        if not isinstance(parts, list):
            continue
        for index, part in enumerate(parts):
            if not isinstance(part, dict) or part.get("type") != "input_image":
                continue
            url = part.get("image_url")
            yield parts, index, url if isinstance(url, str) and url.startswith("data:image/") else None


def responses_text_part(text):
    """Default reference part: a Responses ``input_text`` part carrying ``text``."""
    return dict(type="input_text", text=text)


def duplicate_image_placeholder(anchor):
    """生成指向单调不可变图像锚点的去重占位文本，不随前置裁剪发生编号漂移。"""
    return (
        f"[Exact duplicate image: identical pixels to image {anchor} "
        "earlier in this context. Use that image for this observation; no visual change.]"
    )


def _part_identity(part):
    return json.dumps(part, sort_keys=True, separators=(",", ":"))


def _identity_digest(identity):
    return hashlib.sha256(identity.encode("utf-8")).hexdigest()


class StickyImageReuseLog:
    """线程级粘性渲染日志：记录每个图像槽位的不可变锚点与历史渲染决策。

    用于在固定块水印推进时：
    1. 保持存活原图及其后续重复占位符的锚点编号单调不可变（消除前缀字节漂移）；
    2. 检测指向被裁原图的重复占位符，并在同一请求内将其最早存活位置自动重内联，绝不留悬空引用；
    3. 仅在最终选定裁剪窗口后提交快照（试探性渲染不污染日志）。
    """

    def __init__(self):
        self._state = ((), ())

    @property
    def slot_digests(self):
        return self._state[0]

    @property
    def decisions(self):
        return self._state[1]

    def reset(self):
        self._state = ((), ())

    def prefix_matches(self, current_digests):
        prev_digests, _ = self._state
        prev_len = len(prev_digests)
        return prev_len > 0 and len(current_digests) >= prev_len and tuple(current_digests[:prev_len]) == prev_digests

    def matching_decisions(self, current_digests):
        """原子读取与当前前缀一致的历史决策快照，避免并发读写错位。"""
        prev_digests, prev_decisions = self._state
        prev_len = len(prev_digests)
        if prev_len > 0 and len(current_digests) >= prev_len and tuple(current_digests[:prev_len]) == prev_digests:
            return prev_decisions
        return ()

    def commit(self, snapshot):
        if snapshot is None:
            self.reset()
            return
        digests, decisions = snapshot
        self._state = (tuple(digests), tuple(decisions))


def reuse_exact_images(request, *, locate=None, text_part=None):
    """Keep original image bytes, replacing later equal blocks with monotonic anchor references.

    Only typed image parts in model input message/tool-output arrays are candidates.
    Identity covers the complete image part (including detail), not approximate
    pixels. Each slot carries its 1-based global slot ordinal as a monotonic anchor,
    and the map is local to this request: compaction/resume cannot create a
    reference to an image omitted from the current context. No input is mutated.
    Returns ``(request_copy, {images, replaced, saved_url_chars})``.
    """
    locate = responses_image_slots if locate is None else locate
    text_part = responses_text_part if text_part is None else text_part
    result = deepcopy(request)
    seen = {}
    images = replaced = saved_url_chars = slot_ordinal = 0
    for parts, index, data in locate(result):
        slot_ordinal += 1
        if data is None:
            continue
        images += 1
        identity = _part_identity(parts[index])
        if identity not in seen:
            seen[identity] = slot_ordinal
            continue
        parts[index] = text_part(duplicate_image_placeholder(seen[identity]))
        replaced += 1
        saved_url_chars += len(data)
    return result, dict(images=images, replaced=replaced, saved_url_chars=saved_url_chars)


def reuse_exact_images_with_trim(
    request,
    *,
    trim_start=0,
    trim_end=0,
    trim_placeholder_fn=None,
    locate=None,
    text_part=None,
    sticky_log=None,
):
    """在单次扫描中联合执行窗口裁剪与单调锚点精确去重，并防止跨裁剪边界悬空引用。

    - 裁剪区间 ``[trim_start, trim_end)`` 按内联图像序号索引，替换为 ``trim_placeholder_fn(inline_idx)``；
    - 存活槽位继续使用未裁剪历史的 1-based 单调全局槽位号作为不可变锚点，避免水印前推后后续占位符字节漂移；
    - 若某重复图像先前的原图被裁出窗口，同一请求内最早存活位置自动恢复为真实内联图像（记录 ``re_inlined``），
      后续同像素槽位自动改指向该新存活锚点，绝不留悬空引用；
    - 无裁剪且无重复时零拷贝直接返回原 ``request`` 对象。

    返回 ``(rewritten_request, stats, re_inlined, next_log_snapshot)``。
    """
    locate = responses_image_slots if locate is None else locate
    text_part = responses_text_part if text_part is None else text_part
    has_trim = trim_end > trim_start and trim_end > 0

    # 先只读扫描槽位元数据，判断是否有真实改写需求（无裁剪且无重复时避免数 MB deepcopy）
    slot_digests = []
    inline_count = 0
    live_seen_probe = set()
    needs_rewrite = has_trim
    for parts, index, data in locate(request):
        if data is None:
            slot_digests.append(None)
            continue
        identity = _part_identity(parts[index])
        slot_digests.append(_identity_digest(identity))
        if not (has_trim and trim_start <= inline_count < trim_end):
            if identity in live_seen_probe:
                needs_rewrite = True
            else:
                live_seen_probe.add(identity)
        inline_count += 1

    prev_decisions = sticky_log.matching_decisions(slot_digests) if sticky_log is not None else ()

    if not needs_rewrite:
        decisions = []
        surviving = 0
        for slot_idx, digest_val in enumerate(slot_digests):
            anchor = slot_idx + 1
            if digest_val is None:
                decisions.append(("external", anchor, None, None))
            else:
                surviving += 1
                decisions.append(("inline", anchor, None, None))
        return (
            request,
            dict(images=surviving, replaced=0, saved_url_chars=0),
            0,
            (slot_digests, decisions),
        )

    result = deepcopy(request)
    live_seen = {}
    trimmed_identities = set()
    decisions = []
    images = replaced = saved_url_chars = re_inlined = 0
    inline_idx = 0

    for slot_idx, (parts, index, data) in enumerate(locate(result)):
        anchor = slot_idx + 1
        if data is None:
            decisions.append(("external", anchor, None, None))
            continue
        identity = _part_identity(parts[index])
        if has_trim and trim_start <= inline_idx < trim_end:
            trimmed_identities.add(identity)
            parts[index] = trim_placeholder_fn(inline_idx)
            decisions.append(("trimmed", anchor, None, None))
            inline_idx += 1
            continue

        images += 1
        inline_idx += 1
        if identity in live_seen:
            target_slot, target_anchor = live_seen[identity]
            parts[index] = text_part(duplicate_image_placeholder(target_anchor))
            replaced += 1
            saved_url_chars += len(data)
            decisions.append(("ref", anchor, target_slot, target_anchor))
        else:
            live_seen[identity] = (slot_idx, anchor)
            if slot_idx < len(prev_decisions):
                if prev_decisions[slot_idx][0] == "ref":
                    re_inlined += 1
            elif identity in trimmed_identities:
                re_inlined += 1
            decisions.append(("inline", anchor, None, None))

    return (
        result,
        dict(images=images, replaced=replaced, saved_url_chars=saved_url_chars),
        re_inlined,
        (slot_digests, decisions),
    )
