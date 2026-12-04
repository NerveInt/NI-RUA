"""RGB encoding only: preserve resolution, camera order and pixel coordinates."""

import base64
import copy
import hashlib
import io
import os
from functools import lru_cache
from pathlib import Path
import uuid

from PIL import Image, features, __version__ as pillow_version


def image_settings(value=None):
    from ..config import Config
    if value is None:
        return Config.load().images.to_dict()
    return Config.from_dict({"images": value}).images.to_dict()


def store_image_settings(store, settings=None):
    saved = store.read_state("runtime", "image_settings")
    if saved is not None:
        value = image_settings(saved)
        # A pre-policy run must retain the image behavior it actually used.
        missing = {key: off for key, off in (("reuse_exact_images", False), ("trim_max_inline_images", 0))
                   if key not in saved}
        if missing:
            value.update(missing)
            if not store.read_only:
                store.set_state("runtime", "image_settings", value)
        return value
    value = image_settings(settings)
    if not store.read_only:
        store.set_state("runtime", "image_settings", value)
    return value


_REQUIRED_CODEC_KEYS = (
    "transport_format",
    "webp_quality",
    "webp_method",
    "jpeg_quality",
    "storage_jpeg_quality",
)


def _resolve_encode_settings(settings):
    if isinstance(settings, dict) and all(settings.get(key) is not None for key in _REQUIRED_CODEC_KEYS):
        return settings
    base = image_settings({})
    if isinstance(settings, dict):
        base.update({key: value for key, value in settings.items() if value is not None})
    return base


def _reconstruct_transport_ready_bytes(storage_bytes, transport_url, transport_metadata, settings_key, webp_available):
    return TransportReadyBytes(
        storage_bytes,
        transport_url=transport_url,
        transport_metadata=transport_metadata,
        settings_key=settings_key,
        webp_available=webp_available,
    )


class TransportReadyBytes(bytes):
    """Archived storage JPEG bytes paired with a single-pass transport data URL from the same RGB pixels.

    Behaves identically to ``bytes`` for artifact storage, hashing, copying, pickling, and decoding while letting
    ``image_url(data, settings)`` return the single-pass WebP/JPEG data URL directly when ``settings``
    matches (avoiding intermediate JPEG 4:2:0 chroma subsampling and double lossy quantization on overlays).
    """

    def __new__(cls, storage_bytes, *, transport_url, transport_metadata, settings_key, webp_available):
        obj = super().__new__(cls, storage_bytes)
        obj._transport_url = transport_url
        obj._transport_metadata = transport_metadata
        obj._transport_settings_key = settings_key
        obj._transport_webp_available = webp_available
        return obj

    def __copy__(self):
        return _reconstruct_transport_ready_bytes(
            bytes(self),
            self._transport_url,
            dict(self._transport_metadata),
            self._transport_settings_key,
            self._transport_webp_available,
        )

    def __deepcopy__(self, memo):
        copied = _reconstruct_transport_ready_bytes(
            bytes(self),
            self._transport_url,
            copy.deepcopy(self._transport_metadata, memo),
            copy.deepcopy(self._transport_settings_key, memo),
            self._transport_webp_available,
        )
        memo[id(self)] = copied
        return copied

    def __reduce_ex__(self, protocol):
        return (
            _reconstruct_transport_ready_bytes,
            (
                bytes(self),
                self._transport_url,
                dict(self._transport_metadata),
                self._transport_settings_key,
                self._transport_webp_available,
            ),
        )


def encode_image(source, settings, *, storage=False):
    """Encode from RGB or encoded bytes. JPEG fallback never retries a robot action."""
    resolved = _resolve_encode_settings(settings)
    if isinstance(source, bytes):
        with Image.open(io.BytesIO(source)) as original:
            rgb = original.convert("RGB")
    else:
        rgb = source.convert("RGB")
    codec = "jpeg" if storage else resolved["transport_format"]
    fallback = None
    buffer = io.BytesIO()
    if codec == "webp":
        try:
            if not features.check("webp"):
                raise OSError("webp_encoder_unavailable")
            rgb.save(buffer, format="WEBP", quality=resolved["webp_quality"], method=resolved["webp_method"])
        except (OSError, ValueError, KeyError) as error:
            codec, fallback, buffer = "jpeg", type(error).__name__, io.BytesIO()
    quality = resolved["storage_jpeg_quality"] if storage else resolved[codec + "_quality"]
    if codec == "jpeg":
        rgb.save(buffer, format="JPEG", quality=quality, subsampling=2, optimize=True)
    data = buffer.getvalue()
    metadata = dict(format=codec, quality=quality, mime_type="image/" + codec,
                    width=rgb.width, height=rgb.height, byte_size=len(data),
                    sha256=hashlib.sha256(data).hexdigest(), encoder="Pillow", encoder_version=pillow_version,
                    codec_version=features.version("webp" if codec == "webp" else "jpg"))
    if codec == "webp":
        metadata["method"] = resolved["webp_method"]
    else:
        metadata.update(subsampling="4:2:0", optimize=True)
    if fallback:
        metadata["fallback_reason"] = fallback
    return data, metadata


def _codec_settings_key(resolved):
    return tuple((key, resolved[key]) for key in _REQUIRED_CODEC_KEYS)


def encode_storage_and_transport(source, settings):
    """Encode ``source`` once for JPEG archive storage and once directly for transport WebP/JPEG."""
    resolved = _resolve_encode_settings(settings)
    if isinstance(source, bytes):
        with Image.open(io.BytesIO(source)) as original:
            rgb = original.convert("RGB")
    else:
        rgb = source.convert("RGB")
    storage_bytes, storage_meta = encode_image(rgb, resolved, storage=True)
    webp_available = bool(features.check("webp"))
    url, transport_meta = _image_url(rgb, resolved)
    wrapped = TransportReadyBytes(
        storage_bytes,
        transport_url=url,
        transport_metadata=transport_meta,
        settings_key=_codec_settings_key(resolved),
        webp_available=webp_available,
    )
    return wrapped, storage_meta


def _image_url(data, settings):
    encoded, metadata = encode_image(data, settings)
    return "data:" + metadata["mime_type"] + ";base64," + base64.b64encode(encoded).decode(), metadata


@lru_cache(maxsize=16)
def _cached_image_url(data, settings):
    return _image_url(data, dict(settings))


def image_url(data, settings):
    resolved = _resolve_encode_settings(settings)
    if isinstance(data, TransportReadyBytes):
        if (
            data._transport_settings_key == _codec_settings_key(resolved)
            and data._transport_webp_available == bool(features.check("webp"))
            and not data._transport_metadata.get("fallback_reason")
        ):
            return data._transport_url, dict(data._transport_metadata)
        data = bytes(data)
    if not isinstance(data, bytes):
        url, metadata = _image_url(data, resolved)
        return url, dict(metadata)
    # Cache only ordinary camera frames; large crops bypass the bounded cache.
    with Image.open(io.BytesIO(data)) as image:
        cacheable = len(data) <= 1024 * 1024 and image.width * image.height <= 640 * 480
    url, metadata = (_cached_image_url(data, tuple(sorted(resolved.items()))) if cacheable
                     else _image_url(data, resolved))
    if metadata.get("fallback_reason"):
        _cached_image_url.cache_clear()  # An encoder recovery must be observable.
    return url, dict(metadata)


def camera_path(camera):
    # Old runs and external fixtures used this PNG-specific field.
    return Path(camera.get("rgb_path") or camera["png_path"])


def share_capture_file(store, path, reference):
    """Keep new immutable capture paths usable without a second physical copy."""
    path = Path(path)
    if (path.is_symlink() or not path.resolve().is_relative_to(store.root)
            or path.parent.parent.name != "observations" or not path.parent.name.startswith("raw-")):
        return False
    _, stored = store.artifact(reference)
    if path.read_bytes() != stored.read_bytes():
        return False
    temporary = path.with_name(".shared-" + uuid.uuid4().hex)
    try:
        os.link(stored, temporary)
        os.replace(temporary, path)
        return True
    except OSError:
        # Cross-device/restricted filesystems retain two valid JPEG copies.
        return False
    finally:
        temporary.unlink(missing_ok=True)
