"""Thread-safe HTTP/1.1 Keep-Alive connection pool and per-endpoint image-cache tracker for external perception.

Shared by ``object_table.py`` and ``scene3d.py`` when calling the local/tunnelled VGGT service over plain ``http://``
with the unpatched stdlib ``urllib.request.urlopen``. Preserves:
- Exclusive socket checkout per in-flight request (safe for concurrent ``/object_table`` + ``/points``).
- Automatic ``TCP_NODELAY``, proxy-bypass check, and per-request socket timeout updates.
- Non-blocking idle socket liveness check (``setblocking(False)`` + ``MSG_PEEK``) plus time-bounded single-retry
  recovery when a pooled keep-alive socket hits EOF/reset during ``request()`` or within 1.0 s of send (never retrying
  fresh sockets, late mid-flight crashes, timeouts, or HTTP status responses).
- Strict respect for ``response.will_close`` (HTTP/1.0 test fixtures and ``Connection: close`` error responses are
  closed immediately and never pooled).
- Bounded per-endpoint tracking of recently uploaded ``(image_sha256, K, T, support_z)`` keys and server
  ``points_image_sha256`` capability so ``/points`` omits duplicate ``image_b64`` uploads when ``/object_table`` has
  already sent the frame, while seamlessly falling back on cache misses or legacy servers.
"""
from __future__ import annotations

import atexit
import collections
import contextlib
import hashlib
import http.client
import json
import socket
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

import numpy as np

_MAX_CONNS_PER_HOST = 8
_MAX_POOL_HOSTS = 16
_MAX_UPLOADED_KEYS_PER_ENDPOINT = 32
_STALE_SOCKET_RETRY_WINDOW_S = 1.0
_POINTS_SHA_CAP = "points_image_sha256"

_POOL_LOCK = threading.Lock()
_IDLE_CONNS: collections.OrderedDict[tuple[str, int], list[http.client.HTTPConnection]] = collections.OrderedDict()

_STATE_LOCK = threading.Lock()


class _EndpointCacheState:
    __slots__ = ("sha_mode", "uploaded", "inflight")

    def __init__(self) -> None:
        self.sha_mode: str = "unknown"  # "unknown" | "supported" | "unsupported"
        self.uploaded: collections.OrderedDict[tuple[str, bytes, bytes, bytes], None] = collections.OrderedDict()
        self.inflight: dict[tuple[str, bytes, bytes, bytes], int] = {}


_ENDPOINT_STATES: collections.OrderedDict[str, _EndpointCacheState] = collections.OrderedDict()


def _safe_close(conn: http.client.HTTPConnection | None) -> None:
    if conn is None:
        return
    with contextlib.suppress(Exception):
        conn.close()


def _is_socket_alive(sock: socket.socket | None) -> bool:
    """Return True iff ``sock`` is open with zero unread bytes and no pending EOF/error."""
    if sock is None:
        return False
    if hasattr(socket, "MSG_PEEK"):
        prev_timeout = None
        has_prev = False
        try:
            prev_timeout = sock.gettimeout()
            has_prev = True
            sock.setblocking(False)
            _ = sock.recv(1, socket.MSG_PEEK)
            # Empty bytes => peer sent FIN (EOF); non-empty bytes => unexpected unread data on idle socket.
            return False
        except BlockingIOError:
            return True
        except OSError:
            return False
        finally:
            if has_prev:
                with contextlib.suppress(OSError):
                    sock.settimeout(prev_timeout)
    return True


def _checkout_conn(key: tuple[str, int]) -> http.client.HTTPConnection | None:
    stale: list[http.client.HTTPConnection] = []
    chosen: http.client.HTTPConnection | None = None
    with _POOL_LOCK:
        bucket = _IDLE_CONNS.get(key)
        while bucket:
            cand = bucket.pop()  # LIFO: prefer most recently active warm socket
            if _is_socket_alive(getattr(cand, "sock", None)):
                chosen = cand
                break
            stale.append(cand)
        if bucket is not None and not bucket:
            _IDLE_CONNS.pop(key, None)
    for dead in stale:
        _safe_close(dead)
    return chosen


def _checkin_conn(key: tuple[str, int], conn: http.client.HTTPConnection) -> None:
    if getattr(conn, "sock", None) is None:
        _safe_close(conn)
        return
    evicted: list[http.client.HTTPConnection] = []
    with _POOL_LOCK:
        bucket = _IDLE_CONNS.get(key)
        if bucket is not None:
            _IDLE_CONNS.move_to_end(key)
        else:
            while len(_IDLE_CONNS) >= _MAX_POOL_HOSTS:
                _, old_bucket = _IDLE_CONNS.popitem(last=False)
                evicted.extend(old_bucket)
            bucket = []
            _IDLE_CONNS[key] = bucket
        if len(bucket) >= _MAX_CONNS_PER_HOST:
            evicted.append(bucket.pop(0))
        bucket.append(conn)
    for old_conn in evicted:
        _safe_close(old_conn)


def close_pool() -> None:
    """Close all idle pooled HTTP connections and reset per-endpoint cache state."""
    to_close: list[http.client.HTTPConnection] = []
    with _POOL_LOCK:
        for bucket in _IDLE_CONNS.values():
            to_close.extend(bucket)
        _IDLE_CONNS.clear()
    for conn in to_close:
        _safe_close(conn)
    with _STATE_LOCK:
        _ENDPOINT_STATES.clear()


atexit.register(close_pool)


#: 服务端 GPU 队列优先级（请求体可选字段 ``priority``：``"terminal"`` > ``"normal"`` > ``"low"``，或整数越大越优先；
#: 同级严格 FIFO；缺省 = ``"normal"``）。动作终态观测（``robot_action`` / ``robot_wait``）标 ``PRIORITY_TERMINAL``。
PRIORITY_NORMAL = "normal"
PRIORITY_TERMINAL = "terminal"


def normalize_priority(priority) -> str | int | None:
    """规范化客户端请求优先级；缺省或普通（``None`` / ``"normal"`` / ``0``）返回 ``None``（不写入请求体，保持向后兼容）。"""
    if priority is None or priority is False:
        return None
    if isinstance(priority, bool):
        return PRIORITY_TERMINAL
    if isinstance(priority, int):
        return None if priority == 0 else priority
    text = str(priority).strip().lower()
    if not text or text == PRIORITY_NORMAL:
        return None
    return text


def service_endpoints(value) -> tuple[str, ...]:
    """``features.vggt_endpoint`` 拆分为有序副本 URL 元组：单个 URL 或逗号分隔的多副本 URL 列表（空白项忽略）。"""
    return tuple(part.strip() for part in str(value or "").split(",") if part.strip())


def route_endpoint(value, affinity_key) -> str:
    """按 ``affinity_key``（episode_id）在副本列表中做最高随机权重（rendezvous）稳定哈希亲和路由。

    同一 episode 的 ``/object_table``、``/points``、``/held``、``/height`` 与 ``/session_close`` 恒落同一副本
    （共享该副本的图像/深度缓存与跟踪会话）；增删副本只迁移落在被增删副本上的 episode。单 URL 原样返回。"""
    endpoints = service_endpoints(value)
    if len(endpoints) <= 1:
        return value
    key = str(affinity_key or "")
    return max(endpoints, key=lambda ep: hashlib.sha256(f"{key}\n{ep}".encode()).digest())


def runtime_endpoint(runtime) -> str:
    """当前运行时 episode 亲和的感知服务端点（``features.vggt_endpoint`` 经 ``route_endpoint`` 路由）。"""
    features = getattr(getattr(runtime, "config", runtime), "features", runtime)
    return route_endpoint(features.vggt_endpoint, (getattr(runtime, "identity", None) or {}).get("episode_id"))


def parse_http_endpoint(endpoint: str, path: str) -> tuple[str, int, str] | None:
    """Parse ``endpoint + path`` when scheme is direct (non-proxied) ``http://`` with valid host/port; else ``None``."""
    full_url = endpoint.rstrip("/") + path
    parsed = urllib.parse.urlsplit(full_url)
    if parsed.scheme.lower() != "http" or not parsed.hostname:
        return None
    try:
        port = parsed.port or 80
    except ValueError:
        return None
    if urllib.request.getproxies().get("http") and not urllib.request.proxy_bypass(parsed.hostname):
        return None
    target = parsed.path or "/"
    if parsed.query:
        target = f"{target}?{parsed.query}"
    return parsed.hostname, port, target


def post_json_keepalive(
    host: str,
    port: int,
    target: str,
    payload_bytes: bytes,
    timeout_s: float,
    *,
    on_sent=None,
    service_error_cls=RuntimeError,
) -> tuple[int, dict]:
    """Send a JSON POST over a pooled HTTP/1.1 connection and return ``(http_status, parsed_json_dict_or_val)``.

    Fires ``on_sent`` at most once (after request bytes are written to the socket and before ``getresponse()``, or on
    exit if connection/send fails). Retries at most once using remaining timeout when a pooled socket closes with
    EOF/reset during ``request()`` or within ``_STALE_SOCKET_RETRY_WINDOW_S`` of ``request()``.
    """
    eff_timeout = max(0.01, float(timeout_s))
    t_call_start = time.monotonic()
    headers = {
        "Content-Type": "application/json",
        "Content-Length": str(len(payload_bytes)),
        "Connection": "keep-alive",
    }
    sent_fired = False

    def _fire_sent() -> None:
        nonlocal sent_fired
        if not sent_fired and callable(on_sent):
            sent_fired = True
            on_sent()

    key = (host, int(port))
    conn = _checkout_conn(key)
    reused = conn is not None

    try:
        for _attempt in range(2):
            cur_timeout = max(0.01, eff_timeout - (time.monotonic() - t_call_start))
            if conn is None:
                reused = False
                conn = http.client.HTTPConnection(host, int(port), timeout=cur_timeout)
                try:
                    conn.connect()
                except OSError as err:
                    _safe_close(conn)
                    conn = None
                    _fire_sent()
                    url_err = urllib.error.URLError(err)
                    raise service_error_cls(f"URLError:{str(url_err.reason)[:200]}") from None
                if conn.sock is not None:
                    with contextlib.suppress(OSError):
                        conn.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            else:
                conn.timeout = cur_timeout
                if conn.sock is not None:
                    try:
                        conn.sock.settimeout(cur_timeout)
                    except OSError:
                        _safe_close(conn)
                        conn = None
                        continue

            t_sent = time.monotonic()
            try:
                conn.request("POST", target, body=payload_bytes, headers=headers)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError) as err:
                _safe_close(conn)
                conn = None
                if reused:
                    reused = False
                    continue
                _fire_sent()
                url_err = urllib.error.URLError(err)
                raise service_error_cls(f"URLError:{str(url_err.reason)[:200]}") from None
            except TimeoutError as err:
                _safe_close(conn)
                conn = None
                _fire_sent()
                raise service_error_cls(f"TimeoutError:{str(err) or 'timed out'}"[:200]) from None
            except OSError as err:
                _safe_close(conn)
                conn = None
                _fire_sent()
                url_err = urllib.error.URLError(err)
                raise service_error_cls(f"URLError:{str(url_err.reason)[:200]}") from None
            except http.client.HTTPException as err:
                _safe_close(conn)
                conn = None
                _fire_sent()
                raise service_error_cls(f"{type(err).__name__}:{str(err)[:200]}") from None

            _fire_sent()

            try:
                resp = conn.getresponse()
            except TimeoutError as err:
                _safe_close(conn)
                conn = None
                raise service_error_cls(f"TimeoutError:{str(err) or 'timed out'}"[:200]) from None
            except (
                http.client.RemoteDisconnected,
                BrokenPipeError,
                ConnectionResetError,
                ConnectionAbortedError,
            ) as err:
                elapsed_since_send = time.monotonic() - t_sent
                _safe_close(conn)
                conn = None
                if reused and elapsed_since_send <= _STALE_SOCKET_RETRY_WINDOW_S:
                    reused = False
                    continue
                raise service_error_cls(f"{type(err).__name__}:{str(err)[:200]}") from None
            except (OSError, http.client.HTTPException) as err:
                _safe_close(conn)
                conn = None
                raise service_error_cls(f"{type(err).__name__}:{str(err)[:200]}") from None

            try:
                status = int(resp.status)
                raw_body = resp.read()
                will_close = bool(resp.will_close)
            except TimeoutError as err:
                _safe_close(conn)
                conn = None
                raise service_error_cls(f"TimeoutError:{str(err) or 'timed out'}"[:200]) from None
            except (OSError, http.client.HTTPException) as err:
                _safe_close(conn)
                conn = None
                raise service_error_cls(f"{type(err).__name__}:{str(err)[:200]}") from None

            if not will_close and getattr(conn, "sock", None) is not None:
                _checkin_conn(key, conn)
            else:
                _safe_close(conn)
            conn = None

            if status >= 400:
                try:
                    return status, json.loads(raw_body)
                except ValueError:
                    raise service_error_cls(f"http_{status}") from None
            try:
                return status, json.loads(raw_body)
            except ValueError as err:
                raise service_error_cls(f"{type(err).__name__}:{str(err)[:200]}") from None
    finally:
        if conn is not None:
            _safe_close(conn)
        _fire_sent()

    raise service_error_cls("http_keepalive_retry_exhausted")


def make_feature_cache_key(
    content_sha256: str,
    *,
    preprocess: str,
    pixel_domain: str = "raw",
    model: str = "vggt",
    head: str = "depth",
) -> tuple[str, str, str, str, str]:
    """同图同域特征编码复用键：严格按 `(content_sha256, preprocess, pixel_domain, model, head)` 隔离，杜绝跨原图/去畸变图盲共享。"""
    return (
        str(content_sha256).strip().lower(),
        str(preprocess).strip(),
        str(pixel_domain or "raw").strip().lower(),
        str(model).strip(),
        str(head).strip(),
    )


def post_json_endpoint(
    endpoint: str,
    path: str,
    payload: dict,
    timeout_s: float,
    *,
    on_sent=None,
    service_error_cls=RuntimeError,
) -> tuple[int, dict]:
    """面向直连 `http://` 端点复用 Keep-Alive 连接池发送 JSON POST；代理或非 HTTP 场景透明回退 `urllib.request.urlopen`。"""
    payload_bytes = json.dumps(payload).encode("utf-8")
    target_info = parse_http_endpoint(endpoint, path) if isinstance(endpoint, str) else None
    if target_info is not None:
        host, port, target = target_info
        return post_json_keepalive(
            host,
            port,
            target,
            payload_bytes,
            timeout_s,
            on_sent=on_sent,
            service_error_cls=service_error_cls,
        )
    req = urllib.request.Request(
        str(endpoint).rstrip("/") + path,
        data=payload_bytes,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    if callable(on_sent):
        on_sent()
    try:
        with urllib.request.urlopen(req, timeout=float(timeout_s)) as resp:
            return int(resp.status), json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        with contextlib.closing(err):
            raw = err.read()
        try:
            return int(err.code), json.loads(raw.decode("utf-8", errors="ignore"))
        except ValueError:
            raise service_error_cls(f"http_{err.code}") from None
    except (urllib.error.URLError, OSError, ValueError) as err:
        raise service_error_cls(f"{type(err).__name__}:{str(getattr(err, 'reason', err))[:200]}") from None


def make_image_cache_key(image_sha256: str, K, T=None, support_z: float | None = None) -> tuple[str, str]:
    """Neural feature LRU cache key decoupled from ``T`` and ``support_z``: strictly ``(image_sha256, K_digest)``."""
    _ = T, support_z
    k_digest = hashlib.sha256(np.asarray(K, dtype=np.float64).reshape(3, 3).tobytes()).hexdigest()
    return (str(image_sha256).lower(), k_digest)


def _get_endpoint_state(endpoint: str) -> _EndpointCacheState:
    ep = str(endpoint or "").rstrip("/")
    st = _ENDPOINT_STATES.get(ep)
    if st is not None:
        _ENDPOINT_STATES.move_to_end(ep)
        return st
    while len(_ENDPOINT_STATES) >= _MAX_POOL_HOSTS:
        _ENDPOINT_STATES.popitem(last=False)
    st = _EndpointCacheState()
    _ENDPOINT_STATES[ep] = st
    return st


def _apply_server_caps(st: _EndpointCacheState, answer: dict | None) -> None:
    if not isinstance(answer, dict):
        return
    caps = answer.get("caps")
    if isinstance(caps, list) and _POINTS_SHA_CAP in caps:
        st.sha_mode = "supported"
    elif str(answer.get("version") or "").startswith("object-table-v"):
        st.sha_mode = "unsupported"


def _record_uploaded(st: _EndpointCacheState, cache_key: tuple[str, bytes, bytes, bytes]) -> None:
    st.uploaded[cache_key] = None
    st.uploaded.move_to_end(cache_key)
    while len(st.uploaded) > _MAX_UPLOADED_KEYS_PER_ENDPOINT:
        st.uploaded.popitem(last=False)


def note_image_upload_started(endpoint: str, cache_key: tuple[str, bytes, bytes, bytes]) -> None:
    with _STATE_LOCK:
        st = _get_endpoint_state(endpoint)
        st.inflight[cache_key] = st.inflight.get(cache_key, 0) + 1


def note_image_upload_finished(
    endpoint: str,
    cache_key: tuple[str, bytes, bytes, bytes],
    *,
    ok: bool,
    answer: dict | None = None,
) -> None:
    with _STATE_LOCK:
        st = _get_endpoint_state(endpoint)
        rem = st.inflight.get(cache_key, 0) - 1
        if rem > 0:
            st.inflight[cache_key] = rem
        else:
            st.inflight.pop(cache_key, None)
        _apply_server_caps(st, answer)
        if ok:
            _record_uploaded(st, cache_key)


def note_image_uploaded(
    endpoint: str,
    cache_key: tuple[str, bytes, bytes, bytes],
    *,
    answer: dict | None = None,
) -> None:
    """Record a completed upload (e.g. from ``scene3d_query``) without touching concurrent ``inflight`` counts."""
    with _STATE_LOCK:
        st = _get_endpoint_state(endpoint)
        _apply_server_caps(st, answer)
        _record_uploaded(st, cache_key)


def note_server_response(endpoint: str, answer: dict | None) -> None:
    if not isinstance(answer, dict):
        return
    caps = answer.get("caps")
    if isinstance(caps, list) and _POINTS_SHA_CAP in caps:
        with _STATE_LOCK:
            st = _get_endpoint_state(endpoint)
            st.sha_mode = "supported"


def get_endpoint_sha_mode(endpoint: str) -> str:
    with _STATE_LOCK:
        st = _ENDPOINT_STATES.get(str(endpoint or "").rstrip("/"))
        return st.sha_mode if st is not None else "unknown"


def should_try_points_sha256(endpoint: str, cache_key: tuple[str, bytes, bytes, bytes]) -> bool:
    """Return True when ``endpoint`` has not rejected ``image_sha256``-only ``/points`` and ``cache_key`` was
    already uploaded or is currently in flight to ``endpoint``."""
    with _STATE_LOCK:
        st = _ENDPOINT_STATES.get(str(endpoint or "").rstrip("/"))
        if st is None or st.sha_mode == "unsupported":
            return False
        return cache_key in st.uploaded or cache_key in st.inflight


def evict_cached_image_key(
    endpoint: str,
    cache_key: tuple[str, bytes, bytes, bytes],
    *,
    legacy_unsupported: bool = False,
) -> None:
    with _STATE_LOCK:
        st = _get_endpoint_state(endpoint)
        st.uploaded.pop(cache_key, None)
        if legacy_unsupported:
            st.sha_mode = "unsupported"
