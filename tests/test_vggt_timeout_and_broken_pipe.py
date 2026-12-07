"""Unit & local HTTP contract tests for VGGT timeout, BrokenPipeError, and queue HoL fixes.

Covers:
1. ``H._send()`` cleanly swallows ``BrokenPipeError`` / ``ConnectionResetError`` / ``TimeoutError`` / ``OSError``
   with a single-line log (no traceback spam) and increments ``STATS['client_disconnects']``.
2. ``worker()`` + ``do_POST()`` skip cancelled/abandoned jobs and jobs with insufficient remaining
   execution budget (``(deadline - time.monotonic()) < min(min_exec_s, timeout_s * 0.25)``) without
   invoking GPU inference, preventing head-of-line blocking while preserving short-timeout unit tests.
3. ``obs3d._object_table()`` and ``obs3d._scene3d_fetch()`` pass positive ``slack_s > 0`` (``>= 3.0s``
   at production ``timeout_s >= 5.0s``) all the way to ``query_service()``, so server ``504 timeout_in_queue``
   completes cleanly before the client closes the TCP socket.
"""
from __future__ import annotations

NI_RUA_TEST_TIER = "unit"

import io
import json
import os
import queue
import socket
import struct
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from ni_rua.core.config import Config
from ni_rua.core.storage.store import Store
from ni_rua.perception.external import object_table, obs3d, scene3d
from ni_rua.perception.scene.store import SceneStore
from services.vggt_height import vggt_height_service as vggt_svc
from support.geometry_fixture import IDENTITY
from support.perception_fixtures import two_camera_observation


def _http_json(url: str, body: dict | None = None, *, method: str = "POST", timeout: float = 10.0) -> tuple[int, dict]:
    data = json.dumps(body).encode() if body is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, json.loads(resp.read())
    except urllib.error.HTTPError as err:
        return err.code, json.loads(err.read())


class _FailingWriter:
    def __init__(self, exc: BaseException):
        self._exc = exc

    def write(self, _data: bytes) -> int:
        raise self._exc


class TestVggtSendBrokenPipe(unittest.TestCase):
    def test_h_send_swallows_socket_errors_without_raising_or_traceback(self) -> None:
        logged_lines: list[str] = []

        def _capture_log(*parts) -> None:
            logged_lines.append(" ".join(str(p) for p in parts))

        for exc_cls in (BrokenPipeError, ConnectionResetError, TimeoutError, OSError):
            with self.subTest(exc=exc_cls.__name__):
                handler = vggt_svc.H.__new__(vggt_svc.H)
                handler.path = "/object_table"
                handler.close_connection = False
                handler.wfile = _FailingWriter(exc_cls("peer closed"))
                handler.send_response = lambda _code: None
                handler.send_header = lambda _k, _v: None
                handler.end_headers = lambda: None

                before = vggt_svc.STATS["client_disconnects"]
                logged_lines.clear()
                with mock.patch.object(vggt_svc, "log", side_effect=_capture_log):
                    handler._send(200, {"status": "ok"})

                self.assertTrue(handler.close_connection)
                self.assertEqual(vggt_svc.STATS["client_disconnects"], before + 1)
                self.assertEqual(len(logged_lines), 1)
                self.assertNotIn("\n", logged_lines[0])
                self.assertNotIn("Traceback", logged_lines[0])
                self.assertIn("client_disconnect", logged_lines[0])
                self.assertIn(exc_cls.__name__, logged_lines[0])

    def test_h_send_catches_disconnect_during_end_headers(self) -> None:
        handler = vggt_svc.H.__new__(vggt_svc.H)
        handler.path = "/points"
        handler.close_connection = False
        handler.wfile = io.BytesIO()
        handler.send_response = lambda _code: None
        handler.send_header = lambda _k, _v: None

        def _fail_headers() -> None:
            raise ConnectionResetError("connection reset by peer")

        handler.end_headers = _fail_headers
        before = vggt_svc.STATS["client_disconnects"]
        with mock.patch.object(vggt_svc, "log"):
            handler._send(504, {"status": "error", "error": "timeout_in_queue"})
        self.assertTrue(handler.close_connection)
        self.assertEqual(vggt_svc.STATS["client_disconnects"], before + 1)


class TestVggtWorkerAbandonmentAndBudget(unittest.TestCase):
    def setUp(self) -> None:
        self._orig_min_exec = vggt_svc.args.min_exec_s
        self._orig_handle = vggt_svc.handle
        self._orig_object_table = vggt_svc.object_table
        self._orig_points = vggt_svc.points
        self._srv = ThreadingHTTPServer(("127.0.0.1", 0), vggt_svc.H)
        self._srv.daemon_threads = True
        self._port = self._srv.server_address[1]
        self._url = f"http://127.0.0.1:{self._port}"
        self._srv_thread = threading.Thread(target=self._srv.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
        self._srv_thread.start()

    def tearDown(self) -> None:
        self._srv.shutdown()
        self._srv.server_close()
        vggt_svc.args.min_exec_s = self._orig_min_exec
        vggt_svc.handle = self._orig_handle
        vggt_svc.object_table = self._orig_object_table
        vggt_svc.points = self._orig_points

    def test_effective_min_exec_s_scales_safely_for_short_timeouts(self) -> None:
        self.assertAlmostEqual(vggt_svc._effective_min_exec_s(10.0, 1.5), 1.5)
        self.assertAlmostEqual(vggt_svc._effective_min_exec_s(60.0, 1.5), 1.5)
        self.assertAlmostEqual(vggt_svc._effective_min_exec_s(2.0, 1.5), 0.5)
        self.assertAlmostEqual(vggt_svc._effective_min_exec_s(0.4, 1.5), 0.1)
        self.assertAlmostEqual(vggt_svc._effective_min_exec_s(10.0, 0.0), 0.0)
        self.assertAlmostEqual(vggt_svc._effective_min_exec_s(None, 1.5), 1.5)

    def test_worker_skips_insufficient_budget_job_without_calling_gpu_fn(self) -> None:
        """A job whose remaining budget < min(min_exec_s, timeout_s * 0.25) skips GPU work and returns 504."""
        vggt_svc.args.min_exec_s = 1.5
        head_entered = threading.Event()
        head_release = threading.Event()
        executed: list[str] = []

        def _fake_handle(req: dict) -> dict:
            rid = req.get("req_id", "?")
            executed.append(rid)
            if rid == "blocker":
                head_entered.set()
                head_release.wait(timeout=3.0)
            return {"status": "ok", "req_id": rid}

        vggt_svc.handle = _fake_handle
        skipped_before = vggt_svc.STATS["skipped_insufficient_budget"]
        abandoned_before = vggt_svc.STATS["abandoned"]

        t_head = threading.Thread(
            target=lambda: _http_json(f"{self._url}/height", {"req_id": "blocker", "timeout_s": 5.0}),
            daemon=True,
        )
        t_head.start()
        self.assertTrue(head_entered.wait(timeout=1.5))

        # Queue a second job with timeout_s=0.8 -> effective min_exec_s = 0.20s.
        # Hold the blocker for 0.65s so remaining budget when dequeued is ~0.15s < 0.20s (still > 0!).
        low_budget_res: dict[str, object] = {}

        def _call_low_budget() -> None:
            low_budget_res["code"], low_budget_res["body"] = _http_json(
                f"{self._url}/height",
                {"req_id": "low_budget", "timeout_s": 0.8},
                timeout=5.0,
            )

        t_low = threading.Thread(target=_call_low_budget, daemon=True)
        t_low.start()
        time.sleep(0.65)
        head_release.set()
        t_low.join(timeout=3.0)
        t_head.join(timeout=3.0)

        self.assertEqual(low_budget_res.get("code"), 504)
        body = low_budget_res.get("body")
        assert isinstance(body, dict)
        self.assertEqual(body.get("error"), "timeout_in_queue")
        self.assertEqual(body.get("reason"), "insufficient_exec_budget")
        self.assertEqual(executed, ["blocker"])
        self.assertGreaterEqual(vggt_svc.STATS["skipped_insufficient_budget"], skipped_before + 1)
        self.assertGreaterEqual(vggt_svc.STATS["abandoned"], abandoned_before + 1)

        # Follow-up short-timeout live request still executes normally when dequeued promptly.
        code_ok, body_ok = _http_json(f"{self._url}/height", {"req_id": "short_live", "timeout_s": 0.5}, timeout=5.0)
        self.assertEqual(code_ok, 200)
        self.assertEqual(body_ok.get("req_id"), "short_live")
        self.assertEqual(executed, ["blocker", "short_live"])

    def test_worker_skips_cancelled_job_without_calling_gpu_fn(self) -> None:
        """When do_POST times out waiting on job['done'], worker skips GPU execution for that abandoned job."""
        vggt_svc.args.min_exec_s = 1.5
        head_entered = threading.Event()
        head_release = threading.Event()
        executed: list[str] = []

        def _fake_handle(req: dict) -> dict:
            rid = req.get("req_id", "?")
            executed.append(rid)
            if rid == "head":
                head_entered.set()
                head_release.wait(timeout=3.0)
            return {"status": "ok", "req_id": rid}

        vggt_svc.handle = _fake_handle
        abandoned_before = vggt_svc.STATS["abandoned"]

        t_head = threading.Thread(
            target=lambda: _http_json(f"{self._url}/height", {"req_id": "head", "timeout_s": 5.0}),
            daemon=True,
        )
        t_head.start()
        self.assertTrue(head_entered.wait(timeout=1.5))

        code_to, body_to = _http_json(
            f"{self._url}/height",
            {"req_id": "abandoned_req", "timeout_s": 0.05},
            timeout=5.0,
        )
        self.assertEqual(code_to, 504)
        self.assertEqual(body_to.get("error"), "timeout_in_queue")

        head_release.set()
        t_head.join(timeout=3.0)

        code_next, body_next = _http_json(f"{self._url}/height", {"req_id": "after", "timeout_s": 2.0}, timeout=5.0)
        self.assertEqual(code_next, 200)
        self.assertEqual(body_next.get("req_id"), "after")
        self.assertEqual(executed, ["head", "after"])
        self.assertGreaterEqual(vggt_svc.STATS["abandoned"], abandoned_before + 1)

    def test_live_http_early_client_disconnect_does_not_crash_server(self) -> None:
        """A client closing its socket mid-request increments client_disconnects cleanly and leaves server healthy."""
        entered = threading.Event()
        release = threading.Event()

        def _slow_handle(_req: dict) -> dict:
            entered.set()
            release.wait(timeout=2.0)
            return {"status": "ok"}

        vggt_svc.handle = _slow_handle
        disconnects_before = vggt_svc.STATS["client_disconnects"]

        payload = json.dumps({"timeout_s": 5.0}).encode()
        raw_req = (
            f"POST /height HTTP/1.1\r\n"
            f"Host: 127.0.0.1:{self._port}\r\n"
            f"Content-Type: application/json\r\n"
            f"Content-Length: {len(payload)}\r\n"
            f"Connection: close\r\n\r\n"
        ).encode() + payload

        with socket.create_connection(("127.0.0.1", self._port), timeout=2.0) as sock:
            sock.sendall(raw_req)
            self.assertTrue(entered.wait(timeout=1.5))
            # Abort (linger 0: RST, not FIN). After a graceful FIN the server's first write still succeeds and only
            # a later write can fail, so whether the disconnect is seen would depend on RST/write timing.
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
        # Socket is now reset; release worker so H._send() hits BrokenPipeError/ConnectionResetError.
        release.set()

        # Server must stay responsive and record the disconnect cleanly.
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and vggt_svc.STATS["client_disconnects"] == disconnects_before:
            time.sleep(0.02)
        self.assertGreaterEqual(vggt_svc.STATS["client_disconnects"], disconnects_before + 1)
        code_h, health_body = _http_json(f"{self._url}/health", method="GET")
        self.assertEqual(code_h, 200)
        self.assertGreaterEqual(health_body["client_disconnects"], disconnects_before + 1)


class TestObs3dPositiveSlack(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = self.enterContext(tempfile.TemporaryDirectory())
        self.artifacts = Store(self.tmp_dir, IDENTITY)
        self.addCleanup(self.artifacts.close)
        self.scene = SceneStore(
            Path(self.tmp_dir) / "scene",
            self.artifacts.resolve_artifact,
            self.artifacts.put_artifact,
        )
        self.bundle, _ = two_camera_observation(self.artifacts)
        self.scene.import_observation(self.bundle)

    def _make_runtime(self, *, endpoint: str = "http://127.0.0.1:8331", timeout_s: float = 10.0):
        config = Config().with_overrides(
            {
                "features": {
                    "external_perception": False,
                    "object_table_observe": True,
                    "scene3d_observe": True,
                    "vggt_endpoint": endpoint,
                    "vggt_support_z_m": 0.765,
                    "vggt_timeout_s": 60.0,
                    "obs3d_timeout_s": timeout_s,
                    "obs3d_max_objects": 10,
                    "trajectory_preview": False,
                }
            }
        )
        return SimpleNamespace(
            config=config,
            scene=self.scene,
            image_settings=None,
            identity=dict(IDENTITY),
            store=self.artifacts,
            features=config.features,
        )

    def test_obs3d_http_slack_helper_values_and_overrides(self) -> None:
        rt = self._make_runtime(timeout_s=10.0)
        self.assertGreaterEqual(obs3d._obs3d_http_slack_s(rt, 10.0), 3.0)
        self.assertGreaterEqual(obs3d._obs3d_http_slack_s(rt, 60.0), 12.0)
        self.assertGreaterEqual(obs3d._obs3d_http_slack_s(rt, 5.0), 3.0)
        self.assertGreater(obs3d._obs3d_http_slack_s(rt, 1.0), 0.0)
        self.assertLess(obs3d._obs3d_http_slack_s(rt, 1.0), 1.0)
        self.assertGreater(obs3d._obs3d_http_slack_s(rt, 0.03), 0.0)

        with mock.patch.dict(os.environ, {"NI_RUA_OBS3D_TIMEOUT_SLACK_S": "4.5"}):
            self.assertAlmostEqual(obs3d._obs3d_http_slack_s(rt, 10.0), 4.5)

        override_rt = SimpleNamespace(config=SimpleNamespace(features=SimpleNamespace(obs3d_timeout_slack_s=6.0)))
        self.assertAlmostEqual(obs3d._obs3d_http_slack_s(override_rt, 10.0), 6.0)

    def test_obs3d_passes_positive_slack_s_to_object_table_and_scene3d_query_service(self) -> None:
        rt = self._make_runtime(timeout_s=10.0)
        obs_id = self.bundle["observation_id"]

        ot_calls: list[tuple[float, float]] = []
        s3_calls: list[tuple[float, float]] = []

        def _fake_ot_query_service(_endpoint, _body, timeout_s, slack_s=5.0, *, on_sent=None):
            if callable(on_sent):
                on_sent()
            ot_calls.append((timeout_s, slack_s))
            raise object_table.ServiceError("timeout_in_queue")

        def _fake_s3_query_service(_endpoint, _body, timeout_s, slack_s=5.0):
            s3_calls.append((timeout_s, slack_s))
            raise scene3d.ServiceError("timeout_in_queue")

        with (
            mock.patch.object(object_table, "query_service", side_effect=_fake_ot_query_service),
            mock.patch.object(scene3d, "query_service", side_effect=_fake_s3_query_service),
        ):
            shown_ot, _, _ = obs3d._object_table(rt, obs_id, 10.0, 10)
            res_s3, _ = obs3d._scene3d_fetch(rt, obs_id, 10.0)

        self.assertEqual(shown_ot, "unavailable: timeout")
        self.assertEqual(res_s3["status"], "unknown")
        self.assertEqual(len(ot_calls), 1)
        self.assertEqual(len(s3_calls), 1)
        self.assertAlmostEqual(ot_calls[0][0], 10.0)
        self.assertGreaterEqual(ot_calls[0][1], 3.0)
        self.assertAlmostEqual(s3_calls[0][0], 10.0)
        self.assertGreaterEqual(s3_calls[0][1], 3.0)

    def test_end_to_end_server_504_beats_client_socket_timeout_zero_broken_pipe(self) -> None:
        """With positive slack_s, server 504 timeout_in_queue arrives cleanly with zero BrokenPipeError."""
        orig_ot = vggt_svc.object_table
        orig_handle = vggt_svc.handle
        srv = ThreadingHTTPServer(("127.0.0.1", 0), vggt_svc.H)
        srv.daemon_threads = True
        port = srv.server_address[1]
        url = f"http://127.0.0.1:{port}"
        threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True).start()
        self.addCleanup(srv.server_close)
        self.addCleanup(srv.shutdown)

        head_entered = threading.Event()
        head_release = threading.Event()

        def _blocking_handle(_req: dict) -> dict:
            head_entered.set()
            head_release.wait(timeout=3.0)
            return {"status": "ok"}

        vggt_svc.handle = _blocking_handle
        vggt_svc.object_table = lambda _req: {"status": "ok", "objects": []}
        disconnects_before = vggt_svc.STATS["client_disconnects"]
        try:
            t_head = threading.Thread(
                target=lambda: _http_json(f"{url}/height", {"timeout_s": 5.0}),
                daemon=True,
            )
            t_head.start()
            self.assertTrue(head_entered.wait(timeout=1.5))

            rt = self._make_runtime(endpoint=url, timeout_s=1.0)
            shown, overlay, res = obs3d._object_table(rt, self.bundle["observation_id"], 0.3, 10)
            self.assertEqual(shown, "unavailable: timeout")
            self.assertIsNone(overlay)
            self.assertIn("timeout_in_queue", str(res.get("reason") or ""))
            self.assertEqual(vggt_svc.STATS["client_disconnects"], disconnects_before)
        finally:
            head_release.set()
            t_head.join(timeout=3.0)
            vggt_svc.handle = orig_handle
            vggt_svc.object_table = orig_ot


class TestVggtPriorityRoutingAndReuse(unittest.TestCase):
    """P0-2 契约回归：多副本 episode 亲和路由、服务端优先级队列（同级 FIFO）与同帧重建缓存复用。"""

    def setUp(self) -> None:
        self._tmp_dir = self.enterContext(tempfile.TemporaryDirectory())
        self.store = Store(Path(self._tmp_dir) / "run", dict(IDENTITY))
        self.addCleanup(self.store.close)
        self.scene = SceneStore(
            Path(self._tmp_dir) / "scene",
            self.store.resolve_artifact,
            self.store.put_artifact,
        )
        self.bundle, _ = two_camera_observation(self.store)
        self.scene.import_observation(self.bundle)

    def _make_runtime(self, *, endpoint: str, episode_id: str = "ep_alpha", timeout_s: float = 5.0):
        cfg = Config().with_overrides(
            {
                "features": {
                    "external_perception": True,
                    "object_table_observe": True,
                    "scene3d_observe": True,
                    "object_table": True,
                    "scene3d": True,
                    "vggt_endpoint": endpoint,
                    "vggt_support_z_m": 0.765,
                    "obs3d_timeout_s": timeout_s,
                    "vggt_timeout_s": timeout_s,
                }
            }
        )
        identity = {**IDENTITY, "episode_id": episode_id}
        return SimpleNamespace(
            config=cfg,
            identity=identity,
            scene=self.scene,
            store=self.store,
            image_settings=None,
        )

    def test_multi_endpoint_affinity_single_url_compat_and_internal_diagnostics(self) -> None:
        """单 URL 原样兼容；多副本按 episode_id 稳定亲和且路由信息仅落内部事件、严禁进模型载荷。"""
        from ni_rua.perception.external._service_http import route_endpoint, service_endpoints
        from ni_rua.runtime.actions.rollout_tracker import notify_session_close

        single = "http://127.0.0.1:28331"
        self.assertEqual(service_endpoints(single), (single,))
        self.assertEqual(route_endpoint(single, "ep_any"), single)

        multi = "http://127.0.0.1:28331, http://127.0.0.1:28332 , http://127.0.0.1:28333"
        eps = service_endpoints(multi)
        self.assertEqual(eps, ("http://127.0.0.1:28331", "http://127.0.0.1:28332", "http://127.0.0.1:28333"))
        chosen = route_endpoint(multi, "ep_stable_42")
        self.assertIn(chosen, eps)
        for _ in range(10):
            self.assertEqual(route_endpoint(multi, "ep_stable_42"), chosen)
        # 覆盖多个 episode 时分布到多个副本而非硬编码首副本
        spread = {route_endpoint(multi, f"ep_{i}") for i in range(40)}
        self.assertEqual(spread, set(eps))

        # 验证 /object_table、/points 与 /session_close 落到同一亲和副本，且 reply="action" 携带 priority="terminal"
        ot_calls: list[tuple[str, dict]] = []
        s3_calls: list[tuple[str, dict]] = []
        close_urls: list[str] = []

        def _fake_ot(endpoint, body, *_a, on_sent=None, **_kw):
            if callable(on_sent):
                on_sent()
            ot_calls.append((endpoint, dict(body)))
            return {"status": "ok", "version": "object-table-v6", "objects": [], "support_z_m": 0.765}

        def _fake_s3(endpoint, body, *_a, **_kw):
            s3_calls.append((endpoint, dict(body)))
            raise scene3d.ServiceError("stub_stop")

        def _fake_urlopen(req, timeout=None):
            close_urls.append(req.full_url)
            class _Resp:
                def __enter__(self): return self
                def __exit__(self, *a): return False
                def read(self, n=-1): return b'{"status":"ok"}'
            return _Resp()

        ep_id = str(IDENTITY["episode_id"])
        chosen_ep = route_endpoint(multi, ep_id)
        rt_action = self._make_runtime(endpoint=multi, episode_id=ep_id)
        with (
            mock.patch.object(object_table, "query_service", side_effect=_fake_ot),
            mock.patch.object(scene3d, "query_service", side_effect=_fake_s3),
            mock.patch("urllib.request.urlopen", side_effect=_fake_urlopen),
        ):
            parts_action = obs3d.attachments(rt_action, self.bundle, {"turn": 1}, reply="action")
            # 默认懒拉模式下附着期零 `/points` 请求，按需水合时沿用同一亲和副本与 priority="terminal"
            self.assertEqual(len(ot_calls), 1)
            self.assertEqual(len(s3_calls), 0)
            obs3d.ensure_scene3d_hydrated(rt_action, self.bundle["observation_id"])
            notify_session_close(multi, ep_id)

        self.assertEqual(len(ot_calls), 1)
        self.assertEqual(len(s3_calls), 1)
        self.assertEqual(ot_calls[0][0], chosen_ep)
        self.assertEqual(s3_calls[0][0], chosen_ep)
        self.assertEqual(ot_calls[0][1].get("priority"), "terminal")
        self.assertEqual(s3_calls[0][1].get("priority"), "terminal")
        self.assertEqual(close_urls, [f"{chosen_ep}/session_close"])

        # 模型可见 StructuredText 不得包含任何 endpoint/路由诊断元数据
        shown = parts_action[0].value
        self.assertNotIn("endpoint", shown)
        self.assertNotIn("endpoint_pool_size", shown)
        self.assertNotIn("priority", shown)
        self.assertNotIn("endpoint", shown["scene3d"])
        self.assertNotIn("priority", shown["scene3d"])

        # 内部诊断事件（world_kind=internal）记录了实际路由副本与优先级
        attached_events = self.store.events_by_type(["geometry.obs3d_attached"])
        self.assertTrue(attached_events)
        last_ev = attached_events[-1]
        self.assertEqual(last_ev.get("world_kind"), "internal")
        payload = last_ev.get("payload") or {}
        self.assertEqual(payload.get("endpoint"), chosen_ep)
        self.assertEqual(payload.get("endpoint_pool_size"), 3)
        self.assertEqual(payload.get("priority"), "terminal")

        # reply="observe" 保持向后兼容：不写入 priority 字段（含按需水合与 eager 路径）
        ot_calls.clear()
        s3_calls.clear()
        rt_obs = self._make_runtime(endpoint=single, episode_id=ep_id)
        with (
            mock.patch.object(object_table, "query_service", side_effect=_fake_ot),
            mock.patch.object(scene3d, "query_service", side_effect=_fake_s3),
        ):
            obs3d.attachments(rt_obs, self.bundle, {"turn": 2}, reply="observe")
            self.assertEqual(len(s3_calls), 0)
            obs3d.ensure_scene3d_hydrated(rt_obs, self.bundle["observation_id"])
        self.assertEqual(ot_calls[0][0], single)
        self.assertNotIn("priority", ot_calls[0][1])
        self.assertNotIn("priority", s3_calls[0][1])

        # eager 场景（multiview_scene3d=True）附着期立即同步拉取 `/points` 且保持同亲和副本与 priority
        ot_calls.clear()
        s3_calls.clear()
        rt_eager = self._make_runtime(endpoint=multi, episode_id=ep_id)
        rt_eager.config = rt_eager.config.with_overrides({"features": {"multiview_scene3d": True}})
        rt_eager.features = rt_eager.config.features
        with (
            mock.patch.object(object_table, "query_service", side_effect=_fake_ot),
            mock.patch.object(scene3d, "query_service", side_effect=_fake_s3),
        ):
            obs3d.attachments(rt_eager, self.bundle, {"turn": 3}, reply="action")
        self.assertEqual(len(ot_calls), 1)
        self.assertEqual(len(s3_calls), 1)
        self.assertEqual(s3_calls[0][0], chosen_ep)
        self.assertEqual(s3_calls[0][1].get("priority"), "terminal")

    def test_server_priority_queue_ordering_and_fifo_within_level(self) -> None:
        """服务端队列按 terminal > normal(缺省) > low 出队，同优先级严格保持入队 FIFO 顺序。"""
        orig_handle = vggt_svc.handle
        srv = ThreadingHTTPServer(("127.0.0.1", 0), vggt_svc.H)
        srv.daemon_threads = True
        port = srv.server_address[1]
        url = f"http://127.0.0.1:{port}"
        threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True).start()
        self.addCleanup(srv.server_close)
        self.addCleanup(srv.shutdown)

        head_entered = threading.Event()
        head_release = threading.Event()
        executed: list[str] = []

        def _ordered_handle(req: dict) -> dict:
            rid = str(req.get("req_id") or "")
            executed.append(rid)
            if rid == "blocker":
                head_entered.set()
                head_release.wait(timeout=3.0)
            return {"status": "ok", "req_id": rid}

        vggt_svc.handle = _ordered_handle
        try:
            t_head = threading.Thread(
                target=lambda: _http_json(f"{url}/height", {"req_id": "blocker", "timeout_s": 5.0}),
                daemon=True,
            )
            t_head.start()
            self.assertTrue(head_entered.wait(timeout=1.5))

            # 依次排队入队，通过 Q.qsize() 确认前一条已入堆后再发下一条，消除线程调度不确定性
            specs = [
                ("normal_default_1", None),
                ("normal_explicit_2", "normal"),
                ("low_1", "low"),
                ("terminal_1", "terminal"),
                ("terminal_2", "terminal"),
            ]
            threads: list[threading.Thread] = []
            results: dict[str, tuple[int, dict]] = {}
            for idx, (rid, prio) in enumerate(specs, start=1):
                body = {"req_id": rid, "timeout_s": 5.0}
                if prio is not None:
                    body["priority"] = prio

                def _send(r_id=rid, b=body):
                    results[r_id] = _http_json(f"{url}/height", b, timeout=5.0)

                th = threading.Thread(target=_send, daemon=True)
                th.start()
                threads.append(th)
                deadline = time.monotonic() + 2.0
                while vggt_svc.Q.qsize() < idx and time.monotonic() < deadline:
                    time.sleep(0.005)
                self.assertEqual(vggt_svc.Q.qsize(), idx)

            head_release.set()
            t_head.join(timeout=3.0)
            for th in threads:
                th.join(timeout=3.0)

            for rid, _ in specs:
                self.assertEqual(results[rid][0], 200)
            self.assertEqual(
                executed,
                ["blocker", "terminal_1", "terminal_2", "normal_default_1", "normal_explicit_2", "low_1"],
            )
        finally:
            head_release.set()
            vggt_svc.handle = orig_handle

    def test_same_frame_object_table_and_points_reuse_depth_and_reconstruction(self) -> None:
        """同帧 /object_table 后紧跟 image_sha256 /points：零重复 VGGT 推理、零重复反投影/RANSAC 重建，且改参不误命中。"""
        import base64
        import hashlib
        import numpy as np
        from PIL import Image

        buf = io.BytesIO()
        Image.new("RGB", (32, 24), color=(120, 140, 160)).save(buf, format="PNG")
        img_bytes = buf.getvalue()
        img_sha = hashlib.sha256(img_bytes).hexdigest()
        K = np.array([[40.0, 0.0, 16.0], [0.0, 40.0, 12.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        # 相机位于 z=1.5m 垂直向下看桌面 z=0.765m（距相机 0.735m）
        T = np.array(
            [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, -1.0, 0.0, 0.0],
                [0.0, 0.0, -1.0, 1.5],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        support_z = 0.765
        fake_depth = np.full((24, 32), 0.735, dtype=np.float32)
        fake_conf = np.full((24, 32), 10.0, dtype=np.float32)

        vggt_calls = 0
        recon_calls = 0
        orig_run = vggt_svc._run_vggt_batch
        orig_recon = vggt_svc._reconstruct_from_depth
        key = vggt_svc.image_key(img_bytes, K)

        def _fake_run(imgs):
            nonlocal vggt_calls
            vggt_calls += 1
            return [fake_depth.copy() for _ in imgs], [fake_conf.copy() for _ in imgs], "mock", 0.01

        def _spy_recon(*a, **kw):
            nonlocal recon_calls
            recon_calls += 1
            return orig_recon(*a, **kw)

        with vggt_svc.CLOCK:
            vggt_svc.CACHE.pop(key, None)
        rec_hits_before = vggt_svc.STATS["rec_cache_hits"]
        vggt_svc._run_vggt_batch = _fake_run
        vggt_svc._reconstruct_from_depth = _spy_recon
        try:
            # 1) 模拟 /object_table 首次处理该帧
            _, hit1, rec1 = vggt_svc._entry_with_rec(img_bytes, K, T, support_z)
            self.assertFalse(hit1)
            self.assertEqual(vggt_calls, 1)
            self.assertEqual(recon_calls, 1)

            # 2) 同帧紧随 /points（仅传 image_sha256，不重复上传 image_b64）：命中深度缓存 + 重建缓存
            pts_res = vggt_svc.points(
                {
                    "image_sha256": img_sha,
                    "K": K.tolist(),
                    "T_world_camera": T.tolist(),
                    "support_z_m": support_z,
                    "voxel_m": 0.01,
                }
            )
            self.assertEqual(pts_res["status"], "ok")
            self.assertTrue(pts_res["cache_hit"])
            self.assertGreater(pts_res["n_points"], 0)
            self.assertTrue(base64.b64decode(pts_res["npz_b64"]))
            self.assertEqual(vggt_calls, 1)
            self.assertEqual(recon_calls, 1)
            self.assertEqual(vggt_svc.STATS["rec_cache_hits"], rec_hits_before + 1)
            self.assertAlmostEqual(pts_res["scale"], rec1["s"], places=6)

            # 3) 变更 support_z_m 后不误用旧 rec，但仍复用深度图（不重跑 VGGT）
            pts_res2 = vggt_svc.points(
                {
                    "image_sha256": img_sha,
                    "K": K.tolist(),
                    "T_world_camera": T.tolist(),
                    "support_z_m": support_z + 0.05,
                    "voxel_m": 0.01,
                }
            )
            self.assertEqual(pts_res2["status"], "ok")
            self.assertTrue(pts_res2["cache_hit"])
            self.assertEqual(vggt_calls, 1)
            self.assertEqual(recon_calls, 2)
        finally:
            vggt_svc._run_vggt_batch = orig_run
            vggt_svc._reconstruct_from_depth = orig_recon
            with vggt_svc.CLOCK:
                vggt_svc.CACHE.pop(key, None)

    def test_sam31_wait_does_not_block_other_vggt_and_points_cache_hit_bypasses_queue(self) -> None:
        """S0 解阻塞验证：object_table 内 VGGT GPU 与远程 SAM 3.1 真正并发、慢 SAM 3.1 不堵死另一帧 VGGT、/points 缓存命中绕过阻塞队列。"""
        import base64
        import hashlib
        import io
        import numpy as np
        from PIL import Image

        # 确认高并发 HTTP 服务类显式提升 listen backlog 与连接复用配置
        self.assertGreaterEqual(vggt_svc.VggtHTTPServer.request_queue_size, 128)
        self.assertTrue(vggt_svc.VggtHTTPServer.allow_reuse_address)
        self.assertTrue(vggt_svc.VggtHTTPServer.daemon_threads)

        H, W = 16, 16
        K = np.array([[50.0, 0.0, 8.0], [0.0, 50.0, 8.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        T = np.eye(4, dtype=np.float64)
        T[:3, :3] = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]])
        T[:3, 3] = np.array([0.0, 0.0, 1.4])
        support_z = 0.765

        def _make_png(val: int) -> tuple[bytes, str, str]:
            buf = io.BytesIO()
            Image.fromarray(np.full((H, W, 3), val, dtype=np.uint8)).save(buf, format="PNG")
            raw = buf.getvalue()
            return raw, base64.b64encode(raw).decode("ascii"), hashlib.sha256(raw).hexdigest()

        raw_a, b64_a, sha_a = _make_png(111)
        raw_b, b64_b, sha_b = _make_png(222)
        key_a = vggt_svc.image_key(raw_a, K)
        key_b = vggt_svc.image_key(raw_b, K)

        orig_run = vggt_svc._run_vggt_batch
        orig_recon = vggt_svc._reconstruct_from_depth
        orig_seg = vggt_svc.sam31_segment
        orig_handle = vggt_svc.handle
        orig_mode = vggt_svc.OT.get("seg_backend")

        sam_a_started = threading.Event()
        vggt_a_entered = threading.Event()
        release_sam_a = threading.Event()
        vggt_b_done = threading.Event()
        overlap_observed = threading.Event()

        def _fake_run(images_rgb):
            # 识别图 A（111）与图 B（222）
            is_a = int(images_rgb[0][0, 0, 0]) < 160
            if is_a:
                vggt_a_entered.set()
                if sam_a_started.wait(timeout=1.5):
                    overlap_observed.set()
            else:
                vggt_b_done.set()
            depths = [np.ones((H, W), dtype=np.float32) * 0.635 for _ in images_rgb]
            confs = [np.ones((H, W), dtype=np.float32) * 2.0 for _ in images_rgb]
            return depths, confs, "mock", 0.01

        def _fake_recon(depth, conf, K_in, T_in, sz, vggt_s=0.01, backend="mock", **kwargs):
            yy, xx = np.mgrid[0:H, 0:W]
            X = np.zeros((H, W, 3), dtype=np.float32)
            X[..., 0] = (xx - 8.0) * 0.02
            X[..., 1] = (yy - 8.0) * 0.02
            X[..., 2] = float(sz) + 0.04
            return dict(
                X=X,
                conf=conf,
                conf_p10=0.1,
                s=1.0,
                hw=(H, W),
                table={"n": 100, "z_m": float(sz), "rms_m": 0.001},
                vggt_s=float(vggt_s),
                surfaces=[],
                sigma_fit_m=0.002,
                scale_uncertainty_rel=0.0,
            )

        def _fake_sam_segment(img_b64, phrases, cfg, h_in, w_in, timeout_s=60.0, **kwargs):
            if img_b64 == b64_a:
                sam_a_started.set()
                release_sam_a.wait(timeout=3.0)
            m = np.zeros((h_in, w_in), dtype=bool)
            m[4:12, 4:12] = True
            return [(m, 0, 0.9)], [1], {"total_s": 0.01}, 12.0, [0.9]

        srv = vggt_svc.VggtHTTPServer(("127.0.0.1", 0), vggt_svc.H)
        port = srv.server_address[1]
        url = f"http://127.0.0.1:{port}"
        threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True).start()
        self.addCleanup(srv.server_close)
        self.addCleanup(srv.shutdown)

        vggt_svc._run_vggt_batch = _fake_run
        vggt_svc._reconstruct_from_depth = _fake_recon
        vggt_svc.sam31_segment = _fake_sam_segment
        vggt_svc.OT["seg_backend"] = "sam31"
        try:
            res_a: dict[str, tuple[int, dict]] = {}
            t_a = threading.Thread(
                target=lambda: res_a.__setitem__(
                    "out",
                    _http_json(
                        f"{url}/object_table",
                        {"image_b64": b64_a, "K": K.tolist(), "T_world_camera": T.tolist(), "support_z_m": support_z, "timeout_s": 5.0},
                        timeout=6.0,
                    ),
                ),
                daemon=True,
            )
            t_a.start()
            self.assertTrue(sam_a_started.wait(timeout=2.0))
            self.assertTrue(vggt_a_entered.wait(timeout=2.0))
            self.assertTrue(overlap_observed.wait(timeout=2.0))

            # 在请求 A 仍卡在慢 SAM 3.1 HTTP 时，请求 B 必须立即完成 VGGT + object_table（零队头阻塞）
            code_b, ans_b = _http_json(
                f"{url}/object_table",
                {"image_b64": b64_b, "K": K.tolist(), "T_world_camera": T.tolist(), "support_z_m": support_z, "timeout_s": 5.0},
                timeout=3.0,
            )
            self.assertEqual(code_b, 200)
            self.assertEqual(ans_b["status"], "ok")
            self.assertTrue(vggt_b_done.is_set())
            self.assertTrue(t_a.is_alive())

            # 释放请求 A 并核验完整七段计时字段
            release_sam_a.set()
            t_a.join(timeout=3.0)
            code_a, ans_a = res_a["out"]
            self.assertEqual(code_a, 200)
            for stage_k in (
                "queue_wait_s",
                "decode_preprocess_s",
                "vggt_gpu_s",
                "sam31_http_s",
                "held_s",
                "objects_cpu_s",
                "points_serialize_s",
                "total_s",
            ):
                self.assertIn(stage_k, ans_a["timing"])

            # 占住 GPU 队列 worker，验证 /points 缓存命中完全绕过阻塞队列（queue_wait_s == 0.0）
            blocker_entered = threading.Event()
            blocker_release = threading.Event()

            def _block_gpu(req):
                blocker_entered.set()
                blocker_release.wait(timeout=3.0)
                return {"status": "ok"}

            vggt_svc.handle = _block_gpu
            t_blk = threading.Thread(
                target=lambda: _http_json(f"{url}/height", {"timeout_s": 4.0}, timeout=5.0),
                daemon=True,
            )
            t_blk.start()
            self.assertTrue(blocker_entered.wait(timeout=2.0))
            try:
                code_p, ans_p = _http_json(
                    f"{url}/points",
                    {"image_sha256": sha_b, "K": K.tolist(), "T_world_camera": T.tolist(), "support_z_m": support_z, "voxel_m": 0.01, "timeout_s": 3.0},
                    timeout=3.0,
                )
                self.assertEqual(code_p, 200)
                self.assertTrue(ans_p["cache_hit"])
                self.assertEqual(ans_p["timing"]["queue_wait_s"], 0.0)
                self.assertIn("points_serialize_s", ans_p["timing"])
            finally:
                blocker_release.set()
                t_blk.join(timeout=3.0)
        finally:
            release_sam_a.set()
            vggt_svc._run_vggt_batch = orig_run
            vggt_svc._reconstruct_from_depth = orig_recon
            vggt_svc.sam31_segment = orig_seg
            vggt_svc.handle = orig_handle
            vggt_svc.OT["seg_backend"] = orig_mode
            with vggt_svc.CLOCK:
                vggt_svc.CACHE.pop(key_a, None)
                vggt_svc.CACHE.pop(key_b, None)

    def test_obs3d_stage_timing_archive_only_zero_actor_leak(self) -> None:
        """obs3d 汇总七段计时仅写入内部事件与状态归档，严禁泄露进模型可见 StructuredText。"""
        import tempfile
        from pathlib import Path
        from types import SimpleNamespace
        from unittest import mock

        from ni_rua.core.config import Config
        from ni_rua.core.storage.store import Store
        from ni_rua.perception.external import obs3d

        tmp = self.enterContext(tempfile.TemporaryDirectory())
        ident = dict(IDENTITY, episode_id="ep-timing")
        store = Store(Path(tmp), ident)
        self.addCleanup(store.close)
        cfg = Config().with_overrides({"features": {"object_table_observe": True, "scene3d_observe": True, "vggt_endpoint": "http://127.0.0.1:28331"}})
        rt = SimpleNamespace(config=cfg, store=store, identity=ident, image_settings=None, embodiment=None)
        bundle = {"observation_id": "obs-stage-1", "cameras": [{"camera_id": "cam_head"}]}

        ot_timing = {
            "queue_wait_s": 0.012,
            "decode_preprocess_s": 0.005,
            "vggt_gpu_s": 0.045,
            "sam31_http_s": 0.062,
            "held_s": 0.018,
            "objects_cpu_s": 0.031,
            "points_serialize_s": 0.0,
            "total_s": 0.173,
        }
        s3_timing = {
            "queue_wait_s": 0.001,
            "decode_preprocess_s": 0.002,
            "vggt_gpu_s": 0.0,
            "points_serialize_s": 0.014,
            "total_s": 0.017,
        }
        ot_shown = {"columns": ["id"], "rows": [["o1"]], "table_z": 0.765}
        ot_res = {"status": "conditional", "diagnostics": {"service_version": "object-table-v5", "service_timing": ot_timing, "objects": []}}
        s3_res = {"status": "conditional", "value": {"points": 120, "table_z": 0.765}, "diagnostics": {"service_timing": s3_timing, "npz_bytes": 12, "cache_hit": True}}

        with (
            mock.patch.object(obs3d, "_object_table", return_value=(ot_shown, None, ot_res)),
            mock.patch.object(obs3d, "_scene3d_fetch", return_value=(s3_res, b"NPZ_FAKE_DATA")) as m_s3,
        ):
            parts = obs3d.attachments(rt, bundle, {"tool_call_id": "c-stage-1"}, reply="action")
            self.assertEqual(m_s3.call_count, 0)

            self.assertEqual(len(parts), 1)
            shown = parts[0].value
            self.assertIsInstance(shown["object_table"], dict)
            self.assertIsInstance(shown["scene3d"], dict)
            self.assertEqual(shown["scene3d"].get("status"), "lazy")
            # 模型可见载荷零计时/诊断泄露
            for forbidden in ("stage_timing_s", "service_timing", "queue_wait_s", "vggt_gpu_s", "sam31_http_s", "endpoint"):
                self.assertNotIn(forbidden, shown)
                self.assertNotIn(forbidden, shown["object_table"])
                self.assertNotIn(forbidden, shown["scene3d"])

            # 附着期归档记录 object_table 计时且 points_serialize_s 尚未触发
            rec_lazy = store.read_state("perception", "obs-stage-1")
            self.assertIsInstance(rec_lazy, dict)
            self.assertAlmostEqual(rec_lazy["stage_timing_s"]["queue_wait_s"], 0.012, places=4)
            self.assertIsNone(rec_lazy["stage_timing_s"]["points_serialize_s"])

            # 按需水合后内部归档完整补齐七段计时（含 points_serialize_s）
            h_cloud, h_bytes, _ = obs3d.ensure_scene3d_hydrated(rt, "obs-stage-1")
            self.assertEqual(m_s3.call_count, 1)
            self.assertIsInstance(h_cloud, dict)
            self.assertEqual(h_bytes, b"NPZ_FAKE_DATA")

        rec = store.read_state("perception", "obs-stage-1")
        self.assertIsInstance(rec, dict)
        st = rec["stage_timing_s"]
        self.assertAlmostEqual(st["queue_wait_s"], 0.013, places=4)
        self.assertAlmostEqual(st["decode_preprocess_s"], 0.007, places=4)
        self.assertAlmostEqual(st["vggt_gpu_s"], 0.045, places=4)
        self.assertAlmostEqual(st["sam31_http_s"], 0.062, places=4)
        self.assertAlmostEqual(st["held_s"], 0.018, places=4)
        self.assertAlmostEqual(st["objects_cpu_s"], 0.031, places=4)
        self.assertAlmostEqual(st["points_serialize_s"], 0.014, places=4)
        self.assertGreaterEqual(st["total_s"], 0.0)

    def test_post_held_and_height_slow_sam31_never_blocks_object_table_gpu_task(self) -> None:
        """P0-1 并发回归：慢 POST /held 与 POST /height 等待远程 SAM 3.1 时，零阻塞 /object_table 与 /reconstruct 的 gpu_task。"""
        import base64
        import hashlib
        import numpy as np
        from PIL import Image

        H, W = 16, 16
        K = np.array([[50.0, 0.0, 8.0], [0.0, 50.0, 8.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        T = np.eye(4, dtype=np.float64)
        T[:3, :3] = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]])
        T[:3, 3] = np.array([0.0, 0.0, 1.4])
        support_z = 0.765

        def _make_png(val: int) -> tuple[bytes, str]:
            buf = io.BytesIO()
            Image.fromarray(np.full((H, W, 3), val, dtype=np.uint8)).save(buf, format="PNG")
            raw = buf.getvalue()
            return raw, base64.b64encode(raw).decode("ascii")

        raw_h, b64_h = _make_png(55)
        raw_ot, b64_ot = _make_png(125)
        raw_ht, b64_ht = _make_png(195)
        raw_rc, b64_rc = _make_png(235)
        keys = [vggt_svc.image_key(r, K) for r in (raw_h, raw_ot, raw_ht, raw_rc)]

        orig_run = vggt_svc._run_vggt_batch
        orig_recon = vggt_svc._reconstruct_from_depth
        orig_seg = vggt_svc.sam31_segment
        orig_pts = vggt_svc.sam31_points
        orig_mode = vggt_svc.OT.get("seg_backend")

        held_sam_entered = threading.Event()
        held_vggt_entered = threading.Event()
        held_sam_release = threading.Event()
        held_overlapped = threading.Event()
        height_pts_entered = threading.Event()
        height_pts_release = threading.Event()

        def _fake_run(images_rgb):
            val = int(images_rgb[0][0, 0, 0])
            if val == 55:
                held_vggt_entered.set()
                if held_sam_entered.wait(timeout=1.5):
                    held_overlapped.set()
            depths = [np.ones((H, W), dtype=np.float32) * 0.635 for _ in images_rgb]
            confs = [np.ones((H, W), dtype=np.float32) * 2.0 for _ in images_rgb]
            return depths, confs, "mock", 0.01

        def _fake_recon(depth, conf, K_in, T_in, sz, vggt_s=0.01, backend="mock", **kwargs):
            yy, xx = np.mgrid[0:H, 0:W]
            X = np.zeros((H, W, 3), dtype=np.float32)
            X[..., 0] = (xx - 8.0) * 0.02
            X[..., 1] = (yy - 8.0) * 0.02
            X[..., 2] = float(sz) + 0.04
            return dict(
                X=X,
                conf=conf,
                conf_p10=0.1,
                s=1.0,
                hw=(H, W),
                table={"n": 100, "z_m": float(sz), "rms_m": 0.001},
                vggt_s=float(vggt_s),
                mode=backend,
                surfaces=[],
                sigma_fit_m=0.002,
                scale_uncertainty_rel=0.0,
            )

        def _fake_sam_segment(img_b64, phrases, cfg, h_in, w_in, timeout_s=60.0, **kwargs):
            if img_b64 == b64_h:
                held_sam_entered.set()
                held_sam_release.wait(timeout=3.0)
            m = np.zeros((h_in, w_in), dtype=bool)
            m[5:11, 5:11] = True
            return [(m, 0, 0.92)], [1], {"total_s": 0.01}, 12.0, [0.92]

        def _fake_sam_points(img_b64, pts, h_in, w_in, timeout_s=60.0, **kwargs):
            if img_b64 == b64_ht:
                height_pts_entered.set()
                height_pts_release.wait(timeout=3.0)
            m = np.zeros((1, h_in, w_in), dtype=bool)
            m[0, 3:13, 3:13] = True
            return [(m, np.array([0.9], dtype=np.float32)) for _ in pts]

        srv = vggt_svc.VggtHTTPServer(("127.0.0.1", 0), vggt_svc.H)
        port = srv.server_address[1]
        url = f"http://127.0.0.1:{port}"
        threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True).start()
        self.addCleanup(srv.server_close)
        self.addCleanup(srv.shutdown)

        vggt_svc._run_vggt_batch = _fake_run
        vggt_svc._reconstruct_from_depth = _fake_recon
        vggt_svc.sam31_segment = _fake_sam_segment
        vggt_svc.sam31_points = _fake_sam_points
        vggt_svc.OT["seg_backend"] = "sam31"
        try:
            # 1) 发起慢 POST /held（远程 sam31_segment 挂起等待事件），验证其与自身 VGGT GPU 并发执行
            held_res: dict[str, tuple[int, dict]] = {}
            t_held = threading.Thread(
                target=lambda: held_res.__setitem__(
                    "out",
                    _http_json(
                        f"{url}/held",
                        {
                            "image_b64": b64_h,
                            "K": K.tolist(),
                            "T_world_camera": T.tolist(),
                            "support_z_m": support_z,
                            "held": [{"arm": "left", "grasp_centre_m": [0.0, 0.0, 0.80], "phrases": ["block"]}],
                            "timeout_s": 5.0,
                        },
                        timeout=6.0,
                    ),
                ),
                daemon=True,
            )
            t_held.start()
            self.assertTrue(held_sam_entered.wait(timeout=2.0))
            self.assertTrue(held_vggt_entered.wait(timeout=2.0))
            self.assertTrue(held_overlapped.wait(timeout=2.0))

            # 在 POST /held 仍卡在远程 SAM 3.1 时，POST /object_table 必须立即完成（零饿死 gpu_task）
            code_ot, ans_ot = _http_json(
                f"{url}/object_table",
                {
                    "image_b64": b64_ot,
                    "K": K.tolist(),
                    "T_world_camera": T.tolist(),
                    "support_z_m": support_z,
                    "timeout_s": 5.0,
                },
                timeout=3.0,
            )
            self.assertEqual(code_ot, 200)
            self.assertEqual(ans_ot["status"], "ok")
            self.assertTrue(t_held.is_alive())

            # 2) 发起慢 POST /height（远程 sam31_points 挂起），POST /reconstruct 仍立即完成零阻塞
            ht_res: dict[str, tuple[int, dict]] = {}
            t_ht = threading.Thread(
                target=lambda: ht_res.__setitem__(
                    "out",
                    _http_json(
                        f"{url}/height",
                        {
                            "image_b64": b64_ht,
                            "K": K.tolist(),
                            "T_world_camera": T.tolist(),
                            "support_z_m": support_z,
                            "pixels": [[8.0, 8.0]],
                            "method": "sam_point",
                            "timeout_s": 5.0,
                        },
                        timeout=6.0,
                    ),
                ),
                daemon=True,
            )
            t_ht.start()
            self.assertTrue(height_pts_entered.wait(timeout=2.0))
            code_rc, ans_rc = _http_json(
                f"{url}/reconstruct",
                {
                    "image_b64": b64_rc,
                    "K": K.tolist(),
                    "T_world_camera": T.tolist(),
                    "support_z_m": support_z,
                    "timeout_s": 5.0,
                },
                timeout=3.0,
            )
            self.assertEqual(code_rc, 200)
            self.assertEqual(ans_rc["status"], "ok")
            self.assertTrue(t_ht.is_alive())

            held_sam_release.set()
            height_pts_release.set()
            t_held.join(timeout=3.0)
            t_ht.join(timeout=3.0)
            self.assertEqual(held_res["out"][0], 200)
            self.assertEqual(held_res["out"][1]["held"][0]["status"], "ok")
            self.assertIn("queue_wait_s", held_res["out"][1]["timing"])
            self.assertEqual(ht_res["out"][0], 200)
        finally:
            held_sam_release.set()
            height_pts_release.set()
            vggt_svc._run_vggt_batch = orig_run
            vggt_svc._reconstruct_from_depth = orig_recon
            vggt_svc.sam31_segment = orig_seg
            vggt_svc.sam31_points = orig_pts
            vggt_svc.OT["seg_backend"] = orig_mode
            with vggt_svc.CLOCK:
                for k in keys:
                    vggt_svc.CACHE.pop(k, None)

    def test_service_thread_limits_in_start_sh_and_entrypoints(self) -> None:
        """P0-3 回归：start.sh 与两项感知服务启动入口默认注入 256 核线程限流且允许显式环境变量覆写。"""
        import subprocess
        import cv2
        from services.vggt_height.sam31 import sam31_service as sam31_svc

        start_sh = Path(__file__).resolve().parents[1] / "services" / "vggt_height" / "start.sh"
        script_text = start_sh.read_text(encoding="utf-8")
        for var in (
            "OMP_NUM_THREADS",
            "OPENBLAS_NUM_THREADS",
            "MKL_NUM_THREADS",
            "NUMEXPR_NUM_THREADS",
            "TORCH_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS",
            "RAYON_NUM_THREADS",
        ):
            self.assertIn(f"{var}=${{{var}:-", script_text)
            self.assertIn(f'{var}="${var}"', script_text)
        proc = subprocess.run(["bash", "-n", str(start_sh)], check=False, capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, proc.stderr)

        orig_cv2_n = cv2.getNumThreads()
        orig_torch_n = vggt_svc.torch.get_num_threads() if vggt_svc.torch is not None else None
        try:
            with mock.patch.dict(os.environ, {}, clear=False):
                for k in ("TORCH_NUM_THREADS", "OPENCV_FOR_THREADS_NUM", "OMP_NUM_THREADS"):
                    os.environ.pop(k, None)
                lim_vggt = vggt_svc._configure_cpu_thread_limits()
                self.assertEqual(lim_vggt, {"torch_num_threads": 1, "cv2_num_threads": 1})
                self.assertEqual(os.environ.get("OMP_NUM_THREADS"), "1")
                self.assertEqual(cv2.getNumThreads(), 1)
                if vggt_svc.torch is not None:
                    self.assertEqual(vggt_svc.torch.get_num_threads(), 1)

            with mock.patch.dict(os.environ, {"TORCH_NUM_THREADS": "2", "OPENCV_FOR_THREADS_NUM": "2"}, clear=False):
                lim_sam = sam31_svc._configure_cpu_thread_limits()
                self.assertEqual(lim_sam, {"torch_num_threads": 2, "cv2_num_threads": 2})
                self.assertEqual(cv2.getNumThreads(), 2)
                if sam31_svc.torch is not None:
                    self.assertEqual(sam31_svc.torch.get_num_threads(), 2)
        finally:
            cv2.setNumThreads(orig_cv2_n)
            if orig_torch_n is not None and vggt_svc.torch is not None:
                vggt_svc.torch.set_num_threads(orig_torch_n)


if __name__ == "__main__":
    unittest.main()
