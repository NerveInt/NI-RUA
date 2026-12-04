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


if __name__ == "__main__":
    unittest.main()
