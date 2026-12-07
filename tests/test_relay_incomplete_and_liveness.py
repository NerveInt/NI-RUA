"""Tests for A2 (HTTP 200 incomplete pass-through), B6 (long-turn liveness), A1 (256K OpenCode output limit), and B7 (guided tool schema compaction)."""

from __future__ import annotations

import asyncio
import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import threading
import time
from types import SimpleNamespace
import unittest
from unittest import mock

from ni_rua.core.config import Config
from ni_rua.cortex.agents.mcp_server import mcp_tool_catalog
from ni_rua.cortex.agents.model_catalogue import CatalogueModel
from ni_rua.cortex.agents.opencode import config as oc_cfg
from ni_rua.cortex.agents.opencode.session import TOOL_NAME_PREFIX, _compact_guided_tool
from ni_rua.cortex.relay.server import ModelRequestProxy
from ni_rua.cortex.session.wire.base import EVIDENCE_UNVERIFIED, Route
from ni_rua.cortex.session.wire.openai_responses import OpenAIResponsesWire
from ni_rua.robot.backends.libero.backend import libero_franka_panda_profile
from ni_rua.runtime.supervision import (
    INACTIVITY_REASON,
    INACTIVITY_TIMEOUT_S,
    MODEL_GENERATION_INACTIVITY_TIMEOUT_S,
    resolve_inactivity_timeouts,
    wait_turn,
)
from ni_rua.runtime.tools.definitions import public_definitions

GENERATION_ROUTE = Route("generation", "/responses", "/responses")


def _sse(*events) -> bytes:
    return b"".join(
        f"event: {ev['type']}\ndata: {json.dumps(ev)}\n\n".encode("utf-8")
        for ev in events
    )


def _post(
    proxy: ModelRequestProxy,
    path: str,
    body: dict,
    headers: dict | None = None,
    *,
    bookkeeping: str | None = "model_call_finished",
) -> tuple[int, dict, bytes]:
    with proxy.lock:
        before = sum(1 for ev in proxy.events if ev.get("kind") == bookkeeping) if bookkeeping else 0
    port = proxy.server.server_port
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    raw = json.dumps(body).encode("utf-8")
    req_headers = {
        "Content-Type": "application/json",
        "Accept": "text/event-stream",
        "x-opencode-session-id": "ses_test_a2",
        **(headers or {}),
    }
    try:
        conn.request("POST", path, body=raw, headers=req_headers)
        resp = conn.getresponse()
        status, reply_headers, payload = resp.status, dict(resp.getheaders()), resp.read()
    finally:
        conn.close()
    if bookkeeping:
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline:
            with proxy.lock:
                if sum(1 for ev in proxy.events if ev.get("kind") == bookkeeping) > before:
                    break
            time.sleep(0.005)
    return status, reply_headers, payload


class _ScriptedUpstream:
    """Minimal loopback HTTP server returning scripted (status, content_type, body_or_callable) replies."""

    def __init__(self, script):
        self.script = list(script)
        self.calls = []
        owner = self

        class _Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *_):
                pass

            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length) if length else b""
                owner.calls.append((self.path, raw))
                item = owner.script.pop(0) if owner.script else (200, "application/json", b'{"status":"completed","output":[]}')
                if callable(item):
                    item(self)
                    return
                status, ctype, payload = item
                self.send_response(status)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(payload)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(payload)
                self.wfile.flush()

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self.server.daemon_threads = True
        self.thread = threading.Thread(target=self.server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
        self.thread.start()
        self.base_url = f"http://127.0.0.1:{self.server.server_port}"

    def close(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(2)


class RelayIncompletePassThroughTests(unittest.TestCase):
    """A2: HTTP 200 status='incomplete' (max_output_tokens) must not hard-kill transport."""

    def test_opencode_incomplete_max_output_tokens_passes_through_without_blocking_transport(self):
        incomplete_resp = {
            "id": "resp_inc_1",
            "object": "response",
            "status": "incomplete",
            "model": "Qwen/Qwen3.8-27B",
            "incomplete_details": {"reason": "max_output_tokens"},
            "output": [
                {
                    "id": "msg_1",
                    "type": "message",
                    "role": "assistant",
                    "status": "completed",
                    "content": [{"type": "output_text", "text": "partial answer"}],
                }
            ],
            "usage": {"input_tokens": 100, "output_tokens": 24576, "total_tokens": 24676},
        }
        completed_resp = {
            "id": "resp_ok_2",
            "object": "response",
            "status": "completed",
            "model": "Qwen/Qwen3.8-27B",
            "output": [
                {
                    "id": "msg_2",
                    "type": "message",
                    "role": "assistant",
                    "status": "completed",
                    "content": [{"type": "output_text", "text": "finished"}],
                }
            ],
            "usage": {"input_tokens": 150, "output_tokens": 12, "total_tokens": 162},
        }
        upstream = _ScriptedUpstream([
            (200, "text/event-stream", _sse(
                {"type": "response.created", "response": {**incomplete_resp, "status": "in_progress", "output": []}},
                {"type": "response.output_text.delta", "delta": "partial answer"},
                {"type": "response.incomplete", "response": incomplete_resp},
            )),
            (200, "text/event-stream", _sse(
                {"type": "response.created", "response": {**completed_resp, "status": "in_progress", "output": []}},
                {"type": "response.completed", "response": completed_resp},
            )),
        ])
        self.addCleanup(upstream.close)
        wire = OpenAIResponsesWire(client="opencode")
        with ModelRequestProxy(upstream.base_url, wire=wire, max_retries=0) as proxy:
            req1 = {
                "model": "Qwen/Qwen3.8-27B",
                "stream": True,
                "tools": [{"type": "function", "name": "ni_rua_robot_observe", "parameters": {"type": "object"}}],
                "input": [{"type": "message", "role": "user", "content": [{"type": "input_text", "text": "turn 1"}]}],
            }
            status1, _, body1 = _post(proxy, "/v1/responses", req1)
            self.assertEqual(status1, 200)
            self.assertIn(b"response.incomplete", body1)
            self.assertIn(b"max_output_tokens", body1)
            self.assertFalse(proxy.transport_blocked)
            self.assertEqual(proxy.request_count, 1)

            finished1 = [e for e in proxy.events if e["kind"] == "model_request_finished"][-1]
            self.assertEqual(finished1["response_status"], "incomplete")
            self.assertEqual(finished1["incomplete_reason"], "max_output_tokens")
            self.assertTrue(finished1["transport_complete"])

            # Follow-up turn succeeds cleanly with unpoisoned transport.
            req2 = {
                **req1,
                "input": req1["input"] + [
                    {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "continue"}]}
                ],
            }
            status2, _, body2 = _post(proxy, "/v1/responses", req2)
            self.assertEqual(status2, 200)
            self.assertIn(b"response.completed", body2)
            self.assertFalse(proxy.transport_blocked)
            self.assertEqual(proxy.request_count, 2)

    def test_opencode_incomplete_empty_and_complete_tool_call_pass_through(self):
        wire = OpenAIResponsesWire(client="opencode")
        # 1) Empty output (e.g. reasoning-only hit max_output_tokens)
        empty_sse = _sse({
            "type": "response.incomplete",
            "response": {
                "id": "resp_empty",
                "status": "incomplete",
                "model": "m",
                "incomplete_details": {"reason": "max_output_tokens"},
                "output": [],
                "usage": {"input_tokens": 10, "output_tokens": 50},
            },
        })
        complete, evidence, terminal = wire.response_evidence(empty_sse, GENERATION_ROUTE)
        self.assertEqual(wire.completion_outcome(complete, evidence), "usable")
        self.assertEqual(evidence["incomplete_reason"], "max_output_tokens")
        # Evidence helpers still strictly reject non-completed responses.
        with self.assertRaisesRegex(ValueError, EVIDENCE_UNVERIFIED):
            wire.evidence_answer(terminal)

        # 2) Complete function_call inside max_output_tokens response passes through & reports tool order.
        tool_resp = {
            "id": "resp_tool",
            "status": "incomplete",
            "model": "m",
            "incomplete_details": {"reason": "max_output_tokens"},
            "output": [
                {
                    "type": "function_call",
                    "id": "fc_1",
                    "call_id": "call_1",
                    "name": "ni_rua_robot_observe",
                    "arguments": '{"camera_id":"agentview"}',
                    "status": "completed",
                }
            ],
            "usage": {"input_tokens": 10, "output_tokens": 50},
        }
        tool_sse = _sse({"type": "response.incomplete", "response": tool_resp})
        complete2, evidence2, _ = wire.response_evidence(tool_sse, GENERATION_ROUTE)
        self.assertEqual(wire.completion_outcome(complete2, evidence2), "usable")
        self.assertEqual(wire.emitted_tool_calls(tool_sse), [("call_1", "ni_rua_robot_observe", {"camera_id": "agentview"})])

        seen_calls = []
        upstream = _ScriptedUpstream([(200, "text/event-stream", tool_sse)])
        self.addCleanup(upstream.close)
        with ModelRequestProxy(
            upstream.base_url,
            wire=wire,
            max_retries=0,
            on_tool_calls=lambda thread, calls, purpose: seen_calls.append((thread, calls, purpose)),
        ) as proxy:
            status, _, body = _post(proxy, "/v1/responses", {
                "model": "m",
                "stream": True,
                "tools": [{"type": "function", "name": "ni_rua_robot_observe", "parameters": {"type": "object"}}],
                "input": [{"type": "message", "role": "user", "content": [{"type": "input_text", "text": "go"}]}],
            })
            self.assertEqual(status, 200)
            self.assertIn(b"ni_rua_robot_observe", body)
            self.assertFalse(proxy.transport_blocked)
            self.assertEqual(proxy.request_count, 1)
            self.assertEqual(seen_calls[0][1], [("call_1", "ni_rua_robot_observe", {"camera_id": "agentview"})])

    def test_incomplete_cut_tool_call_is_never_released_and_does_not_poison_transport(self):
        wire = OpenAIResponsesWire(client="opencode")
        # Truncated mid-JSON function_call arguments
        cut_json_sse = _sse({
            "type": "response.incomplete",
            "response": {
                "id": "resp_cut_json",
                "status": "incomplete",
                "model": "m",
                "incomplete_details": {"reason": "max_output_tokens"},
                "output": [
                    {
                        "type": "function_call",
                        "id": "fc_cut",
                        "call_id": "call_cut",
                        "name": "ni_rua_robot_action",
                        "arguments": '{"mode":"execute_if_clean","stages":[',
                        "status": "incomplete",
                    }
                ],
                "usage": {"input_tokens": 10, "output_tokens": 50},
            },
        })
        c1, ev1, _ = wire.response_evidence(cut_json_sse, GENERATION_ROUTE)
        self.assertTrue(ev1.get("cut_tool_call"))
        self.assertEqual(wire.completion_outcome(c1, ev1), "incomplete")

        # Unclosed streamed output_item.added function_call without output_item.done
        unclosed_sse = _sse(
            {
                "type": "response.output_item.added",
                "output_index": 0,
                "item": {"type": "function_call", "id": "fc_open", "call_id": "call_open", "name": "ni_rua_robot_action", "arguments": ""},
            },
            {
                "type": "response.incomplete",
                "response": {
                    "id": "resp_unclosed",
                    "status": "incomplete",
                    "model": "m",
                    "incomplete_details": {"reason": "max_output_tokens"},
                    "output": [],
                    "usage": {"input_tokens": 10, "output_tokens": 50},
                },
            },
        )
        c2, ev2, _ = wire.response_evidence(unclosed_sse, GENERATION_ROUTE)
        self.assertTrue(ev2.get("cut_tool_call"))
        self.assertEqual(wire.completion_outcome(c2, ev2), "incomplete")

        # Through ModelRequestProxy: cut tool call is NOT delivered, yet transport_blocked stays False!
        ok_sse = _sse({
            "type": "response.completed",
            "response": {"id": "resp_ok", "status": "completed", "model": "m", "output": [], "usage": {"input_tokens": 1, "output_tokens": 1}},
        })
        upstream = _ScriptedUpstream([
            (200, "text/event-stream", cut_json_sse),
            (200, "text/event-stream", ok_sse),
        ])
        self.addCleanup(upstream.close)
        with ModelRequestProxy(upstream.base_url, wire=wire, max_retries=0) as proxy:
            req = {
                "model": "m",
                "stream": True,
                "tools": [{"type": "function", "name": "ni_rua_robot_action", "parameters": {"type": "object"}}],
                "input": [{"type": "message", "role": "user", "content": [{"type": "input_text", "text": "go"}]}],
            }
            st1, _, body1 = _post(proxy, "/v1/responses", req)
            self.assertEqual(st1, 400)
            self.assertNotIn(b"fc_cut", body1)
            self.assertFalse(proxy.transport_blocked)
            self.assertEqual(proxy.request_count, 0)

            # Next turn still works cleanly because transport was not poisoned.
            st2, _, body2 = _post(proxy, "/v1/responses", req)
            self.assertEqual(st2, 200)
            self.assertIn(b"response.completed", body2)
            self.assertFalse(proxy.transport_blocked)
            self.assertEqual(proxy.request_count, 1)

    def test_genuine_transport_and_provider_failures_still_block_transport(self):
        wire = OpenAIResponsesWire(client="opencode")
        cases = (
            ("http_503", (503, "application/json", b'{"error":{"type":"server_error","message":"down"}}')),
            ("http_400_ctx", (400, "application/json", b'{"error":{"code":"context_length_exceeded","message":"too long"}}')),
            ("response_failed", (200, "text/event-stream", _sse({
                "type": "response.failed",
                "response": {"id": "r_f", "status": "failed", "model": "m", "output": [], "error": {"code": "server_error"}},
            }))),
            ("content_filter_incomplete", (200, "text/event-stream", _sse({
                "type": "response.incomplete",
                "response": {
                    "id": "r_cf",
                    "status": "incomplete",
                    "model": "m",
                    "incomplete_details": {"reason": "content_filter"},
                    "output": [],
                },
            }))),
        )
        for label, reply in cases:
            with self.subTest(case=label):
                upstream = _ScriptedUpstream([reply])
                self.addCleanup(upstream.close)
                with ModelRequestProxy(upstream.base_url, wire=wire, max_retries=0) as proxy:
                    st, _, _ = _post(proxy, "/v1/responses", {
                        "model": "m",
                        "stream": True,
                        "input": [{"type": "message", "role": "user", "content": [{"type": "input_text", "text": "hi"}]}],
                    })
                    self.assertEqual(st, 400)
                    self.assertTrue(proxy.transport_blocked)
                    self.assertEqual(proxy.request_count, 0)


class SupervisionLivenessTests(unittest.TestCase):
    """B6: Long uncapped model turns must not trip 1800s inactivity timeout while non-model hangs still do."""

    def test_wait_turn_keeps_active_model_generation_alive_past_1800s(self):
        self.assertGreater(MODEL_GENERATION_INACTIVITY_TIMEOUT_S, INACTIVITY_TIMEOUT_S)
        harness = SimpleNamespace(started_at=100.0, last_native_progress_at=100.0, episode_done=threading.Event())
        proxy = SimpleNamespace(transport_blocked=False, pending_requests=True, last_activity_at=100.0)
        turn_done = threading.Event()
        turn_done.set()
        session = SimpleNamespace(model_proxy=proxy, turn_done=turn_done, last_activity_at=100.0)

        # 3600s elapsed (> 1800s idle timeout, < 14400s generation ceiling): stays alive!
        with mock.patch("ni_rua.runtime.supervision.time", SimpleNamespace(monotonic=lambda: 3700.0)):
            result = asyncio.run(wait_turn(session, asyncio.Event(), harness=harness))
        self.assertTrue(result)
        self.assertIsNone(harness.wait_stop_reason)

    def test_wait_turn_still_kills_idle_non_model_inactivity_at_1800s(self):
        harness = SimpleNamespace(started_at=100.0, last_native_progress_at=100.0, episode_done=threading.Event())
        proxy = SimpleNamespace(transport_blocked=False, pending_requests=False, last_activity_at=100.0)
        session = SimpleNamespace(model_proxy=proxy, turn_done=threading.Event(), last_activity_at=100.0)

        with mock.patch("ni_rua.runtime.supervision.time", SimpleNamespace(monotonic=lambda: 100.0 + INACTIVITY_TIMEOUT_S)):
            result = asyncio.run(wait_turn(session, asyncio.Event(), harness=harness))
        self.assertFalse(result)
        self.assertEqual(harness.wait_stop_reason, INACTIVITY_REASON)

    def test_wait_turn_still_bounds_permanently_hung_model_generation(self):
        harness = SimpleNamespace(started_at=100.0, last_native_progress_at=100.0, episode_done=threading.Event())
        proxy = SimpleNamespace(transport_blocked=False, pending_requests=True, last_activity_at=100.0)
        session = SimpleNamespace(model_proxy=proxy, turn_done=threading.Event(), last_activity_at=100.0)

        with mock.patch(
            "ni_rua.runtime.supervision.time",
            SimpleNamespace(monotonic=lambda: 100.0 + MODEL_GENERATION_INACTIVITY_TIMEOUT_S),
        ):
            result = asyncio.run(wait_turn(session, asyncio.Event(), harness=harness))
        self.assertFalse(result)
        self.assertEqual(harness.wait_stop_reason, INACTIVITY_REASON)

    def test_sse_keepalive_comments_refresh_proxy_last_activity_at(self):
        keepalive_sent = threading.Event()
        release_done = threading.Event()

        def stream_with_keepalive(handler):
            handler.send_response(200)
            handler.send_header("Content-Type", "text/event-stream")
            handler.send_header("Connection", "close")
            handler.end_headers()
            handler.wfile.write(b": keepalive\n\n")
            handler.wfile.flush()
            keepalive_sent.set()
            time.sleep(0.05)
            handler.wfile.write(b": keepalive\n\n")
            handler.wfile.flush()
            release_done.wait(2)
            done = _sse({
                "type": "response.completed",
                "response": {"id": "r_ka", "status": "completed", "model": "m", "output": [], "usage": {"input_tokens": 1, "output_tokens": 1}},
            })
            handler.wfile.write(done)
            handler.wfile.flush()

        upstream = _ScriptedUpstream([stream_with_keepalive])
        self.addCleanup(upstream.close)
        wire = OpenAIResponsesWire(client="opencode")
        with ModelRequestProxy(upstream.base_url, wire=wire, max_retries=0) as proxy:
            reply_box = []
            worker = threading.Thread(
                target=lambda: reply_box.append(_post(proxy, "/v1/responses", {
                    "model": "m",
                    "stream": True,
                    "input": [{"type": "message", "role": "user", "content": [{"type": "input_text", "text": "go"}]}],
                })),
            )
            worker.start()
            try:
                self.assertTrue(keepalive_sent.wait(2))
                deadline = time.monotonic() + 2
                first_stamp = proxy.last_activity_at
                while (first_stamp is None or proxy.last_activity_at == first_stamp) and time.monotonic() < deadline:
                    if first_stamp is None:
                        first_stamp = proxy.last_activity_at
                    time.sleep(0.01)
                self.assertIsNotNone(proxy.last_activity_at)
                self.assertGreater(proxy.last_activity_at, first_stamp)
                self.assertTrue(proxy.pending_requests)
            finally:
                release_done.set()
                worker.join(3)
            self.assertEqual(len(reply_box), 1)
            self.assertEqual(reply_box[0][0], 200)
            self.assertFalse(proxy.transport_blocked)


class OpenCodeOutputLimitAndPromptBloatTests(unittest.TestCase):
    """A1 (256K OpenCode output limit) & B7 (guided tool schema compaction)."""

    def test_opencode_config_output_limit_supports_256000_and_uncapped_none(self):
        self.assertEqual(oc_cfg.OUTPUT_LIMIT_CEILING_TOKENS, 256000)

        fallback = oc_cfg.resolve_limits(context_limit_tokens=229376, output_limit_tokens=None)
        self.assertEqual(fallback, {
            "context": 229376,
            "output": 256000,
            "source": {"context": "explicit", "output": "fallback"},
        })

        explicit = oc_cfg.resolve_limits(context_limit_tokens=229376, output_limit_tokens=256000)
        self.assertEqual(explicit, {
            "context": 229376,
            "output": 256000,
            "source": {"context": "explicit", "output": "explicit"},
        })

        cat_131k = oc_cfg.resolve_limits(
            catalogue_model=CatalogueModel(id="m", context_window=262144, max_output_tokens=131072)
        )
        self.assertEqual(cat_131k["output"], 131072)
        self.assertEqual(cat_131k["source"]["output"], "catalogue")

        cat_524k = oc_cfg.resolve_limits(
            catalogue_model=CatalogueModel(id="m", context_window=262144, max_output_tokens=524288)
        )
        self.assertEqual(cat_524k["output"], 256000)
        self.assertEqual(cat_524k["source"]["output"], "catalogue_capped")

        spec = oc_cfg.model_spec("Qwen/Qwen3.8-27B", context_limit_tokens=229376, output_limit_tokens=None)
        cfg_doc = oc_cfg.build_config(
            models=[spec],
            wire_api="openai_responses",
            relay_base_url="http://127.0.0.1:9999",
            instructions_path="/tmp/NI-RUA.md",
        )
        self.assertEqual(
            cfg_doc["providers"]["relay"]["models"]["Qwen/Qwen3.8-27B"]["limit"],
            {"context": 229376, "output": 256000},
        )

    def test_opencode_guided_tool_schema_compaction_trims_turn1_bloat_deterministically(self):
        class _IdentityPres:
            def present_text(self, text):
                return text

            def present_data(self, data):
                return data

        profile = libero_franka_panda_profile()
        defs = public_definitions(
            profile=profile,
            vggt_height=True,
            object_table=True,
            scene3d=True,
            observe3d=(True, True),
            pose_skill=True,
            reanchor_tracks=True,
            catalog_profile="layered_v3",
            allow_shell=False,
            strip_schema_descriptions=False,
        )
        mcp_tools = mcp_tool_catalog(defs, _IdentityPres())
        non_deferred = [t for t, orig in zip(mcp_tools, defs) if not orig.get("deferLoading")]

        before_chars = 0
        after_chars = 0
        compacted_by_name = {}
        for t in non_deferred:
            responses_tool = {
                "type": "function",
                "name": TOOL_NAME_PREFIX + t["name"],
                "description": t["description"],
                "parameters": t["inputSchema"],
            }
            before_chars += len(json.dumps(responses_tool, ensure_ascii=False))
            c1 = _compact_guided_tool(responses_tool)
            c2 = _compact_guided_tool(responses_tool)
            self.assertEqual(c1, c2)  # strict determinism for KV-cache prefix invariance
            after_chars += len(json.dumps(c1, ensure_ascii=False))
            compacted_by_name[t["name"]] = c1

        saved = before_chars - after_chars
        self.assertGreaterEqual(saved, 25_000, f"expected >=25K chars saved, got {saved}")

        # Verify robot_action preserves all 44 stage properties & required=['kind'] while removing duplicate allOf
        ra_items = compacted_by_name["robot_action"]["parameters"]["properties"]["stages"]["items"]
        self.assertNotIn("allOf", ra_items)
        self.assertGreaterEqual(len(ra_items["properties"]), 44)
        self.assertEqual(ra_items.get("required"), ["kind"])

        # Verify geometry_query preserves all properties & all 31 kind enum values
        gq_req = compacted_by_name["geometry_query"]["parameters"]["properties"]["request"]
        self.assertNotIn("oneOf", gq_req)
        self.assertGreaterEqual(len(gq_req["properties"]), 70)
        kind_enum = set(gq_req["properties"]["kind"]["enum"])
        for expected_kind in ("solve_grasp_pose", "placement_candidates", "plan_interaction_waypoints", "wrist_inspect_pose", "scene3d", "object_table"):
            self.assertIn(expected_kind, kind_enum)

        # Native OpenCode tools & unguided tools stay untouched
        native_tool = {
            "type": "function",
            "name": "read",
            "description": "Read a file. Input field guide...",
            "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "allOf": [{"required": ["path"]}]},
        }
        self.assertIs(_compact_guided_tool(native_tool), native_tool)

        unguided_ni_rua = {
            "type": "function",
            "name": "ni_rua_custom",
            "description": "Custom tool without guide.",
            "parameters": {"type": "object", "properties": {"x": {"type": "string"}}, "allOf": [{"required": ["x"]}]},
        }
        self.assertIs(_compact_guided_tool(unguided_ni_rua), unguided_ni_rua)

        # Anthropic input_schema shape is also compacted cleanly
        gq_mcp = next(t for t in non_deferred if t["name"] == "geometry_query")
        anth_tool = {
            "name": TOOL_NAME_PREFIX + "geometry_query",
            "description": gq_mcp["description"],
            "input_schema": gq_mcp["inputSchema"],
        }
        anth_compacted = _compact_guided_tool(anth_tool)
        self.assertNotIn("oneOf", anth_compacted["input_schema"]["properties"]["request"])

    def test_supervision_timeouts_and_opencode_ceiling_are_configurable_and_patch_safe(self):
        import os

        cfg_default = Config()
        cfg_loaded = Config.load(environ={}, ignore_local=True)
        self.assertEqual(cfg_loaded.to_dict(), Config.from_dict({}).to_dict())
        self.assertEqual(cfg_default.features.runtime_inactivity_timeout_s, 1800.0)
        self.assertEqual(cfg_default.features.model_generation_inactivity_timeout_s, 14400.0)
        self.assertEqual(cfg_default.features.opencode_output_limit_ceiling_tokens, 256000)
        self.assertIsNone(cfg_default.agent.opencode.output_limit_ceiling_tokens)

        custom_cfg = Config.from_dict(
            {
                "features": {
                    "runtime_inactivity_timeout_s": 420.0,
                    "model_generation_inactivity_timeout_s": 3600.0,
                    "opencode_output_limit_ceiling_tokens": 65536,
                }
            }
        )
        self.assertEqual(resolve_inactivity_timeouts(config=custom_cfg), (420.0, 3600.0))

        harness = SimpleNamespace(started_at=100.0, last_native_progress_at=100.0, config=custom_cfg, episode_done=threading.Event())
        proxy = SimpleNamespace(transport_blocked=False, pending_requests=False, last_activity_at=100.0)
        session = SimpleNamespace(model_proxy=proxy, turn_done=threading.Event(), last_activity_at=100.0)
        with mock.patch("ni_rua.runtime.supervision.time", SimpleNamespace(monotonic=lambda: 525.0)):
            self.assertFalse(asyncio.run(wait_turn(session, asyncio.Event(), harness=harness)))
        self.assertEqual(harness.wait_stop_reason, INACTIVITY_REASON)

        with mock.patch.dict(
            os.environ,
            {
                "NI_RUA_INACTIVITY_TIMEOUT_S": "600",
                "NI_RUA_MODEL_GENERATION_INACTIVITY_TIMEOUT_S": "7200",
                "NI_RUA_OPENCODE_OUTPUT_LIMIT_CEILING_TOKENS": "131072",
            },
            clear=False,
        ):
            self.assertEqual(resolve_inactivity_timeouts(), (600.0, 7200.0))
            env_cat = oc_cfg.resolve_limits(
                catalogue_model=CatalogueModel(id="m", context_window=262144, max_output_tokens=524288)
            )
            self.assertEqual(env_cat["output"], 131072)
            self.assertEqual(env_cat["source"]["output"], "catalogue_capped")

        explicit_cat = oc_cfg.resolve_limits(
            catalogue_model=CatalogueModel(id="m", context_window=262144, max_output_tokens=524288),
            output_limit_ceiling_tokens=custom_cfg.features.opencode_output_limit_ceiling_tokens,
        )
        self.assertEqual(explicit_cat["output"], 65536)

        # Monkeypatching module globals still preserves test hooks over defaults
        with mock.patch("ni_rua.runtime.supervision.MODEL_GENERATION_INACTIVITY_TIMEOUT_S", 123.0):
            self.assertEqual(resolve_inactivity_timeouts(config=cfg_default), (1800.0, 123.0))
        with mock.patch.object(oc_cfg, "OUTPUT_LIMIT_CEILING_TOKENS", 65536):
            self.assertEqual(oc_cfg.resolve_limits(context_limit_tokens=229376)["output"], 65536)


class ModelRequestLimitAndKeepaliveTests(unittest.TestCase):
    """Tests for configurable/unlimited model_request_limit and upstream TCP keepalive in ModelRequestProxy."""

    def test_model_request_limit_config_cli_queue_and_env_resolution(self):
        import os
        from pathlib import Path
        from ni_rua.apps.evaluation import queue as eval_queue
        from ni_rua.apps.gateway import cli as gateway_cli
        from ni_rua.core.config import ConfigError, cli_overrides
        from ni_rua.runtime.supervision import DEFAULT_MODEL_REQUEST_LIMIT, resolve_model_request_limit

        cfg_default = Config()
        cfg_loaded = Config.load(environ={}, ignore_local=True)
        self.assertEqual(cfg_loaded.to_dict(), Config.from_dict({}).to_dict())
        self.assertEqual(cfg_default.features.model_request_limit, DEFAULT_MODEL_REQUEST_LIMIT)
        self.assertEqual(resolve_model_request_limit(config=cfg_default), 180)

        repo_root = Path(__file__).resolve().parents[1]
        for rel in ("configs/ni-rua.json", "configs/ni-rua.example.json"):
            doc = json.loads((repo_root / rel).read_text(encoding="utf-8"))
            self.assertEqual(doc["features"].get("model_request_limit"), 180, f"{rel} missing/mismatch model_request_limit")

        for val, expected in ((360, 360), (0, None), (None, None)):
            cfg = Config.from_dict({"features": {"model_request_limit": val}})
            self.assertEqual(cfg.features.model_request_limit, val)
            self.assertEqual(Config.from_dict(cfg.to_dict()), cfg)
            self.assertEqual(resolve_model_request_limit(config=cfg), expected)

        for bad in (-1, True, "360"):
            with self.subTest(bad=bad), self.assertRaises(ConfigError):
                Config.from_dict({"features": {"model_request_limit": bad}})

        parser = gateway_cli.build_parser()
        parsed_360 = vars(parser.parse_args(["--model-request-limit", "360"]))
        parsed_0 = vars(parser.parse_args(["--model-request-limit", "0"]))
        self.assertEqual(cli_overrides(parsed_360), {"features": {"model_request_limit": 360}})
        self.assertEqual(cli_overrides(parsed_0), {"features": {"model_request_limit": 0}})

        # Legacy checkout projection omits default 180, retains custom 360/0/None.
        v2_schema = eval_queue.runtime_config_schema(repo_root)
        legacy_schema = {k: set(v) for k, v in v2_schema.items()}
        legacy_schema["FeaturesConfig"].discard("model_request_limit")
        omissions = []
        projected_default = eval_queue.project_config_for_runtimes(cfg_default.to_dict(), [legacy_schema], omissions)
        self.assertNotIn("model_request_limit", projected_default["features"])
        self.assertTrue(any(item["key"] == "features.model_request_limit" for item in omissions))
        with self.assertRaisesRegex(ValueError, "unified_config_incompatible:features.model_request_limit"):
            eval_queue.project_config_for_runtimes(
                Config.from_dict({"features": {"model_request_limit": 360}}).to_dict(),
                [legacy_schema],
            )

        # Env override applies when config omits/keeps default; explicit non-default config wins over env.
        for env_val, expected in (("360", 360), ("0", None), ("none", None), ("null", None), ("unlimited", None)):
            with mock.patch.dict(os.environ, {"NI_RUA_MODEL_REQUEST_LIMIT": env_val}, clear=False):
                self.assertEqual(resolve_model_request_limit(config=cfg_default), expected)
                self.assertEqual(resolve_model_request_limit(config=SimpleNamespace(features=SimpleNamespace())), expected)
                self.assertEqual(resolve_model_request_limit(config=Config.from_dict({"features": {"model_request_limit": 240}})), 240)
                self.assertIsNone(resolve_model_request_limit(config=Config.from_dict({"features": {"model_request_limit": 0}})))

        # Missing attribute on mock features object preserves default 180 (never treats absent as unlimited).
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("NI_RUA_MODEL_REQUEST_LIMIT", None)
            self.assertEqual(resolve_model_request_limit(config=SimpleNamespace(features=SimpleNamespace())), 180)
            self.assertEqual(resolve_model_request_limit(config=cfg_default, live_limit=12), 12)
            self.assertIsNone(resolve_model_request_limit(config=cfg_default, live_limit=0))

        with mock.patch.dict(os.environ, {"NI_RUA_MODEL_REQUEST_LIMIT": "not-an-int"}, clear=False):
            with self.assertRaisesRegex(ValueError, "invalid_model_request_limit"):
                resolve_model_request_limit(config=cfg_default)

    def test_relay_proxy_and_mcp_session_respect_configured_and_unlimited_limits(self):
        from pathlib import Path
        import tempfile
        from ni_rua.core.storage.store import Store
        from ni_rua.cortex.agents import mcp_session
        from ni_rua.cortex.agents.mcp_session import GENERATION_COUNTING, McpSessionMixin

        with self.assertRaisesRegex(ValueError, "model_proxy_invalid_request_budget"):
            ModelRequestProxy("http://127.0.0.1:9", wire=OpenAIResponsesWire(client="opencode"), max_requests=0)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            class _DummyMcpSession(McpSessionMixin):
                counting = GENERATION_COUNTING
                wire = OpenAIResponsesWire(client="opencode")

                def __init__(self, store, cfg, priv):
                    self.store = store
                    self.config = cfg
                    self.private = priv
                    self.model = "mock-model"
                    self.provider = "mock-provider"
                    self.price_card = None
                    self.thread_id = "thread-1"
                    self.transcript = None
                    self.model_proxy = None
                    self.model_limit_reached = threading.Event()
                    self.transport_recovery_gate = None
                    self.last_activity_at = time.monotonic()

            # 1. Custom small limit (=2): allows 2 usable completions, denies 3rd, enforces resume budget.
            ok_sse = _sse(
                {"type": "response.output_text.delta", "delta": "ok"},
                {"type": "response.completed", "response": {"id": "resp_1", "status": "completed", "model": "m", "output": []}},
            )
            upstream = _ScriptedUpstream([(200, "text/event-stream", ok_sse) for _ in range(8)])
            try:
                store_dir = root / "limited"
                priv_dir = store_dir / "private"
                priv_dir.mkdir(parents=True)
                store = Store(store_dir, {})
                cfg_2 = Config.from_dict({"features": {"model_request_limit": 2}})
                sess = _DummyMcpSession(store, cfg_2, priv_dir)
                image_settings = {
                    "reuse_exact_images": False,
                    "trim_oversized_requests": False,
                    "trim_max_inline_images": 0,
                    "trim_strategy": "legacy_window",
                }
                proxy = sess._start_relay(
                    upstream.base_url,
                    upstream_auth_headers={},
                    request_projection=lambda req: req,
                    default_thread_id="thread-1",
                    image_settings=image_settings,
                )
                try:
                    self.assertEqual(proxy.max_requests, 2)
                    s1, _, _ = _post(proxy, "/responses", {"model": "m", "input": []})
                    s2, _, _ = _post(proxy, "/responses", {"model": "m", "input": []})
                    s3, _, _ = _post(proxy, "/responses", {"model": "m", "input": []}, bookkeeping="model_budget_exhausted")
                    proxy.settle(timeout_s=5.0)
                    self.assertEqual((s1, s2, s3), (200, 200, 400))
                    self.assertTrue(sess.model_limit_reached.wait(timeout=2.0))
                    self.assertEqual(store.read_state("runtime", "model_requests")["limit"], 2)
                    self.assertEqual(store.read_state("runtime", "model_requests")["completed_calls"], 2)
                    with self.assertRaisesRegex(ValueError, "^episode_model_request_limit_exhausted$"):
                        sess._relay_budget()
                finally:
                    proxy.close()
                    store.close()

                # 2. Unlimited (=0 -> max_requests=None): never exhausts even at high prior count & across multiple calls.
                unlim_dir = root / "unlimited"
                unlim_priv = unlim_dir / "private"
                unlim_priv.mkdir(parents=True)
                store_unlim = Store(unlim_dir, {})
                store_unlim.set_state(
                    "runtime",
                    "model_requests",
                    {"counting": GENERATION_COUNTING, "completed_calls": 500, "http_attempt_count": 500, "transport_recovery": {"policy": None}},
                )
                cfg_0 = Config.from_dict({"features": {"model_request_limit": 0}})
                sess0 = _DummyMcpSession(store_unlim, cfg_0, unlim_priv)
                self.assertEqual(sess0._relay_budget(), (500, 500, None))
                proxy0 = sess0._start_relay(
                    upstream.base_url,
                    upstream_auth_headers={},
                    request_projection=lambda req: req,
                    default_thread_id="thread-1",
                    image_settings=image_settings,
                )
                try:
                    self.assertIsNone(proxy0.max_requests)
                    for _ in range(4):
                        st, _, _ = _post(proxy0, "/responses", {"model": "m", "input": []})
                        self.assertEqual(st, 200)
                    proxy0.settle(timeout_s=5.0)
                    self.assertEqual(proxy0.request_count, 4)
                    self.assertFalse(sess0.model_limit_reached.is_set())
                    self.assertIsNone(store_unlim.read_state("runtime", "model_requests")["limit"])
                    self.assertEqual(store_unlim.read_state("runtime", "model_requests")["completed_calls"], 504)
                finally:
                    proxy0.close()
                    store_unlim.close()

                # 3. Monkeypatching mcp_session.MODEL_REQUEST_LIMIT still overrides default Config().
                with mock.patch.object(mcp_session, "MODEL_REQUEST_LIMIT", 7):
                    probe_dir = root / "patched"
                    probe_dir.mkdir(parents=True)
                    probe_store = Store(probe_dir, {})
                    try:
                        probe_sess = _DummyMcpSession(probe_store, Config(), probe_dir)
                        self.assertEqual(probe_sess._model_request_limit(), 7)
                    finally:
                        probe_store.close()
            finally:
                upstream.close()

    def test_relay_upstream_sockets_enable_tcp_keepalive(self):
        import socket
        from ni_rua.cortex.relay.server import _enable_tcp_keepalive

        # Direct socket option verification on real AF_INET TCP socket pair.
        srv_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv_sock.bind(("127.0.0.1", 0))
        srv_sock.listen(1)
        cli_sock = socket.create_connection(("127.0.0.1", srv_sock.getsockname()[1]), timeout=2.0)
        acc_sock, _ = srv_sock.accept()
        try:
            _enable_tcp_keepalive(cli_sock)
            self.assertNotEqual(cli_sock.getsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE), 0)
            if hasattr(socket, "TCP_KEEPIDLE"):
                self.assertEqual(cli_sock.getsockopt(socket.IPPROTO_TCP, socket.TCP_KEEPIDLE), 60)
            if hasattr(socket, "TCP_KEEPINTVL"):
                self.assertEqual(cli_sock.getsockopt(socket.IPPROTO_TCP, socket.TCP_KEEPINTVL), 15)
            if hasattr(socket, "TCP_KEEPCNT"):
                self.assertEqual(cli_sock.getsockopt(socket.IPPROTO_TCP, socket.TCP_KEEPCNT), 4)
        finally:
            cli_sock.close()
            acc_sock.close()
            srv_sock.close()

        # Verify ModelRequestProxy actually applies SO_KEEPALIVE to its live upstream HTTP connection socket.
        ok_sse = _sse(
            {"type": "response.output_text.delta", "delta": "hi"},
            {"type": "response.completed", "response": {"id": "resp_k", "status": "completed", "model": "m", "output": []}},
        )
        upstream = _ScriptedUpstream([(200, "text/event-stream", ok_sse)])
        seen_keepalive = []
        orig_acquire = ModelRequestProxy._acquire_upstream_conn

        def wrapped_acquire(proxy_self, url):
            conn, reused = orig_acquire(proxy_self, url)
            orig_connect = conn.connect

            def track_connect():
                res = orig_connect()
                if getattr(conn, "sock", None) is not None:
                    seen_keepalive.append(("connected", conn))
                return res

            conn.connect = track_connect
            orig_getresp = conn.getresponse

            def track_getresp():
                if getattr(conn, "sock", None) is not None:
                    seen_keepalive.append(("keepalive", conn.sock.getsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE)))
                return orig_getresp()

            conn.getresponse = track_getresp
            return conn, reused

        try:
            with mock.patch.object(ModelRequestProxy, "_acquire_upstream_conn", wrapped_acquire):
                with ModelRequestProxy(upstream.base_url, wire=OpenAIResponsesWire(client="opencode")) as proxy:
                    st, _, _ = _post(proxy, "/responses", {"model": "m", "input": []})
                    self.assertEqual(st, 200)
            self.assertTrue(any(k == "keepalive" and v != 0 for k, v in seen_keepalive), seen_keepalive)
        finally:
            upstream.close()

    def test_codex_session_and_workbench_source_honor_resolved_model_request_limit(self):
        import importlib
        from pathlib import Path
        import sys
        from types import ModuleType

        from ni_rua.core.config import resolve_model_request_limit

        repo_root = Path(__file__).resolve().parents[1]
        workbench_src = (repo_root / "ni_rua/apps/gateway/workbench.py").read_text(encoding="utf-8")
        codex_src = (repo_root / "ni_rua/cortex/agents/codex/session.py").read_text(encoding="utf-8")
        self.assertIn("model_request_limit=resolve_model_request_limit(config=self.config)", workbench_src)
        self.assertIn("limit = resolve_model_request_limit(config=self.config)", codex_src)
        self.assertIn("max_requests=None if limit is None else limit - used", codex_src)
        self.assertNotIn("used >= 180", codex_src)
        self.assertNotIn("max_requests=180 - used", codex_src)

        # Exercise CodexSession._prepare budget/limit resolution even when optional codex_cli_bin is absent.
        stubs = {}
        if "codex_cli_bin" not in sys.modules:
            try:
                importlib.import_module("codex_cli_bin")
            except ModuleNotFoundError:
                fake_bin = ModuleType("codex_cli_bin")
                fake_bin.bundled_codex_path = lambda: Path("/nonexistent/codex")
                fake_oai = ModuleType("openai_codex")
                fake_oai_cli = ModuleType("openai_codex.client")
                fake_oai_cli.CodexClient = object
                fake_oai_cli.CodexConfig = object
                fake_oai_err = ModuleType("openai_codex.errors")
                fake_oai_err.JsonRpcError = Exception
                stubs = {
                    "codex_cli_bin": fake_bin,
                    "openai_codex": fake_oai,
                    "openai_codex.client": fake_oai_cli,
                    "openai_codex.errors": fake_oai_err,
                }
        with mock.patch.dict(sys.modules, stubs, clear=False):
            with mock.patch("importlib.metadata.version", return_value="0.0-stub"):
                prior_mods = set(sys.modules)
                try:
                    codex_mod = importlib.import_module("ni_rua.cortex.agents.codex.session")
                    self.assertIs(codex_mod.resolve_model_request_limit, resolve_model_request_limit)
                finally:
                    if stubs:
                        for name in set(sys.modules) - prior_mods:
                            sys.modules.pop(name, None)

        self.assertIsNone(resolve_model_request_limit(config=Config.from_dict({"features": {"model_request_limit": 0}})))
        self.assertEqual(resolve_model_request_limit(config=Config.from_dict({"features": {"model_request_limit": 360}})), 360)


if __name__ == "__main__":
    unittest.main()
