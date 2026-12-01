"""Tests for external MCP usage notifications, driver.log parsing, and cache metadata in SO-101 video exports."""
from __future__ import annotations

import json
from pathlib import Path
import sqlite3
import tempfile
import unittest
import unittest.mock
import urllib.request

from ni_rua.core.storage.store import Store
from ni_rua.cortex.agents.external.session import EXTERNAL_USAGE_NOTIFICATION, ExternalSession
from ni_rua.robot.backends.so101 import motion_video_metadata


class TestSo101ExternalUsageMetadata(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(prefix="ni-rua-ext-usage-")
        self.root = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def test_mcp_notification_turns_with_cache_and_price_card(self):
        run = self.root / "ext_mcp_turns"
        run.mkdir()
        (run / "effective_config.json").write_text(json.dumps({
            "agent": {"backend": "external"},
        }), encoding="utf-8")
        lines = [
            json.dumps({
                "channel": "mcp",
                "direction": "received",
                "message": {
                    "jsonrpc": "2.0",
                    "method": EXTERNAL_USAGE_NOTIFICATION,
                    "params": {
                        "scope": "turn",
                        "model": "gpt-6.2-sol",
                        "provider": "api.example.com",
                        "effort": "high",
                        "input_tokens": 100_000,
                        "cached_input_tokens": 0,
                        "output_tokens": 2_000,
                        "reasoning_output_tokens": 500,
                    },
                },
            }),
            json.dumps({
                "channel": "mcp",
                "direction": "received",
                "message": {
                    "jsonrpc": "2.0",
                    "method": EXTERNAL_USAGE_NOTIFICATION,
                    "params": {
                        "scope": "turn",
                        "model": "gpt-6.2-sol",
                        "provider": "api.example.com",
                        "effort": "high",
                        "input_tokens": 150_000,
                        "cached_input_tokens": 100_000,
                        "output_tokens": 3_000,
                        "reasoning_output_tokens": 1_000,
                    },
                },
            }),
        ]
        (run / "agent-raw.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")

        with unittest.mock.patch("ni_rua.core.usage.DEFAULT_LOCAL_PRICE_CARD_PATHS", ()):
            meta = motion_video_metadata.resolve_header_metadata(None, run_dir=run)

        self.assertIsNotNone(meta)
        self.assertEqual(meta["label"], "External-GPT 6.2 Sol-high")
        self.assertEqual(meta["total_tokens"], 255_000)
        self.assertEqual(meta["cached_input_tokens"], 100_000)
        self.assertEqual(meta["uncached_input_tokens"], 150_000)
        self.assertAlmostEqual(meta["cache_hit_rate"], 0.4, places=6)
        self.assertEqual(meta["tokens_source"], "agent_raw.external_mcp_usage")
        # 150k * $2/M + 100k * $0.10/M + 5k * $10/M = 0.30 + 0.01 + 0.05 = $0.36
        self.assertAlmostEqual(meta["cost_usd"], 0.36, places=6)
        self.assertEqual(meta["currency"], "USD")
        self.assertIn("default_price_card", meta["cost_source"])

    def test_mcp_tools_call_meta_cumulative_with_provider_cost(self):
        run = self.root / "ext_mcp_meta"
        run.mkdir()
        (run / "effective_config.json").write_text(json.dumps({
            "agent": {"backend": "external"},
            "model": {"name": "gpt-6.2-sol", "effort": "high"},
        }), encoding="utf-8")
        (run / "agent-raw.jsonl").write_text(json.dumps({
            "channel": "mcp",
            "direction": "received",
            "message": {
                "jsonrpc": "2.0",
                "id": 9,
                "method": "tools/call",
                "params": {
                    "name": "run_finish",
                    "arguments": {"summary": "done"},
                    "_meta": {
                        "ni_rua/usage": {
                            "scope": "cumulative",
                            "model": "gpt-6.2-sol",
                            "provider": "api.example.com",
                            "input_tokens": 2_000_000,
                            "cached_input_tokens": 1_880_000,
                            "output_tokens": 9_000,
                            "cost_usd": 0.55,
                            "currency": "USD",
                        }
                    },
                },
            },
        }) + "\n", encoding="utf-8")

        meta = motion_video_metadata.resolve_header_metadata(None, run_dir=run)
        self.assertEqual(meta["total_tokens"], 2_009_000)
        self.assertEqual(meta["cached_input_tokens"], 1_880_000)
        self.assertAlmostEqual(meta["cache_hit_rate"], 0.94, places=6)
        self.assertAlmostEqual(meta["cost_usd"], 0.55, places=6)
        self.assertEqual(meta["cost_source"], "agent_raw.external_mcp_usage")

    def test_driver_log_with_and_without_cache(self):
        # 1. With cached_input_tokens -> exact tokens + cache_hit_rate + auto price-card cost.
        run_cached = self.root / "driver_cached"
        run_cached.mkdir()
        (run_cached / "driver.log").write_text(
            "\n".join([
                "model: gpt-6.2-sol  provider: api.example.com  effort: high",
                "",
                "[0] model reply 2.0s  input_tokens=100000 cached_input_tokens=0 output_tokens=1000 reasoning_tokens=200",
                "[1] model reply 3.0s  input_tokens=150000 cached_input_tokens=100000 output_tokens=4000 reasoning_tokens=1000",
            ]) + "\n",
            encoding="utf-8",
        )
        with unittest.mock.patch("ni_rua.core.usage.DEFAULT_LOCAL_PRICE_CARD_PATHS", ()):
            meta_c = motion_video_metadata.resolve_header_metadata(None, run_dir=run_cached)
        self.assertEqual(meta_c["label"], "External-GPT 6.2 Sol-high")
        self.assertEqual(meta_c["total_tokens"], 255_000)
        self.assertEqual(meta_c["cached_input_tokens"], 100_000)
        self.assertAlmostEqual(meta_c["cache_hit_rate"], 0.4, places=6)
        self.assertAlmostEqual(meta_c["cost_usd"], 0.36, places=6)
        self.assertEqual(meta_c["tokens_source"], "driver_log")

        # 2. Without cached_input_tokens -> exact tokens recovered, cost stays None (never fabricated).
        run_nocache = self.root / "driver_nocache"
        run_nocache.mkdir()
        (run_nocache / "driver.log").write_text(
            "\n".join([
                "model: gpt-6.2-sol  provider: api.example.com  effort: high",
                "[0] model reply 2.0s  input_tokens=26894 output_tokens=14 reasoning_tokens=0",
                "[1] model reply 1.8s  input_tokens=48342 output_tokens=15 reasoning_tokens=0",
            ]) + "\n",
            encoding="utf-8",
        )
        with unittest.mock.patch("ni_rua.core.usage.DEFAULT_LOCAL_PRICE_CARD_PATHS", ()):
            meta_nc = motion_video_metadata.resolve_header_metadata(None, run_dir=run_nocache)
        self.assertEqual(meta_nc["total_tokens"], 26894 + 14 + 48342 + 15)
        self.assertIsNone(meta_nc["cost_usd"])
        self.assertNotIn("cached_input_tokens", meta_nc)
        self.assertNotIn("cache_hit_rate", meta_nc)

    def test_external_session_records_usage_notification_event(self):
        run = self.root / "live_ext"
        run.mkdir()
        store = Store(run, dict(run_id="r", episode_id="e", env_instance_id="i", env_generation=1))
        self.addCleanup(store.close)
        from dataclasses import replace
        from ni_rua.core.config import Config
        base_cfg = Config()
        cfg = replace(
            base_cfg,
            agent=replace(
                base_cfg.agent,
                backend="external",
                external=replace(base_cfg.agent.external, mcp_port=0),
            ),
        )
        session = ExternalSession(run, store, lambda params: {"success": True}, config=cfg)
        session.start([], "briefing")
        self.addCleanup(session.close)

        body = json.dumps({
            "jsonrpc": "2.0",
            "method": EXTERNAL_USAGE_NOTIFICATION,
            "params": {
                "scope": "turn",
                "model": "gpt-6.2-sol",
                "provider": "api.example.com",
                "effort": "high",
                "input_tokens": 50_000,
                "cached_input_tokens": 45_000,
                "output_tokens": 500,
                "reasoning_output_tokens": 120,
            },
        }).encode("utf-8")
        req = urllib.request.Request(
            session.bridge.url,
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=5) as resp:
            self.assertEqual(resp.status, 202)

        events = store.events_by_type(("agent.external_usage_reported",))
        self.assertEqual(len(events), 1)
        payload = events[0]["payload"]
        self.assertTrue(payload["self_reported"])
        self.assertEqual(payload["cached_input_tokens"], 45_000)
        self.assertEqual(payload["uncached_input_tokens"], 5_000)
        self.assertAlmostEqual(payload["cache_hit_rate"], 0.9, places=6)

        with unittest.mock.patch("ni_rua.core.usage.DEFAULT_LOCAL_PRICE_CARD_PATHS", ()):
            meta = motion_video_metadata.resolve_header_metadata(None, run_dir=run)
        self.assertEqual(meta["total_tokens"], 50_500)
        self.assertEqual(meta["cached_input_tokens"], 45_000)
        self.assertAlmostEqual(meta["cache_hit_rate"], 0.9, places=6)
        # 5k*$2/M + 45k*$0.10/M + 500*$10/M = 0.01 + 0.0045 + 0.005 = 0.0195
        self.assertAlmostEqual(meta["cost_usd"], 0.0195, places=6)


if __name__ == "__main__":
    unittest.main()
