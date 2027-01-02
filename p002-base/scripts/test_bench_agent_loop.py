#!/usr/bin/env python3
"""Unit and mock-server tests for scripts/bench_agent_loop.py.

Run: python3 -m unittest scripts/test_bench_agent_loop.py
"""

from __future__ import annotations

import contextlib
import io
import json
import pathlib
import sys
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

SCRIPTS_DIR = pathlib.Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import bench_agent_loop as bench  # noqa: E402


class MetricsUnitTest(unittest.TestCase):
    def test_percentile_empty_and_values(self):
        self.assertIsNone(bench.percentile([], 95))
        self.assertEqual(bench.percentile([42.0], 95), 42.0)
        vals = [10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0, 90.0, 100.0]
        self.assertAlmostEqual(bench.percentile(vals, 50), 55.0, places=3)
        self.assertAlmostEqual(bench.percentile(vals, 95), 95.5, places=3)
        self.assertAlmostEqual(bench.percentile(vals, 100), 100.0, places=3)

    def test_inter_token_gaps_and_window_overlap(self):
        # Timestamps in seconds: gaps are 10ms, 10ms, 500ms (spanning [1.05, 1.50]), 15ms
        ts = [1.000, 1.010, 1.020, 1.520, 1.535]
        all_gaps = bench.compute_gaps_ms(ts)
        self.assertEqual([round(g, 1) for g in all_gaps], [10.0, 10.0, 500.0, 15.0])

        # Cold prefill window [1.050, 1.500] falls strictly inside the [1.020, 1.520] stall gap
        overlap = bench.compute_gaps_ms(ts, overlap_windows=[(1.050, 1.500)])
        self.assertEqual([round(g, 1) for g in overlap], [500.0])

        # Window strictly after all tokens yields no overlap gaps
        none_overlap = bench.compute_gaps_ms(ts, overlap_windows=[(2.0, 3.0)])
        self.assertEqual(none_overlap, [])

        # Fewer than 2 timestamps -> empty gaps
        self.assertEqual(bench.compute_gaps_ms([]), [])
        self.assertEqual(bench.compute_gaps_ms([1.0]), [])

    def test_merge_intervals(self):
        self.assertEqual(bench.merge_intervals_duration([]), 0.0)
        self.assertAlmostEqual(
            bench.merge_intervals_duration([(0.0, 2.0), (1.0, 3.5), (5.0, 6.0)]),
            4.5,
            places=6,
        )

    def test_distinct_agent_contexts_do_not_collapse(self):
        c0 = bench.build_repo_context("agent-0", target_tokens=2000, run_id="seed1")
        c1 = bench.build_repo_context("agent-1", target_tokens=2000, run_id="seed1")
        self.assertNotEqual(c0[:200], c1[:200])
        # Roughly 3.5-4.5 chars/token => ~7000-9000 chars for 2000 tokens
        self.assertGreater(len(c0), 6000)
        self.assertLess(len(c0), 10000)
        # Deterministic for same agent + run_id
        self.assertEqual(c0, bench.build_repo_context("agent-0", target_tokens=2000, run_id="seed1"))
        # Different run_id busts cross-run cache
        self.assertNotEqual(c0[:200], bench.build_repo_context("agent-0", target_tokens=2000, run_id="seed2")[:200])

    def test_followup_message_builders(self):
        base = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "task 1"},
        ]
        # Pure append-only keeps assistant content and appends tool output
        nxt_append = bench.append_followup_turn(
            base,
            pattern="append_only",
            assistant_content="Here is my patch.",
            assistant_reasoning="internal chain",
            tool_output="pytest: 12 passed",
        )
        self.assertEqual(len(nxt_append), 4)
        self.assertEqual(nxt_append[2]["role"], "assistant")
        self.assertEqual(nxt_append[2]["content"], "Here is my patch.")
        self.assertNotIn("reasoning_content", nxt_append[2])
        self.assertIn("pytest: 12 passed", nxt_append[3]["content"])

        # Thinking-stripped drops reasoning_content and uses fallback if content was empty
        nxt_strip = bench.append_followup_turn(
            base,
            pattern="thinking_stripped",
            assistant_content="",
            assistant_reasoning="long hidden reasoning that hit max_tokens",
            tool_output="cargo test: 1 failed",
        )
        self.assertEqual(len(nxt_strip), 4)
        self.assertEqual(nxt_strip[2]["role"], "assistant")
        self.assertNotIn("reasoning_content", nxt_strip[2])
        self.assertTrue(len(nxt_strip[2]["content"]) > 0)
        self.assertIn("cargo test: 1 failed", nxt_strip[3]["content"])


class FakeAgentServerHandler(BaseHTTPRequestHandler):
    """Fake OpenAI SSE server with prefix cache accounting and optional cold-prefill blocking."""

    lock = threading.Lock()
    received_bodies: list[dict] = []
    cached_prefixes: list[str] = []
    cold_prefill_active = threading.Event()
    cold_stall_s: float = 0.0
    fail_on_agent: str | None = None
    drop_done: bool = False
    drop_usage: bool = False
    use_timings_cache_n: bool = False

    def log_message(self, *_):
        pass

    def do_GET(self):
        if self.path.rstrip("/") == "/v1/models":
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps({"data": [{"id": "fake-model"}]}).encode("utf-8"))
            return
        self.send_response(404)
        self.end_headers()

    def do_POST(self):
        raw_len = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(raw_len).decode("utf-8"))
        ua = self.headers.get("User-Agent", "")
        with self.lock:
            self.received_bodies.append({"ua": ua, "body": body})

        if self.fail_on_agent and self.fail_on_agent in ua:
            self.send_response(503)
            self.end_headers()
            return

        rendered = "\n".join(f"{m['role']}:{m.get('content', '')}" for m in body["messages"])
        prompt_tokens = max(16, len(rendered) // 4)
        is_cold_intruder = "cold-intruder" in ua

        # Compute longest prefix match against previously completed turns
        with self.lock:
            best_chars = 0
            for prev in self.cached_prefixes:
                lim = min(len(prev), len(rendered))
                k = 0
                while k < lim and prev[k] == rendered[k]:
                    k += 1
                if k > best_chars:
                    best_chars = k
        cached_tokens = min(prompt_tokens, best_chars // 4)

        if is_cold_intruder and self.cold_stall_s > 0:
            self.cold_prefill_active.set()
            time.sleep(self.cold_stall_s)
            self.cold_prefill_active.clear()
        else:
            time.sleep(0.01)

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()

        thinking = bool(body.get("enable_thinking", False))
        out_tokens = 20
        chunks = 5
        for i in range(chunks):
            # If cold intruder is prefilling, simulate blocking decode stall on peers
            if not is_cold_intruder and self.cold_prefill_active.is_set():
                while self.cold_prefill_active.is_set():
                    time.sleep(0.005)
            delta = {}
            if thinking and i < 2:
                delta["reasoning_content"] = f"think step {i} "
            else:
                delta["content"] = f"reply chunk {i} "
            self._send_sse({"choices": [{"delta": delta}]})
            time.sleep(0.012)

        if not self.drop_usage:
            usage: dict = {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": out_tokens,
            }
            event: dict = {"choices": [{"delta": {}, "finish_reason": "stop"}], "usage": usage}
            if self.use_timings_cache_n:
                event["timings"] = {"cache_n": cached_tokens}
            else:
                usage["prompt_tokens_details"] = {"cached_tokens": cached_tokens}
            self._send_sse(event)
        if not self.drop_done:
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()

        # Save prompt + content into fake prefix cache
        full = rendered + "\nassistant:" + "".join(
            f"reply chunk {i} " for i in range(chunks) if not (thinking and i < 2)
        )
        with self.lock:
            self.cached_prefixes.append(full)

    def _send_sse(self, obj: dict) -> None:
        self.wfile.write(b"data: " + json.dumps(obj).encode("utf-8") + b"\n\n")
        self.wfile.flush()


class EndToEndMockServerTest(unittest.TestCase):
    def setUp(self):
        FakeAgentServerHandler.received_bodies = []
        FakeAgentServerHandler.cached_prefixes = []
        FakeAgentServerHandler.cold_prefill_active.clear()
        FakeAgentServerHandler.cold_stall_s = 0.0
        FakeAgentServerHandler.fail_on_agent = None
        FakeAgentServerHandler.drop_done = False
        FakeAgentServerHandler.drop_usage = False
        FakeAgentServerHandler.use_timings_cache_n = False

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), FakeAgentServerHandler)
        self.server.handle_error = lambda *_: None
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        self.url = f"http://127.0.0.1:{self.server.server_port}"

    def test_concurrent_mixed_patterns_and_cold_prefill_stall_detection(self):
        FakeAgentServerHandler.cold_stall_s = 0.18
        with tempfile.TemporaryDirectory() as td:
            out_json = pathlib.Path(td) / "out.json"
            argv = [
                "bench_agent_loop.py",
                "--url", self.url,
                "--label", "mock-stall",
                "--agents", "3",
                "--turns", "2",
                "--base-tokens", "400",
                "--turn-growth-tokens", "100",
                "--cold-tokens", "600",
                "--max-tokens", "32",
                "--stagger-s", "0.01",
                "--tool-pause-s", "0.02",
                "--cold-on-turn", "2",
                "--json", str(out_json),
            ]
            old_argv = sys.argv
            sys.argv = argv
            buf = io.StringIO()
            try:
                with contextlib.redirect_stdout(buf):
                    rc = bench.main()
            finally:
                sys.argv = old_argv

            self.assertEqual(rc, 0)
            data = json.loads(out_json.read_text())
            self.assertEqual(data["model"], "fake-model")
            self.assertEqual(data["errors"], [])

            summary = data["summary"]
            # 3 agents x 2 turns + 1 cold intruder = 7 turns total
            self.assertEqual(len(data["turns"]), 7)
            self.assertEqual(summary["warm_turns"]["count"], 3)
            # Both append_only and thinking_stripped patterns must be present
            by_pat = summary["warm_turns_by_pattern"]
            self.assertIn("append_only", by_pat)
            self.assertIn("thinking_stripped", by_pat)
            self.assertGreater(summary["warm_turns"]["cache_hit_pct"], 50.0)
            self.assertIsNotNone(summary["cold_intruder"])
            self.assertGreater(summary["aggregate_tps"], 0.0)
            self.assertGreater(summary["per_stream_decode_tps"]["median"], 0.0)

            # Blocking stall (~180ms) must show up in decode_gaps_during_cold_prefill_ms
            overlap = summary["decode_gaps_during_cold_prefill_ms"]
            self.assertGreater(overlap["count"], 0)
            self.assertGreaterEqual(overlap["max_ms"], 120.0)

            # Table output includes key columns
            out_txt = buf.getvalue()
            self.assertIn("Warm cache hit", out_txt)
            self.assertIn("Cold-prefill overlap gap", out_txt)

    def test_splash_timings_cache_n_fallback(self):
        FakeAgentServerHandler.use_timings_cache_n = True
        res = bench.run_benchmark(
            url=self.url,
            model="fake-model",
            label="splash-compat",
            num_agents=2,
            turns=2,
            pattern="mixed",
            base_tokens=300,
            turn_growth_tokens=80,
            cold_intruder=False,
            cold_tokens=400,
            cold_on_turn=2,
            cold_delay_s=None,
            max_tokens=32,
            stagger_s=0.01,
            tool_pause_s=0.01,
            effort="low",
            temperature=0.0,
            top_p=0.95,
            top_k=64,
            seed=42,
            timeout_s=30.0,
            run_id="splash1",
        )
        self.assertEqual(res["errors"], [])
        self.assertGreater(res["summary"]["warm_turns"]["total_cached_tokens"], 0)

    def test_server_error_returns_nonzero_and_records_error(self):
        FakeAgentServerHandler.fail_on_agent = "agent-1"
        with tempfile.TemporaryDirectory() as td:
            out_json = pathlib.Path(td) / "err.json"
            old_argv = sys.argv
            sys.argv = [
                "bench_agent_loop.py",
                "--url", self.url,
                "--agents", "2",
                "--turns", "2",
                "--base-tokens", "200",
                "--turn-growth-tokens", "50",
                "--no-cold-intruder",
                "--stagger-s", "0.01",
                "--tool-pause-s", "0.01",
                "--json", str(out_json),
            ]
            try:
                with contextlib.redirect_stdout(io.StringIO()):
                    rc = bench.main()
            finally:
                sys.argv = old_argv
            self.assertEqual(rc, 1)
            saved = json.loads(out_json.read_text())
            self.assertGreaterEqual(len(saved["errors"]), 1)

    def test_truncated_sse_and_missing_usage_are_errors(self):
        FakeAgentServerHandler.drop_done = True
        with self.assertRaisesRegex(RuntimeError, "DONE"):
            bench.stream_chat_turn(
                url=self.url,
                model="fake-model",
                agent_id="a0",
                messages=[{"role": "user", "content": "hi"}],
                max_tokens=16,
                thinking=False,
                effort="none",
                temperature=0.0,
                top_p=0.95,
                top_k=64,
                seed=1,
                timeout_s=10.0,
                t0=time.monotonic(),
            )
        FakeAgentServerHandler.drop_done = False
        FakeAgentServerHandler.drop_usage = True
        with self.assertRaisesRegex(RuntimeError, "usage"):
            bench.stream_chat_turn(
                url=self.url,
                model="fake-model",
                agent_id="a0",
                messages=[{"role": "user", "content": "hi"}],
                max_tokens=16,
                thinking=False,
                effort="none",
                temperature=0.0,
                top_p=0.95,
                top_k=64,
                seed=1,
                timeout_s=10.0,
                t0=time.monotonic(),
            )


if __name__ == "__main__":
    unittest.main()
