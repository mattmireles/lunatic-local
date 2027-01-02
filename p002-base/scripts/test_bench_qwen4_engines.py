#!/usr/bin/env python3
"""The harness against a fake server that misbehaves. Run: python3 scripts/test_bench_qwen4_engines.py"""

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

import bench_qwen4_engines as bench

TOKENS, PER_CHUNK = 32, 4  # several tokens per chunk, as speculative decoding sends them


class Fake(BaseHTTPRequestHandler):
    usage, die, refuse, cached = True, False, False, 0
    die_at, posts = None, 0  # die in the reply to this request, counted from 1

    def log_message(self, *_):
        pass

    def do_GET(self):
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b'{"data": []}')

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        Fake.posts += 1
        die = Fake.die or Fake.posts == Fake.die_at
        self.send_response(503 if Fake.refuse and "Raft" in body["messages"][0]["content"] else 200)
        self.end_headers()
        for i in range(TOKENS // PER_CHUNK):
            self.event({"choices": [{"delta": {"content": "abcd"}}]})
            time.sleep(0.002)
            if die and i == 3:
                return
        if Fake.usage:
            details = {"cached_tokens": Fake.cached}
            self.event({"choices": [], "usage": {
                "prompt_tokens": 1000, "completion_tokens": TOKENS, "prompt_tokens_details": details}})
        self.wfile.write(b"data: [DONE]\n\n")

    def event(self, obj):
        self.wfile.write(b"data: " + json.dumps(obj).encode() + b"\n\n")
        self.wfile.flush()


class HarnessTest(unittest.TestCase):
    def setUp(self):
        Fake.usage, Fake.die, Fake.refuse, Fake.cached = True, False, False, 0
        Fake.die_at, Fake.posts = None, 0
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = pathlib.Path(tmp.name) / "new" / "res.json"
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Fake)
        self.server.handle_error = lambda *_: None  # the harness hangs up on a bad reply
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        fixture = bench.load_c19_fixture
        self.addCleanup(setattr, bench, "load_c19_fixture", fixture)
        bench.load_c19_fixture = lambda: ("text", "{{DOCUMENT}}", {"questions": []})

    def chat(self):
        return bench.stream_chat(self.url, "m", [{"role": "user", "content": "hi"}], max_tokens=8, effort="low")

    def suite(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            res = bench.run_head2head(self.url, "m", "fake", repeats=2, out=self.out)
        return res["median"], out.getvalue()

    def test_healthy(self):
        self.assertEqual(self.chat()["output_tokens"], TOKENS)
        median, out = self.suite()
        self.assertEqual(median["concurrent_3"]["aggregate_tps"]["n"], 2)
        self.assertNotIn("WARNING", out)
        self.assertNotIn("FAILED", out)

    def test_chunks_are_not_counted_as_tokens(self):
        Fake.usage = False
        with self.assertRaisesRegex(RuntimeError, "no token usage"):
            self.chat()

    def test_a_reply_cut_short_is_an_error(self):
        Fake.die = True
        with self.assertRaisesRegex(RuntimeError, "DONE"):
            self.chat()

    def test_a_refused_stream_yields_no_concurrent_medians(self):
        Fake.refuse = True
        median, out = self.suite()
        self.assertEqual(median["concurrent_3"], {})
        self.assertIn("FAILED: c2_go_raftlog", out)

    def main(self, repeats):
        argv = ["bench", "--suite", "head2head", "--url", self.url, "--model", "m", "--label", "fake",
                "--out", str(self.out), "--repeats", str(repeats)]
        self.addCleanup(setattr, sys, "argv", sys.argv)
        sys.argv = argv
        with contextlib.redirect_stdout(io.StringIO()):
            code = bench.main()
        return code, json.loads(self.out.read_text())

    def test_a_bad_reply_loses_only_its_own_run(self):
        Fake.die_at = 9 + 2  # each run sends 9 requests; this is code_gen of run 2
        code, saved = self.main(repeats=3)
        self.assertEqual(code, 1)
        self.assertEqual(len(saved["runs"]), 2)
        self.assertEqual(saved["median"]["code_gen"]["gen_tps"]["n"], 2)
        self.assertRegex(saved["failed_runs"][0], "run 2: .*DONE")

    def test_results_are_saved_after_every_run(self):
        seen = []
        real = bench.write_results
        self.addCleanup(setattr, bench, "write_results", real)
        bench.write_results = lambda out, res: (real(out, res), seen.append(len(json.loads(out.read_text())["runs"])))
        self.assertEqual(self.main(repeats=2)[0], 0)
        self.assertEqual(seen, [1, 2])

    def test_every_run_failing_still_writes_a_file(self):
        Fake.die = True
        code, saved = self.main(repeats=2)
        self.assertEqual((code, saved["runs"], len(saved["failed_runs"])), (1, [], 2))

    def test_a_refused_stream_exits_nonzero(self):
        Fake.refuse = True
        self.assertEqual(self.main(repeats=1)[0], 1)

    def test_a_warm_server_is_reported(self):
        Fake.cached = 990
        median, out = self.suite()
        self.assertIn("WARNING: longctx_qa should be cold", out)
        self.assertNotIn("prompt_tps", median["longctx_followup"])


if __name__ == "__main__":
    unittest.main()
