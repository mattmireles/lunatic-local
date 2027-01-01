#!/usr/bin/env python3
"""Run: python3 README/Notes/receipts/plan-001/m2-ultra/test_nd_rows.py"""

import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lm_rows
import nd_cache
import nd_rows


class DecisionRowsTest(unittest.TestCase):
    def setUp(self):
        self.requested = {"seen": {"type": "noul"}}
        self.answer = {"type": "noul", "noul": 0.75}

    def test_error_with_answers(self):
        response = {"error": None, "answers": {"seen": self.answer}}
        with self.assertRaisesRegex(ValueError, "response contains an error"):
            nd_rows.checked_answers(response, self.requested)

    def test_missing_answers(self):
        with self.assertRaisesRegex(ValueError, "missing an answers object"):
            nd_rows.checked_answers({}, self.requested)

    def test_exact_requested_keys(self):
        for answers in ({}, {"seen": self.answer, "extra": self.answer}):
            with self.subTest(answers=answers), self.assertRaisesRegex(ValueError, "unexpected answer keys"):
                nd_rows.checked_answers({"answers": answers}, self.requested)
        answers = {"seen": self.answer}
        self.assertEqual(nd_rows.checked_answers({"answers": answers}, self.requested), answers)

    def test_invalid_typed_answers(self):
        for answer in ({"type": "error"}, {"type": "noul", "noul": "0.75"}, {"type": "noul", "noul": True}):
            with self.subTest(answer=answer), self.assertRaisesRegex(ValueError, "invalid noul"):
                nd_rows.checked_answers({"answers": {"seen": answer}}, self.requested)

    def test_choice_and_score_payloads(self):
        requested = nd_rows.questions(nd_rows.FACTS, 8)
        answers = {}
        for key, question in requested.items():
            kind = question["type"]
            if kind == "noul":
                answers[key] = self.answer
            elif kind == "choice":
                options = list(question["criteria"])
                answers[key] = {"type": kind, "choice": options[0], "confidence": 1, "probabilities": {
                    option: int(i == 0) for i, option in enumerate(options)
                }}
            else:
                answers[key] = {"type": kind, "score": 0, "confidence": 1, "probabilities": {"0": 1, "1": 0, "2": 0}}
        self.assertEqual(nd_rows.checked_answers({"answers": answers}, requested), answers)
        answers["amount_d8145"]["probabilities"].pop("2")
        with self.assertRaisesRegex(ValueError, "invalid score probabilities"):
            nd_rows.checked_answers({"answers": answers}, requested)

    def test_unsupported_question_count(self):
        self.assertEqual(nd_rows.parse_question_counts("1,8"), (1, 8))
        with self.assertRaisesRegex(ValueError, "ND_QS only supports"):
            nd_rows.parse_question_counts("1,4,8")

    def test_identical_arms_rejected(self):
        arm = {"bin_sha": "661d3f00bd936423", "env": {"state_cache": "1"}, "flags": ["--ctx", "32768"]}
        with self.assertRaisesRegex(ValueError, "identical declared interventions"):
            nd_rows.require_intervention(arm, {**arm, "flags": tuple(arm["flags"])})

    def test_single_axis_ablations_accepted(self):
        arm = {"bin_sha": "661d3f00bd936423", "env": {"state_cache": "1"}, "flags": ["--ctx", "32768"]}
        nd_rows.require_intervention(arm, {**arm, "env": {"state_cache": "0"}})
        nd_rows.require_intervention(arm, {**arm, "bin_sha": "deadbeefdeadbeef"})
        nd_rows.require_intervention(arm, {**arm, "flags": ["--ctx", "65536"]})

    def test_multi_axis_change_rejected(self):
        arm = {"bin_sha": "661d3f00bd936423", "env": {"state_cache": "1"}, "flags": ["--ctx", "32768"]}
        with self.assertRaisesRegex(ValueError, "multiple axes"):
            nd_rows.require_intervention(arm, {**arm, "bin_sha": "deadbeefdeadbeef", "env": {"state_cache": "0"}})
        with self.assertRaisesRegex(ValueError, "multiple axes"):
            nd_rows.require_intervention(arm, {**arm, "env": {"state_cache": "0"}, "flags": ["--ctx", "65536"]})

    def test_conflicting_serve_flags_rejected(self):
        for flag in ("--port", "--port=9999", "--host", "--host=0.0.0.0", "--ctx", "--ctx=4096"):
            with self.subTest(flag=flag), self.assertRaisesRegex(ValueError, "conflicting serve flag"):
                nd_rows.validate_extra_serve_args([flag])
        nd_rows.validate_extra_serve_args(["--threads", "4"])

    def test_owned_server_handoff_and_reap(self):
        stub = (
            "import http.server, os, signal, socket, sys\n"
            "class H(http.server.BaseHTTPRequestHandler):\n"
            "    def do_GET(self):\n"
            "        self.send_response(200); self.end_headers(); self.wfile.write(b'{\"data\":[]}')\n"
            "    def log_message(self, *a): pass\n"
            "srv = http.server.HTTPServer(('127.0.0.1', 0), H)\n"
            "port = srv.server_address[1]\n"
            "os.write(0, port.to_bytes(2, 'big'))\n"
            "def stop(*a): raise SystemExit(0)\n"
            "signal.signal(signal.SIGTERM, stop)\n"
            "srv.serve_forever()\n"
        )
        with tempfile.TemporaryFile("w+") as log:
            with nd_rows.owned_server([sys.executable, "-c", stub], dict(os.environ), log) as (proc, port):
                self.assertGreater(port, 0)
                self.assertIsNone(proc.poll())
            self.assertIsNotNone(proc.poll())

    def test_sibling_scripts_reuse_owned_server(self):
        self.assertIsNot(lm_rows.nd_rows.owned_server, None)
        self.assertIsNot(nd_cache.nd_rows.owned_server, None)
        self.assertFalse(hasattr(lm_rows, "PORT"))
        self.assertFalse(hasattr(nd_cache, "PORT"))

    def test_even_median(self):
        self.assertEqual(nd_rows.median_seconds([4, 10, 1, 2]), 3)


if __name__ == "__main__":
    unittest.main()
