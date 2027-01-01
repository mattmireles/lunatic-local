#!/usr/bin/env python3
"""Run: python3 README/Notes/receipts/plan-001/m2-ultra/test_nd_rows.py"""

import unittest

import nd_rows


class DecisionRowsTest(unittest.TestCase):
    def setUp(self):
        self.requested = {"seen": {"type": "noul"}}
        self.answer = {"type": "noul", "noul": 0.75}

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

    def test_same_binary_env_toggle_is_a_valid_ablation(self):
        arm = {"bin_sha": "661d3f00bd936423", "env": {"state_cache": "1"}, "flags": ["--ctx", "32768"]}
        nd_rows.require_intervention(arm, {**arm, "env": {"state_cache": "0"}})

    def test_even_median(self):
        self.assertEqual(nd_rows.median_seconds([4, 10, 1, 2]), 3)


if __name__ == "__main__":
    unittest.main()
