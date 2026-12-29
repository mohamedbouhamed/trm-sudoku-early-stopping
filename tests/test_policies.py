"""Regression tests for the stopping rules and compact external traces."""

import json
from contextlib import redirect_stdout
from io import StringIO
from statistics import mean
from unittest import TestCase

from replay import compare, signals
from src.paths import CONFIGS, DATA, RESULTS
from src.policy import decide, read, traces, valid
from src.solver import solve

SAMPLE = read(DATA / "custom.csv")[0]
Q, A = SAMPLE["question"], SAMPLE["answer"]
BAD = "1" * 81


class PolicyTests(TestCase):
    def test_sudoku_checker(self):
        self.assertEqual(solve(Q), A)
        self.assertTrue(valid(Q, A))
        self.assertFalse(valid("." * 81, BAD))
        self.assertFalse(valid("0" + Q[1:], A))
        self.assertFalse(valid(Q, A[:-1]))

    def test_stability_resets_when_grid_changes(self):
        seq = [(g, 0, 0) for g in [BAD, BAD, A, A, A, BAD]]
        self.assertEqual(decide(Q, seq, "Stability", 3), (5, A))
        self.assertEqual(decide(Q, seq, "Rules", None), (3, A))

    def test_default_step(self):
        run = [(BAD, 0, 0), (A, 0, 0)] * 8
        for mode, threshold in [
            ("Fixed", 16),
            ("Stability", 3),
            ("Confidence", 0.916),
            ("Learned", 0),
        ]:
            self.assertEqual(decide(Q, run, mode, threshold), (16, A))
        self.assertEqual(decide(Q, [(BAD, 0, 0)] * 16, "Rules", None), (16, BAD))

    def test_threshold_boundaries(self):
        run = [(BAD, 0.916, 0), (A, 0.99, 0.01)]
        self.assertEqual(decide(Q, run, "Learned", 0), (2, A))
        self.assertEqual(decide(Q, run, "Confidence", 0.916), (1, BAD))

    def test_wrong_early_exit_can_have_no_regression(self):
        row = signals(Q, A, [BAD] * 16)
        with redirect_stdout(StringIO()):
            self.assertEqual(compare("test", [row], 3), (1, 0, 0, 0, 0, 0, 1, 0))

    def test_recovered_grid(self):
        row = signals(Q, A, [BAD, A, A, A] + [BAD] * 12)
        with redirect_stdout(StringIO()):
            self.assertEqual(compare("test", [row], 3), (1, 0, 1, 1, 1, 0, 0, 0))

    def test_published_policy_table(self):
        thresholds = json.loads((CONFIGS / "thresholds.json").read_text())
        data = traces("custom")
        times = read(RESULTS / "latency.csv")
        for row in read(RESULTS / "comparison.csv"):
            mode = row["mode"]
            with self.subTest(mode=mode):
                pairs = [
                    decide(r["question"], seq, mode, thresholds[mode])
                    for r, seq in data
                ]
                solved = sum(
                    pred == r["answer"] for (_, pred), (r, _) in zip(pairs, data)
                )
                self.assertAlmostEqual(100 * solved / len(data), float(row["accuracy"]))
                self.assertAlmostEqual(
                    mean(t for t, _ in pairs), float(row["mean_steps"])
                )
                ms = [float(r["ms"]) for r in times if r["mode"] == mode]
                self.assertEqual(round(mean(ms), 2), float(row["mean_ms"]))
