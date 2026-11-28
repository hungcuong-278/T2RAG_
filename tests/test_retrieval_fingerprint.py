"""Tests for the compare mode of tools/retrieval_fingerprint.py (no model needed)."""
import json
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools"))

import retrieval_fingerprint as fp  # noqa: E402


def fake(entries):
    return {"env": {"device": "x", "commit": "c"},
            "entries": [{"id": i, "query": i, "ids": ids, "scores": sc, "hash": fp.id_hash(ids)}
                        for i, ids, sc in entries]}


class TestCompare(unittest.TestCase):
    def test_counts(self):
        a = fake([("q1", ["1", "2"], [0.5, 0.4]), ("q2", ["3", "4"], [0.3, 0.2]), ("q3", ["5", "6"], [0.1, 0.1]),
                  ("q4", ["7"], [0.9])])
        b = fake([("q1", ["1", "2"], [0.5001, 0.4]), ("q2", ["4", "3"], [0.3, 0.2]), ("q3", ["5", "9"], [0.1, 0.1])])
        r = fp.compare(a, b)
        self.assertEqual((r["n_common"], r["only_in_a"]), (3, 1))
        self.assertEqual((r["identical"], r["order_only"], r["different"]), (1, 1, 1))
        self.assertEqual(r["examples"][0]["only_a"], ["6"])
        self.assertEqual(r["examples"][0]["only_b"], ["9"])
        self.assertAlmostEqual(r["max_score_diff_identical"], 0.0001, places=6)

    def test_queries_from_traces_skip_graph_rounds(self):
        with tempfile.TemporaryDirectory() as d:
            trace = {"query_id": "2hop_001", "query": "Ai?", "iterations": [
                {"iteration": 1, "step_2_retrieval_and_expansion": {"input_traceable_clues": [{"subject": "A"}]}},
                {"iteration": 2, "step_2_retrieval_and_expansion": {"input_traceable_clues": []},
                 "graph_fallback": {"reason": "unresolved"}},
                {"step": "graph_reanswer"}]}
            with open(os.path.join(d, "2hop_001_results.json"), "w", encoding="utf-8") as f:
                json.dump(trace, f)
            q = fp.queries_from_traces(d)
            self.assertEqual(len(q), 1)
            self.assertEqual(q[0]["id"], "2hop_001#it1")
            self.assertEqual(q[0]["clues"], [{"subject": "A"}])

    def test_main_compare_runs(self):
        with tempfile.TemporaryDirectory() as d:
            pa, pb = os.path.join(d, "a.json"), os.path.join(d, "b.json")
            json.dump(fake([("q1", ["1"], [0.5])]), open(pa, "w"))
            json.dump(fake([("q1", ["1"], [0.5])]), open(pb, "w"))
            self.assertEqual(fp.main(["compare", pa, pb]), 0)


if __name__ == "__main__":
    unittest.main()
