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
            self.assertTrue(q[0]["id"].endswith("/2hop_001#it1"))
            self.assertEqual(q[0]["clues"], [{"subject": "A"}])

    def test_check_against_the_recorded_passages(self):
        fp_ = {"env": {}, "entries": [
            {"id": "q1#it1", "query": "a", "ids": ["1", "2"], "scores": [0, 0], "recorded_ids": ["1", "2"]},
            {"id": "q1#it2", "query": "a", "ids": ["2", "1"], "scores": [0, 0], "recorded_ids": ["1", "2"]},
            {"id": "q2#it1", "query": "b", "ids": ["3", "9"], "scores": [0, 0], "recorded_ids": ["3", "4"]},
            {"id": "dev_q", "query": "c", "ids": ["5"], "scores": [0]}]}  # no recorded ids: skipped
        r = fp.check_against_traces(fp_)
        self.assertEqual((r["n_common"], r["identical"], r["order_only"], r["different"]), (3, 1, 1, 1))
        self.assertEqual(r["examples"][0]["only_a"], ["4"])   # recorded in the trace
        self.assertEqual(r["examples"][0]["only_b"], ["9"])   # returned by the replay

    def test_recorded_ids_and_several_trace_folders(self):
        with tempfile.TemporaryDirectory() as d:
            for k, qid in enumerate(["2hop_001", "2hop_002"]):
                sub = os.path.join(d, f"run_from{k}_10q_dev50")
                os.makedirs(sub)
                trace = {"query_id": qid, "query": "Ai?", "iterations": [{"iteration": 1,
                         "step_2_retrieval_and_expansion": {"input_traceable_clues": [],
                                                            "retrieved_passages": [{"passage_id": f"p{k}"}]}}]}
                with open(os.path.join(sub, f"{qid}_results.json"), "w", encoding="utf-8") as f:
                    json.dump(trace, f)
            q = fp.queries_from_traces(os.path.join(d, "run_from*_10q_dev50"))
            self.assertEqual([x["recorded_ids"] for x in q], [["p0"], ["p1"]])

    def test_ids_are_unique_across_batch_folders(self):
        """Every batch restarts query_id at query_0: ids must still be unique (bug of 8dc3c66)."""
        with tempfile.TemporaryDirectory() as d:
            for k in range(2):
                sub = os.path.join(d, f"run_from{k}_10q")
                os.makedirs(sub)
                trace = {"query_id": "query_0", "query": f"Q{k}", "iterations": [{"iteration": 1,
                         "step_2_retrieval_and_expansion": {"input_traceable_clues": [],
                                                            "retrieved_passages": [{"passage_id": f"p{k}"}]}}]}
                with open(os.path.join(sub, "query_0_results.json"), "w", encoding="utf-8") as f:
                    json.dump(trace, f)
            q = fp.queries_from_traces(os.path.join(d, "run_from*_10q"))
            self.assertEqual(len({x["id"] for x in q}), 2)
        dup = {"entries": [{"id": "x", "ids": [], "scores": []}, {"id": "x", "ids": [], "scores": []}]}
        with self.assertRaises(SystemExit):
            fp.compare(dup, dup)

    def test_embedding_fingerprint(self):
        import numpy as np
        import types
        with tempfile.TemporaryDirectory() as d:
            rag = types.SimpleNamespace(proposition_embeddings=np.ones((3, 4)) / 3, embedding_dir=d)
            a = fp.embedding_fingerprint(rag, built_after=0)
            self.assertEqual(a["emb_shape"], [3, 4])
            self.assertEqual(a["emb_source"], "computed, not cached")
            rag.proposition_embeddings = rag.proposition_embeddings + 1e-8  # below the 5-decimal rounding
            self.assertEqual(fp.embedding_fingerprint(rag, 0)["emb_md5"], a["emb_md5"])
            open(os.path.join(d, "proposition_embeddings.pkl"), "wb").close()
            self.assertEqual(fp.embedding_fingerprint(rag, built_after=1e12)["emb_source"], "cache file")

    def test_main_compare_runs(self):
        with tempfile.TemporaryDirectory() as d:
            pa, pb = os.path.join(d, "a.json"), os.path.join(d, "b.json")
            json.dump(fake([("q1", ["1"], [0.5])]), open(pa, "w"))
            json.dump(fake([("q1", ["1"], [0.5])]), open(pb, "w"))
            self.assertEqual(fp.main(["compare", pa, pb]), 0)


if __name__ == "__main__":
    unittest.main()
