"""Tests for the graph fallback G (flag "g") of src/TRAG_plus.py, with the fake LLM and corpus.

Run from the repo root:  python -m unittest discover tests -v
"""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.getcwd())

import fake_env as fe  # noqa: E402
from test_trag_plus import build  # noqa: E402

FULL = ["b", "s1", "s2", "s3", "s4"]


def stuck_rules():
    """Hops 1 and 2 resolve, hop 3 (the birth year) never does: the chain is stuck."""
    rules = [r for r in fe.chain_rules(named=True) if "Tran Lieu\nPredicate: was born in" not in r[0][0]]
    final = rules.pop()  # the final-answer rule

    def answer(prompt):
        return "1211" if "Tran Lieu was born in 1211" in prompt else "unknown"

    return rules + [(final[0], answer)]


class TestGraph(unittest.TestCase):
    def test_graph_is_built_from_triples(self):
        from src.TRAG_plus import TRAGPlus
        rag, _ = build(TRAGPlus, fe.chain_rules(), fixes=["b", "g"])
        g = rag._build_graph()
        self.assertEqual(g["n_p"], len(fe.DOCS))
        self.assertIn("tran hung dao", g["ents"])
        self.assertIn("tran lieu", g["ents"])

    def test_ppr_reaches_the_next_hop_and_skips_seen_passages(self):
        from src.TRAG_plus import TRAGPlus
        rag, _ = build(TRAGPlus, fe.chain_rules(), fixes=["b", "g"])
        clue = {"subject": "Tran Hung Dao", "predicate": "has father", "object": "?B"}
        seen = [{"retrieved_passages": [{"passage_id": rag._build_graph()["pids"][1], "text": fe.passage(1)}]}]
        out = rag._graph_retrieve("Who was the father of Tran Hung Dao?", [clue], seen)
        texts = [p["text"] for p in out["retrieved_passages"]]
        self.assertIn("tran hung dao", out["graph_seeds"])
        self.assertNotIn(fe.passage(1), texts)            # already retrieved
        self.assertTrue(any("Tran Lieu" in t for t in texts))
        self.assertTrue(out["retrieved_propositions"])     # propositions of the graph passages

    def test_no_seed_no_passages(self):
        from src.TRAG_plus import TRAGPlus
        rag, _ = build(TRAGPlus, fe.chain_rules(), fixes=["b", "g"])
        out = rag._graph_retrieve("Xyzzy?", [], [])
        self.assertEqual(out["retrieved_passages"], [])

    def test_solved_question_costs_nothing_extra(self):
        """A chain that resolves and a good answer: same prompts with and without g."""
        from src.TRAG_plus import TRAGPlus
        rag_a, llm_a = build(TRAGPlus, fe.chain_rules(), fixes=FULL)
        out_a = rag_a.trag_qa(fe.QUESTION, query_id="q0")
        rag_b, llm_b = build(TRAGPlus, fe.chain_rules(), fixes=FULL + ["g"])
        out_b = rag_b.trag_qa(fe.QUESTION, query_id="q0")
        self.assertEqual(out_a["answer"], out_b["answer"])
        self.assertEqual(llm_a.prompts, llm_b.prompts)
        self.assertEqual(out_b["plus_stats"]["g_round"], 0)
        self.assertEqual(out_b["plus_stats"]["g_reanswer"], 0)

    def test_stuck_chain_gets_one_graph_round(self):
        from src.TRAG_plus import TRAGPlus
        # qa_top_k=1: normal retrieval sees one passage per round, so the graph has new ones to offer
        rag, llm = build(TRAGPlus, stuck_rules(), fixes=["b", "s1", "s3", "g"], qa_top_k=1)
        out = rag.trag_qa(fe.QUESTION, query_id="q1")
        ps = out["plus_stats"]
        self.assertEqual(ps["g_round"], 1)
        self.assertGreater(ps["g_passages"], 0)
        graph_rounds = [r for r in out["all_retrieval_results"] if r.get("graph")]
        self.assertEqual(len(graph_rounds), 1)            # at most one graph search per question

    def test_bad_answer_is_asked_again_with_graph_evidence(self):
        from src.TRAG_plus import TRAGPlus, YEAR_QUESTION
        self.assertTrue(YEAR_QUESTION.search("Trần Liễu sinh năm nào?"))
        self.assertTrue(YEAR_QUESTION.search(fe.QUESTION))
        rules = fe.chain_rules()[:-1]                     # the chain resolves, only the answer is bad
        final_key = fe.chain_rules()[-1][0]
        # without the graph passage the model gives a place (no year); with it, the year
        rules.append((final_key, lambda prompt: "1211" if "The Mongol fleet was led by" in prompt else "Thang Long"))
        rag, llm = build(TRAGPlus, rules, fixes=["b", "s1", "s3", "g"], qa_top_k=1)
        out = rag.trag_qa(fe.QUESTION, query_id="q2")
        ps = out["plus_stats"]
        self.assertEqual(ps["g_reanswer"], 1)
        self.assertEqual(ps["g_answer_changed"], 1)
        self.assertEqual(out["answer"], "1211")
        final_prompts = [p for p in llm.prompts if "Based on the reasoning clues" in p]
        self.assertEqual(len(final_prompts), 2)            # one extra final-answer call, no more

    def test_reanswer_that_is_still_bad_keeps_the_first_answer(self):
        from src.TRAG_plus import TRAGPlus
        rules = stuck_rules()[:-1] + [(fe.chain_rules()[-1][0], "Thang Long")]
        rag, llm = build(TRAGPlus, rules, fixes=["b", "s1", "s3", "g"], qa_top_k=1)
        out = rag.trag_qa(fe.QUESTION, query_id="q3")
        self.assertEqual(out["answer"], "Thang Long")
        self.assertEqual(out["plus_stats"]["g_answer_changed"], 0)

    def test_graph_passages_stay_out_of_the_answer_when_the_graph_round_resolves_nothing(self):
        from src.TRAG_plus import TRAGPlus
        rag, llm = build(TRAGPlus, stuck_rules(), fixes=["b", "s1", "s3", "g"], qa_top_k=1)
        out = rag.trag_qa(fe.QUESTION, query_id="q4")
        ps = out["plus_stats"]
        self.assertEqual(ps["g_round"], 1)
        self.assertEqual(ps["g_resolved"], 0)              # the stuck hop stays stuck
        graph_texts = [p["text"] for r in out["all_retrieval_results"] if r.get("graph")
                       for p in r["retrieved_passages"]]
        final = [p for p in llm.prompts if "Based on the reasoning clues" in p][0]
        self.assertTrue(graph_texts)
        self.assertFalse(any(t[:200] in final for t in graph_texts))

    def test_answer_check(self):
        from src.TRAG_plus import TRAGPlus
        rag, _ = build(TRAGPlus, fe.chain_rules(), fixes=["b", "g"])
        self.assertEqual(rag._answer_needs_graph("Trần Liễu sinh năm nào?", "Thăng Long"), "no_year")
        self.assertIsNone(rag._answer_needs_graph("Trần Liễu sinh năm nào?", "1211"))
        self.assertEqual(rag._answer_needs_graph("Ai là cha của Trần Hưng Đạo?", "không rõ"), "abstain")
        self.assertIsNone(rag._answer_needs_graph("Ai là cha của Trần Hưng Đạo?", "Trần Liễu"))

    def test_h2a_is_an_alias(self):
        from src.TRAG_plus import TRAGPlus
        rag, _ = build(TRAGPlus, fe.chain_rules(), fixes=["b", "h2a"])
        self.assertTrue(rag.on("g"))


if __name__ == "__main__":
    unittest.main()
