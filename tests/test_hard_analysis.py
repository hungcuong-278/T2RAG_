"""Tests for tools/hard_analysis.py on a tiny fake hard set (no LLM, no network)."""
import json
import os
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
import hard_analysis as ha  # noqa: E402

# same paragraph fields as reproduce/dataset/vnhistory_hard.json
P = [{"idx": 0, "title": "A", "paragraph_text": "A sinh ra B.", "is_supporting": True},
     {"idx": 1, "title": "B", "paragraph_text": "B mất năm 1100.", "is_supporting": True}]
Q = [{"id": "2hop_h001", "question": "q1", "answer": "1100", "answer_aliases": [], "paragraphs": P,
      "question_decomposition": [{"question": "con A?", "answer": "B", "paragraph_support_idx": 0},
                                 {"question": "B mất?", "answer": "1100", "paragraph_support_idx": 1}],
      "hard_types": ["H2"]},
     {"id": "2hop_h002", "question": "q2", "answer": "X", "answer_aliases": [], "paragraphs": P,
      "question_decomposition": [{"question": "a", "answer": "B", "paragraph_support_idx": 0},
                                 {"question": "b", "answer": "X", "paragraph_support_idx": 1}],
      "hard_types": ["H1"]}]


def trace(passages, clues):
    return {"iterations": [{"step_2_retrieval_and_expansion": {"retrieved_passages": [{"text": t} for t in passages]}}],
            "final_results": {"all_final_clues": clues, "final_evidence": ""}}


class TestHardAnalysis(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.mkdtemp()
        self.qpath = os.path.join(self.d, "hard.json")
        json.dump(Q, open(self.qpath, "w", encoding="utf-8"), ensure_ascii=False)

    def run_file(self, name, ems, traces=None):
        tdir = os.path.join(self.d, "traces_" + name)
        os.makedirs(tdir)
        recs = []
        for (qid, em), tr in zip(ems, traces or [None] * len(ems)):
            recs.append({"qid": qid, "hops": 2, "em": em, "f1": em, "prediction": "p", "gold_answers": ["g"],
                         "trace_file": f"{qid}.json", "gold_docs_found": 1, "gold_docs_total": 2})
            if tr:
                json.dump(tr, open(os.path.join(tdir, f"{qid}.json"), "w", encoding="utf-8"), ensure_ascii=False)
        path = os.path.join(self.d, name + ".json")
        json.dump({"summary": {"dataset": "vnhistory_hard", "trace_dir": tdir, "lang": "vi"}, "records": recs},
                  open(path, "w", encoding="utf-8"))
        return path

    def test_first_break_missing_passage(self):
        kind, hop, _ = ha.first_break(Q[0], trace(["A\nA sinh ra B."], [{"subject": "A", "predicate": "con", "object": "B"}]))
        self.assertEqual((kind, hop), ("missing passage", 2))

    def test_first_break_wrong_reasoning(self):
        kind, hop, seen = ha.first_break(Q[0], trace(["A\nA sinh ra B.", "B\nB mất năm 1100."], [{"subject": "A", "predicate": "con", "object": "C"}]))
        self.assertEqual((kind, hop, seen), ("wrong reasoning", 1, 1))

    def test_first_break_final_answer(self):
        kind, hop, _ = ha.first_break(Q[0], trace(["A\nA sinh ra B.", "B\nB mất năm 1100."], [{"subject": "A", "predicate": "con", "object": "B"}]))
        self.assertEqual((kind, hop), ("final answer", 2))

    def test_old_text_field_still_works(self):
        q = dict(Q[0], paragraphs=[{"title": "A", "text": "x"}, {"title": "B", "text": "y"}])
        self.assertEqual(ha.hop_chain(q)[0], ("A\nx", "B"))

    def test_real_hard_set_file(self):
        qs = ha.load_questions(os.path.join(ROOT, "reproduce", "dataset", "vnhistory_hard.json"))
        self.assertEqual(len(qs), 56)
        for q in qs.values():
            chain = ha.hop_chain(q)
            self.assertEqual(len(chain), int(q["id"][0]))
            self.assertTrue(all(gold and gold.startswith(gold.split("\n")[0] + "\n") for gold, _ in chain))
            self.assertTrue(all(a for _, a in chain))

    def test_report_tables_and_diff_rows(self):
        t = trace(["A\nA sinh ra B."], [{"subject": "A", "predicate": "con", "object": "B"}])
        base = self.run_file("trag", [("2hop_h001", 0), ("2hop_h002", 1)], [t, None])
        new = self.run_file("plus", [("2hop_h001", 1), ("2hop_h002", 0)], [None, t])
        out = os.path.join(self.d, "out.md")
        ha.main(["--questions", self.qpath, "--run", f"trag={base}", "--run", f"plus={new}", "--out", out])
        with open(out, encoding="utf-8") as f:
            md = f.read()
        self.assertIn("2 câu trag và plus khác nhau (plus đúng 1, trag đúng 1)", md)
        self.assertIn("| H1 alias | 1 | 100.0 (1) | 0.0 (0) |", md)
        self.assertIn("0 / missing passage bước 2", md)


if __name__ == "__main__":
    unittest.main()
