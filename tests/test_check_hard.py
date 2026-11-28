"""Tests for data_vi/check_hard.py on a tiny fake corpus."""
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data_vi"))

import check_hard as ch  # noqa: E402


def chunk(sid, title, text, section="(lead)"):
    return {"short_id": sid, "title": title, "text": text, "section": section}


META = [chunk("c1", "Trận X", "Năm 1285 vua Trần Khâm thân chinh đánh giặc ở trận X."),
        chunk("c2", "Trần Nhân Tông", "Trần Nhân Tông có mẹ là Thiều.", "Gia đình")]
ALIASES = {"Trận X": [], "Trần Nhân Tông": ["Trần Khâm"], "Trần Thánh Tông": []}
CTX = {"meta": META, "by_id": {m["short_id"]: m for m in META}, "aliases": ALIASES,
       "look": {"Trần Nhân Tông": ["Trần Thánh Tông"]}, "forbidden": {"test_final": [], "chains": []},
       "old_questions": []}


def draft(**kw):
    d = {"draft_id": "h1", "hops": 2, "question": "Mẹ của vị vua thân chinh ở trận X năm 1285 là ai?",
         "answer": "Thiều", "answer_aliases": [], "hard_types": ["H1", "H2", "H3"],
         "steps": [{"chunk": "c1", "question": "?", "answer": "Trần Khâm"},
                   {"chunk": "c2", "question": "?", "answer": "Thiều",
                    "bridge_alias": {"from": "Trần Khâm", "to": "Trần Nhân Tông", "source": "aliases.json"}}]}
    d.update(kw)
    return d


class TestCheck(unittest.TestCase):
    def test_good_draft(self):
        errs, warns, holds = ch.check(draft(), CTX)
        self.assertEqual(errs, [])
        self.assertTrue(holds["H1"] and holds["H3"])

    def test_errors(self):
        errs, _, _ = ch.check(draft(question="Mẹ của Trần Khâm là ai?"), CTX)
        self.assertIn("K3-step1", errs)
        errs, _, _ = ch.check(draft(hard_types=["H5"]), CTX)
        self.assertIn("K10-H5", errs)
        errs, _, _ = ch.check(draft(answer="Thiều Thiều Thiều Thiều Thiều Thiều Thiều"), CTX)
        self.assertIn("K4", errs)
        ctx = dict(CTX, forbidden={"test_final": ["c2"], "chains": []})
        self.assertIn("K11-test_final", ch.check(draft(), ctx)[0])

    def test_same_entity(self):
        self.assertTrue(ch.same_entity("Trần Khâm", "Trần Nhân Tông", ALIASES))
        self.assertFalse(ch.same_entity("Trần Khâm", "Trận X", ALIASES))


if __name__ == "__main__":
    unittest.main()
