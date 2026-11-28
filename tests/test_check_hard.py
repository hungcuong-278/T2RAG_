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

    def test_alias_already_in_previous_passage(self):
        meta = [dict(META[0], text=META[0]["text"] + " Trần Khâm tức Trần Nhân Tông."), META[1]]
        ctx = dict(CTX, meta=meta, by_id={m["short_id"]: m for m in meta})
        self.assertIn("K5b-step2-prev", ch.check(draft(), ctx)[0])

    def test_rare_cue_warning(self):
        meta = META + [dict(META[1], short_id="c3", text="Không liên quan.")]
        ctx = dict(CTX, meta=meta, by_id={m["short_id"]: m for m in meta})
        _, warns, _ = ch.check(draft(question="Mẹ của vị vua thân chinh ở trận X, người có mẹ là Thiều là ai?"), ctx)
        self.assertTrue(any(w.startswith("K14-step2") for w in warns))

    def test_mark_picks_closest_sentence(self):
        text = "Hưng Đạo Vương rút về Vạn Kiếp. Hưng Đạo Vương thảo bài hịch."
        self.assertIn(">>> Hưng Đạo Vương thảo bài hịch. <<<", ch.mark(text, "Hưng Đạo Vương", "Ai thảo bài hịch?"))

    def test_mark_extends_to_next_sentence(self):
        text = "Trần Ích Tắc là hoàng tử. Ông mở học đường, đào tạo Mạc Đĩnh Chi. Ông giỏi cờ."
        out = ch.mark(text, "Trần Ích Tắc", "Mạc Đĩnh Chi từng được hoàng tử nào đào tạo ở học đường?")
        self.assertIn(">>> Trần Ích Tắc là hoàng tử. Ông mở học đường, đào tạo Mạc Đĩnh Chi. <<<", out)

    def test_mark_extends_two_sentences_ahead(self):
        text = "Lê Văn Hưu là học giả. Ông soạn sử. Bộ sách 30 quyển dâng vua năm 1272. Hết."
        out = ch.mark(text, "Lê Văn Hưu", "Ai dâng bộ sách 30 quyển năm 1272?")
        self.assertIn(">>> Lê Văn Hưu là học giả. Ông soạn sử. Bộ sách 30 quyển dâng vua năm 1272. <<<", out)

    def test_mark_spans_uses_given_evidence(self):
        out = ch.mark_spans("A là cha B. C sinh năm 1357. Hết.", ["A là cha B.", "C sinh năm 1357.", "không có"])
        self.assertEqual(out, ">>> A là cha B. <<< >>> C sinh năm 1357. <<< Hết.")

    def test_mark_does_not_extend_without_new_words(self):
        text = "Hưng Đạo Vương thảo bài hịch. Quân sĩ đọc hịch."
        self.assertIn(">>> Hưng Đạo Vương thảo bài hịch. <<<", ch.mark(text, "Hưng Đạo Vương", "Ai thảo bài hịch?"))

    def test_sentences_keep_question_mark_in_dates(self):
        self.assertEqual(len(ch.sentences("Linh Từ (? - 1259), là vợ vua. Bà mất.")), 2)

    def test_bm25_rank_and_margin(self):
        rank = ch.bm25_ranker(META + [dict(META[1], short_id="c9", title="Khác", text="Một đoạn khác hẳn.")])
        r, margin = rank("mẹ là Thiều", "c2")
        self.assertEqual(r, 1)
        self.assertGreater(margin, 1.3)

    def test_same_entity(self):
        self.assertTrue(ch.same_entity("Trần Khâm", "Trần Nhân Tông", ALIASES))
        self.assertFalse(ch.same_entity("Trần Khâm", "Trận X", ALIASES))


if __name__ == "__main__":
    unittest.main()
