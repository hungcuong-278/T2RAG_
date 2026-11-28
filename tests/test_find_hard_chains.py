"""Tests for data_vi/find_hard_chains.py on a tiny fake corpus (no files needed)."""
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data_vi"))

import find_hard_chains as fh  # noqa: E402


def chunk(sid, title, text, section="(lead)"):
    return {"short_id": sid, "title": title, "text": text, "section": section}


class TestNames(unittest.TestCase):
    def test_real_alias(self):
        self.assertTrue(fh.is_real_alias("Trần Khâm", "Trần Nhân Tông"))
        self.assertFalse(fh.is_real_alias("Trần Nhơn Tông", "Trần Nhơn Tông (vua)"))
        self.assertFalse(fh.is_real_alias("Hồ Quí Li", "Hồ Quí Li"))
        self.assertFalse(fh.is_real_alias("Phật Hoàng Trần Nhân Tông", "Trần Nhân Tông"))
        self.assertFalse(fh.is_real_alias("Chiến tranh Nguyên Mông-Đại Việt lần 2",
                                          "Chiến tranh Nguyên Mông – Đại Việt lần 2"))

    def test_clean_mention(self):
        self.assertTrue(fh.clean_mention("vua là Trần Khâm, con trưởng", "Trần Khâm"))
        self.assertFalse(fh.clean_mention("bài thơ của Trần Mạnh Hảo.", "Trần Mạnh"))
        self.assertFalse(fh.clean_mention("có Thiên Thành công chúa và", "Thiên Thành"))

    def test_lookalikes(self):
        look = fh.lookalikes(["Trần Nhân Tông", "Trần Thánh Tông", "Lê Lợi"])
        self.assertEqual(look["Trần Nhân Tông"], ["Trần Thánh Tông"])
        self.assertNotIn("Lê Lợi", look)


class TestBuild(unittest.TestCase):
    def setUp(self):
        self.meta = [
            chunk("c1", "Trận X", "Năm 1285 vua Trần Khâm thân chinh đánh giặc ở trận X."),
            chunk("c2", "Trần Nhân Tông", "Trần Nhân Tông là con trưởng của Trần Thánh Tông."),
            chunk("c3", "Trần Nhân Tông", "Ông lập ra Thiền phái Y ở núi Yên Tử.", "Tu hành"),
            chunk("c4", "Trần Thánh Tông", "Trần Thánh Tông lên ngôi năm 1258.", "Trị vì"),
            chunk("c5", "Thiền phái Y", "Thiền phái Y là dòng thiền Việt.", "Lịch sử"),
        ]
        self.aliases = {"Trận X": [], "Trần Nhân Tông": ["Trần Khâm"], "Trần Thánh Tông": ["Trần Hoảng"],
                        "Thiền phái Y": []}

    def test_h1_hop_and_types(self):
        cands, _ = fh.build(self.meta, self.aliases, {"test_final": [], "chains": []}, per_final=5, top=20)
        chains = {">".join(c["chain"]): c for c in cands}
        c = chains["c1>c2>c4"]  # Trần Khâm (alias) -> passage without it -> Trần Thánh Tông (not lead)
        self.assertEqual(c["names"][0], "Trần Khâm")
        for t in ("H1", "H2", "H3", "H5"):
            self.assertIn(t, c["types"])

    def test_forbidden(self):
        cands, _ = fh.build(self.meta, self.aliases, {"test_final": ["c4"], "chains": ["c1>c3>c5"]}, 5, 20)
        chains = {">".join(c["chain"]) for c in cands}
        self.assertFalse(any(ch.endswith("c4") for ch in chains))
        self.assertNotIn("c1>c3>c5", chains)


if __name__ == "__main__":
    unittest.main()
