"""Tests for the pure parts of tools/alias_probe.py (no model, no LLM)."""
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools"))
import alias_probe as ap  # noqa: E402

OPENIE = {"docs": [{"idx": "1", "passage": "x", "extracted_triples": [
    ["Lý Dương Hoán", "chính là", "Lý Thần Tông"],
    ["Giản Định Đế", "có tên thật là", "Trần Ngỗi"],
    ["Lý Thần Tông", "có mẹ là", "Đỗ thị"],
    ["A", "còn gọi là", "a"]]}]}


class TestAliasProbe(unittest.TestCase):
    def test_alias_map_both_ways_and_skips_other_relations(self):
        m = ap.alias_map(OPENIE)
        self.assertEqual(m["lý dương hoán"], {"Lý Thần Tông"})
        self.assertEqual(m["trần ngỗi"], {"Giản Định Đế"})
        self.assertNotIn("đỗ thị", m)
        self.assertNotIn("a", m)  # same name after normalisation

    def test_variants_replace_the_named_side_only(self):
        clue = {"subject": "Lý Dương Hoán", "predicate": "có mẹ là", "object": "?B"}
        vs = ap.variants(clue, ap.alias_map(OPENIE))
        self.assertEqual(vs, [("Lý Dương Hoán", "Lý Thần Tông",
                               {"subject": "Lý Thần Tông", "predicate": "có mẹ là", "object": "?B"})])

    def test_stuck_clues_dedup(self):
        c = {"subject": "Trần Ngỗi", "predicate": "con của", "object": "?Mẹ"}
        trace = {"final_results": {"remaining_fuzzy_clues": [c],
                                   "all_final_clues": [c, {"subject": "X", "predicate": "là", "object": "Y"}]}}
        self.assertEqual(ap.stuck_clues(trace), [c])

    def test_gold_found(self):
        self.assertEqual(ap.gold_found([{"text": "Lý Thần Tông\nabc"}], ["Lý Thần Tông\nabc", "Đỗ Anh Vũ\nx"]),
                         ["Lý Thần Tông"])


if __name__ == "__main__":
    unittest.main()
