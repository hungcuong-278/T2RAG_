"""Tests for tools/merge_cache.py (no model needed)."""
import os
import sqlite3
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools"))

import merge_cache as mc  # noqa: E402

NAME = "gemini-3.8-flash_cache.sqlite"


def make(folder, rows):
    os.makedirs(folder, exist_ok=True)
    con = sqlite3.connect(os.path.join(folder, NAME))
    con.execute(mc.SCHEMA)
    con.executemany("INSERT OR REPLACE INTO cache VALUES (?, ?, ?)", rows)
    con.commit()
    con.close()


def rows(folder):
    con = sqlite3.connect(os.path.join(folder, NAME))
    out = dict((k, m) for k, m, _ in con.execute("SELECT key, message, metadata FROM cache"))
    con.close()
    return out


class TestMergeCache(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.src = os.path.join(self.tmp.name, "shared")
        self.dst = os.path.join(self.tmp.name, "local")
        make(self.src, [(f"k{i}", f"shared{i}", "{}") for i in range(5)])

    def tearDown(self):
        self.tmp.cleanup()

    def test_no_local_folder(self):
        r = mc.merge_cache(self.src, self.dst)[0]
        self.assertEqual((r["local_before"], r["source"], r["local_after"], r["added"]), (0, 5, 5, 5))

    def test_local_with_fewer_rows(self):
        make(self.dst, [("k0", "shared0", "{}"), ("new", "pilot", "{}")])
        r = mc.merge_cache(self.src, self.dst)[0]
        self.assertEqual((r["local_before"], r["local_after"], r["added"]), (2, 6, 4))

    def test_local_with_more_rows_loses_nothing(self):
        make(self.dst, [(f"x{i}", "mine", "{}") for i in range(8)])
        r = mc.merge_cache(self.src, self.dst)[0]
        self.assertEqual((r["local_before"], r["local_after"]), (8, 13))
        self.assertTrue(all(rows(self.dst)[f"x{i}"] == "mine" for i in range(8)))

    def test_same_key_keeps_the_local_row(self):
        make(self.dst, [("k1", "local answer", "{}")])
        mc.merge_cache(self.src, self.dst)
        self.assertEqual(rows(self.dst)["k1"], "local answer")

    def test_source_is_not_changed(self):
        make(self.dst, [("only_local", "x", "{}")])
        mc.merge_cache(self.src, self.dst)
        self.assertNotIn("only_local", rows(self.src))
        self.assertEqual(len(rows(self.src)), 5)

    def test_unreadable_source_stops(self):
        with self.assertRaises(SystemExit) as e:
            mc.merge_cache(os.path.join(self.tmp.name, "missing"), self.dst)
        self.assertIn("Cannot read the shared cache", str(e.exception))
        self.assertFalse(os.path.exists(self.dst))


if __name__ == "__main__":
    unittest.main()
