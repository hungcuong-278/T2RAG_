"""build_ext_corpus.py: frozen passages keep their order; new articles are appended; duplicates are skipped."""
import json
import os
import shutil
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "data_vi"))

import build_ext_corpus as bec  # noqa: E402


def sentence(word, n):
    return " ".join([word] * (n - 1)) + "."


def write_raw(raw_dir, title, pageid, sections):
    extract = "\n".join(f"== {h} ==\n{body}" if h else body for h, body in sections)
    with open(os.path.join(raw_dir, f"{pageid}.json"), "w", encoding="utf-8") as f:
        json.dump({"title": title, "pageid": pageid, "revid": pageid * 10, "extract": extract}, f, ensure_ascii=False)


class TestExtCorpus(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.raw = os.path.join(self.dir, "raw")
        os.makedirs(self.raw)
        self.base = os.path.join(self.dir, "base.json")
        self.base_items = [{"title": "Lý Thần Tông", "text": sentence("lý", 80)},
                           {"title": "Nhà Trần", "text": sentence("trần", 90)}]
        with open(self.base, "w", encoding="utf-8") as f:
            json.dump(self.base_items, f, ensure_ascii=False)
        # new article (two sections), and one article already in the frozen corpus
        write_raw(self.raw, "Lê Thần Tông", 1, [("", sentence("lê", 120)), ("Thân thế", sentence("thần", 100)),
                                                 ("Tham khảo", sentence("nguồn", 50))])
        write_raw(self.raw, "Nhà Trần", 2, [("", sentence("trần", 90))])
        self.out = os.path.join(self.dir, "out.json")
        self.meta = os.path.join(self.dir, "meta.jsonl")

    def tearDown(self):
        shutil.rmtree(self.dir, ignore_errors=True)

    def run_build(self, *extra):
        bec.main(["--raw_dir", self.raw, "--base", self.base, "--out", self.out, "--meta", self.meta,
                  "--base_md5", "", *extra])

    def test_append_keeps_frozen_ids(self):
        self.run_build()
        out = json.load(open(self.out, encoding="utf-8"))
        self.assertEqual(out[:2], self.base_items)
        new = out[2:]
        self.assertEqual({d["title"] for d in new}, {"Lê Thần Tông"})   # "Nhà Trần" skipped
        self.assertEqual(len(new), 2)                                    # reference section dropped
        meta = [json.loads(line) for line in open(self.meta, encoding="utf-8")]
        self.assertEqual([m["short_id"] for m in meta], ["c0002", "c0003"])

    def test_stats_writes_nothing(self):
        self.run_build("--stats")
        self.assertFalse(os.path.exists(self.out))

    def test_wrong_frozen_md5_stops(self):
        with self.assertRaises(SystemExit):
            bec.main(["--raw_dir", self.raw, "--base", self.base, "--out", self.out, "--meta", self.meta,
                      "--base_md5", "0" * 32])

    def test_real_frozen_md5(self):
        self.assertEqual(bec.md5(os.path.join(ROOT, bec.BASE)), bec.BASE_MD5)


if __name__ == "__main__":
    unittest.main()
