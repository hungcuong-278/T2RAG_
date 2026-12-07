"""openie_vi.py build --base_openie: the frozen OpenIE file is reproduced byte for byte, and an
extended corpus keeps the frozen records of its first passages (no LLM call)."""
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPT = os.path.join(ROOT, "data_vi", "openie_vi.py")
FROZEN = os.path.join(ROOT, "data_vi", "release", "openie_results_ner.json")
CORPUS = os.path.join(ROOT, "reproduce", "dataset", "vnhistory_corpus.json")


def md5(path):
    with open(path, "rb") as f:
        return hashlib.md5(f.read()).hexdigest()


class TestOpenieExt(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.dir, ignore_errors=True)

    def build(self, corpus, *extra):
        out = os.path.join(self.dir, "out.json")
        subprocess.run([sys.executable, SCRIPT, "build", "--corpus", corpus, "--meta", "none.jsonl",
                        "--base_openie", FROZEN, "--out", out, *extra],
                       cwd=self.dir, check=True, capture_output=True, text=True)
        return out

    def test_frozen_file_reproduced(self):
        self.assertEqual(md5(self.build(CORPUS)), md5(FROZEN))

    def test_extension_keeps_frozen_records(self):
        with open(CORPUS, encoding="utf-8") as f:
            corpus = json.load(f)
        ext = os.path.join(self.dir, "ext.json")
        with open(ext, "w", encoding="utf-8") as f:
            json.dump(corpus + [{"title": "Lê Thần Tông", "text": "Lê Thần Tông là vua nhà Lê trung hưng."}],
                      f, ensure_ascii=False)
        with self.assertRaises(subprocess.CalledProcessError):  # new passage has no OpenIE yet
            self.build(ext)
        with open(self.build(ext, "--allow_missing"), encoding="utf-8") as f:
            docs = json.load(f)["docs"]
        with open(FROZEN, encoding="utf-8") as f:
            frozen = json.load(f)["docs"]
        self.assertEqual(docs[:len(frozen)], frozen)
        self.assertEqual(docs[-1]["extracted_triples"], [])


if __name__ == "__main__":
    unittest.main()
