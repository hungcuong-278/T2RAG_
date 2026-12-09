"""Tests for the run_batches cell of notebooks/T2RAG_Colab_v6.ipynb with a fake run_colab.py (no LLM)."""
import contextlib
import io
import json
import os
import re
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

FAKE_RUN = r'''
import argparse, json, os, sys
ap = argparse.ArgumentParser()
for a in ("--dataset", "--method", "--tag", "--fixes"):
    ap.add_argument(a)
ap.add_argument("--start", type=int)
ap.add_argument("--limit", type=int)
a, _ = ap.parse_known_args()
print("[1/%d]    1s  a question" % a.limit)
print("noise line")
if os.environ.get("FAIL_AT") == str(a.start):
    print("Traceback: boom")
    sys.exit(1)
label = a.method + ("_fx-" + "-".join(sorted(a.fixes.split(","))) if a.method == "trag_plus" else "")
name = f"{a.dataset}_{label}_m" + (f"_from{a.start}" if a.start else "") + f"_{a.limit}q_{a.tag}.json"
json.dump({"summary": {"ExactMatch": 0.5}}, open(os.path.join("outputs", "results", name), "w"))
'''

FAKE_MERGE = r'''
import json, sys
out = sys.argv[sys.argv.index("-o") + 1]
json.dump({"summary": {"ExactMatch": 0.5, "F1": 0.6, "EM_lenient": 0.7}}, open(out, "w"))
'''


def cell_source():
    with open(os.path.join(ROOT, "notebooks", "T2RAG_Colab_v6.ipynb"), encoding="utf-8") as f:
        nb = json.load(f)
    src = next("".join(c["source"]) for c in nb["cells"] if "def run_batches" in "".join(c["source"]))
    return "\n".join(l for l in src.splitlines() if not l.lstrip().startswith(("%", "!")))


class TestRunBatchesCell(unittest.TestCase):
    def setUp(self):
        self.cwd = os.getcwd()
        self.d = tempfile.mkdtemp()
        os.chdir(self.d)
        os.makedirs("outputs/results")
        open("run_colab.py", "w").write(FAKE_RUN)
        open("merge_results.py", "w").write(FAKE_MERGE)
        self.ns = {"os": os, "json": json, "subprocess": subprocess, "LLM_NAME": "m"}
        exec(cell_source().replace("python ", sys.executable + " "), self.ns)
        self.ns.update(backup=lambda: None, COMMON="", _cost=lambda: None)

    def tearDown(self):
        os.chdir(self.cwd)
        os.environ.pop("FAIL_AT", None)

    def run_cell(self, *args, **kw):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            out = self.ns["run_batches"](*args, **kw)
        return out, buf.getvalue()

    def test_progress_and_merge(self):
        out, log = self.run_cell("vnhistory", "trag", 0, 4, "t", size=2)
        self.assertTrue(out.endswith("vnhistory_trag_m_t.json"))
        self.assertIn("lô 1/2 (câu 0..1) bắt đầu", log)
        self.assertRegex(log, r"xong lô 2/2 sau [\d.]+ phút \| EM lô 0.5 \| còn 0 lô")
        self.assertIn("[1/2]", log)
        self.assertNotIn("noise line", log)
        self.assertIn("XONG: EM 0.5 | F1 0.6", log)

    def test_finished_batch_is_skipped(self):
        self.run_cell("vnhistory", "trag", 0, 2, "t", size=2)
        _, log = self.run_cell("vnhistory", "trag", 0, 2, "t", size=2)
        self.assertIn("đã có, bỏ qua", log)

    def test_failed_batch_prints_tail_and_stops(self):
        os.environ["FAIL_AT"] = "2"
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf), self.assertRaises(SystemExit):
            self.ns["run_batches"]("vnhistory", "trag_plus", 0, 4, "t", extra="--fixes s1,b", size=2)
        log = buf.getvalue()
        self.assertIn("30 dòng cuối", log)
        self.assertIn("noise line", log)  # the tail shows every line, not only the kept ones
        self.assertIn("trag_plus_fx-b-s1", log)


if __name__ == "__main__":
    unittest.main()
