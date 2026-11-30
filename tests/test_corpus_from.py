"""run_colab --corpus_from: a question set that shares another dataset's corpus, triplets and embeddings."""
import json
import os
import shutil
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import fake_env as fe  # noqa: E402
from test_reporting import make_dataset  # noqa: E402


class TestCorpusFrom(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import run_colab
        cls.root = fe.tmpdir()
        make_dataset(cls.root)
        # fake_hard: only a question file, no corpus file and no outputs/fake_hard_univ
        samples = json.load(open(os.path.join(cls.root, "reproduce", "dataset", "fake.json")))
        json.dump(samples[:1], open(os.path.join(cls.root, "reproduce", "dataset", "fake_hard.json"), "w"))
        old_cwd, old_argv = os.getcwd(), sys.argv
        os.environ.setdefault("GOOGLE_API_KEY", "fake")
        cls.summaries = {}
        try:
            os.chdir(cls.root)
            for name, extra in (("own", ["--dataset", "fake"]),
                                ("shared", ["--dataset", "fake_hard", "--corpus_from", "fake"])):
                fe.install_fakes(fe.FakeLLM(fe.chain_rules(named=True)))
                sys.argv = ["run_colab.py", "--llm_name", "fake-llm", "--embedding_name", "fake-embedding",
                            "--method", "trag_plus", "--fixes", "b,s1,s3", "--limit", "1",
                            "--cache_tag", name] + extra
                run_colab.main()
            for f in os.listdir("outputs/results"):
                data = json.load(open(os.path.join("outputs", "results", f)))
                key = "shared" if data["summary"]["dataset"] == "fake_hard" else "own"
                cls.summaries[key] = data
            cls.dirs = sorted(os.listdir("outputs"))
        finally:
            os.chdir(old_cwd)
            sys.argv = old_argv

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.root, ignore_errors=True)

    def test_same_index_same_answer(self):
        own, shared = self.summaries["own"], self.summaries["shared"]
        self.assertEqual(shared["summary"]["corpus"], "fake")
        self.assertEqual(own["summary"]["corpus"], "fake")
        self.assertEqual(shared["summary"]["openie_md5"], own["summary"]["openie_md5"])
        self.assertIsNotNone(shared["summary"]["openie_md5"])
        self.assertNotEqual(shared["summary"]["questions_md5"], own["summary"]["questions_md5"])
        self.assertEqual(shared["records"][0]["prediction"], own["records"][0]["prediction"])
        self.assertEqual(shared["records"][0]["em"], own["records"][0]["em"])
        self.assertEqual(shared["records"][0]["gold_docs_found"], own["records"][0]["gold_docs_found"])

    def test_no_new_index_folder(self):
        self.assertNotIn("fake_hard_univ", self.dirs)
        self.assertIn("fake_hard_llm_cache_shared", self.dirs)  # the LLM cache stays per question set

    def test_missing_corpus_stops(self):
        import run_colab
        old_cwd, old_argv = os.getcwd(), sys.argv
        try:
            os.chdir(self.root)
            sys.argv = ["run_colab.py", "--dataset", "fake_hard", "--llm_name", "fake-llm",
                        "--embedding_name", "fake-embedding", "--method", "trag", "--limit", "1"]
            with self.assertRaises(FileNotFoundError):
                run_colab.main()
        finally:
            os.chdir(old_cwd)
            sys.argv = old_argv


if __name__ == "__main__":
    unittest.main()
