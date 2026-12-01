"""Thinking tokens: proxy pass-through, cache metadata patch, counter, summary and merge (no network)."""
import os
import sys
import textwrap
import types
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "data_vi"))
if "anthropic" not in sys.modules:  # the proxy imports the client at module level
    sys.modules["anthropic"] = types.SimpleNamespace(Anthropic=object)

import gw_proxy  # noqa: E402


def reply(text, out_tokens, **usage_extra):
    usage = types.SimpleNamespace(input_tokens=5, output_tokens=out_tokens, **usage_extra)
    return types.SimpleNamespace(content=[types.SimpleNamespace(text=text)], stop_reason="end_turn", usage=usage)


class OneReplyClient:
    def __init__(self, resp):
        self.resp, self.messages = resp, self

    def create(self, **kwargs):
        return self.resp


def upstream(resp):
    up = gw_proxy.Upstream(["k"], 10, 5, 0, deadline=5, workers=1)
    up.client = lambda: (0, OneReplyClient(resp))
    return up


class TestProxyReasoning(unittest.TestCase):
    def test_reported_field_is_found(self):
        u = types.SimpleNamespace(input_tokens=1, output_tokens=900, reasoning_tokens=800)
        self.assertEqual(gw_proxy.reported_reasoning_tokens(u), 800)
        nested = types.SimpleNamespace(input_tokens=1, output_tokens=900,
                                       output_tokens_details=types.SimpleNamespace(thinking_tokens=700))
        self.assertEqual(gw_proxy.reported_reasoning_tokens(nested), 700)
        self.assertEqual(gw_proxy.reported_reasoning_tokens({"thoughts_token_count": 3}), 3)

    def test_no_field_means_none_not_an_estimate(self):
        u = types.SimpleNamespace(input_tokens=1, output_tokens=900, cache_read_input_tokens=0)
        self.assertIsNone(gw_proxy.reported_reasoning_tokens(u))

    def test_chat_returns_and_counts_reasoning(self):
        up = upstream(reply("Answer: X", 900, reasoning_tokens=850))
        out = up.chat({"model": "m", "messages": [{"role": "user", "content": "q"}]})
        self.assertEqual(out[4], 850)
        self.assertEqual((up.usage["reasoning_tokens"], up.usage["reasoning_calls"]), (850, 1))

    def test_chat_without_field(self):
        up = upstream(reply("Answer: X", 900))
        out = up.chat({"model": "m", "messages": [{"role": "user", "content": "q"}]})
        self.assertIsNone(out[4])
        self.assertEqual((up.usage["reasoning_tokens"], up.usage["reasoning_calls"]), (0, 0))


class TestCachePatch(unittest.TestCase):
    """After patch_t2rag.py, openai_gpt.py keeps reported reasoning tokens in the cache metadata."""

    def metadata_fn(self):
        path = os.path.join(ROOT, "src", "llm", "openai_gpt.py")
        if not os.path.exists(path):
            self.skipTest("needs the patched original repo (overlay)")
        with open(path, encoding="utf-8") as fh:
            src = fh.read()
        end = src.index("return response_message, metadata", src.index("# colab patch: reasoning tokens"))
        start = src.rindex("        metadata = {", 0, end)
        body = textwrap.dedent(src[start:end]) + "return response_message, metadata\n"
        ns = {}
        exec("def f(response, response_message):\n" + textwrap.indent(body, "    "), ns)
        return ns["f"]

    def run_patched(self, usage):
        resp = types.SimpleNamespace(usage=usage, choices=[types.SimpleNamespace(finish_reason="stop")])
        return self.metadata_fn()(resp, "Answer: X")[1]

    def test_field_is_kept(self):
        meta = self.run_patched(types.SimpleNamespace(prompt_tokens=1, completion_tokens=90,
                                                      completion_tokens_details={"reasoning_tokens": 80}))
        self.assertEqual(meta["reasoning_tokens"], 80)

    def test_field_absent(self):
        meta = self.run_patched(types.SimpleNamespace(prompt_tokens=1, completion_tokens=90,
                                                      completion_tokens_details=None))
        self.assertNotIn("reasoning_tokens", meta)
        self.assertEqual(meta["finish_reason"], "stop")


class TestCounter(unittest.TestCase):
    def test_estimate(self):
        import run_colab as rc
        self.assertEqual(rc.thinking_estimate(100, "x" * 35), 90)   # 35 chars = 10 tokens
        self.assertEqual(rc.thinking_estimate(5, "x" * 350), 0)     # never below 0

    def test_reported_and_estimated(self):
        import run_colab as rc
        metas = iter([{"prompt_tokens": 7, "completion_tokens": 100, "reasoning_tokens": 80},
                      {"prompt_tokens": 7, "completion_tokens": 100}])
        llm = types.SimpleNamespace(infer=lambda m: ("x" * 70, next(metas), False))
        c = rc.LLMCounter(llm)
        llm.infer([]), llm.infer([])
        snap = c.snapshot()
        self.assertEqual(snap["thinking_tokens"], 80)          # only the reported call
        self.assertEqual(snap["thinking_tokens_est"], 160)     # 2 x (100 - 70/3.5)
        self.assertEqual(snap["calls"], [[7, 100, False], [7, 100, False]])  # unchanged format
        c.reset()
        self.assertIsNone(c.snapshot()["thinking_tokens"])
        self.assertEqual(c.total["thinking_tokens_est"], 160)

    def test_nothing_reported_stays_none(self):
        import run_colab as rc
        llm = types.SimpleNamespace(infer=lambda m: ("ok", {"prompt_tokens": 1, "completion_tokens": 50}, True))
        c = rc.LLMCounter(llm)
        llm.infer([])
        self.assertIsNone(c.total["thinking_tokens"])
        self.assertGreater(c.total["thinking_tokens_est"], 0)


class TestMerge(unittest.TestCase):
    def batch(self, qid, est, reported, old_label=False):
        s = {"run_name": "r", "dataset": "d", "method": "trag", "num_questions": 1,
             "total_llm": {"llm_calls": 1, "completion_tokens": 100, "thinking_tokens_est": est},
             "thinking_tokens": reported, "thinking_tokens_est": est}
        s["thinking" if old_label else "thinking_requested"] = "off"
        return {"summary": s, "records": [{"id": int(qid[-1]), "qid": qid, "em": 1, "f1": 1,
                                           "thinking_tokens_est": est}]}

    def test_sums_and_share(self):
        import merge_results
        m = merge_results.merge([self.batch("q1", 90, None), self.batch("q2", 70, 60)])["summary"]
        self.assertEqual((m["thinking_tokens"], m["thinking_tokens_est"]), (60, 160))
        self.assertEqual(m["thinking_share_est"], 0.8)
        self.assertEqual(m["avg_thinking_tokens_est"], 80.0)

    def test_old_files_get_the_new_label(self):
        import merge_results
        m = merge_results.merge([self.batch("q1", 90, None, True), self.batch("q2", 70, None, True)])["summary"]
        self.assertEqual(m["thinking_requested"], "off")
        self.assertIsNone(m["thinking_tokens"])


if __name__ == "__main__":
    unittest.main()
