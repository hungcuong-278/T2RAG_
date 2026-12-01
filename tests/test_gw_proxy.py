"""Tests for the deadline handling of data_vi/gw_proxy.py with a fake gateway client (no network)."""
import os
import sys
import threading
import time
import types
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data_vi"))
if "anthropic" not in sys.modules:  # the proxy imports the client at module level
    sys.modules["anthropic"] = types.SimpleNamespace(Anthropic=object)

import gw_proxy  # noqa: E402


class FakeClient:
    def __init__(self, delays, release=None, out=1, details=None):
        self.delays, self.release = list(delays), release
        self.out, self.details = out, details
        self.messages = self

    def create(self, **kwargs):
        d = self.delays.pop(0) if self.delays else 0.0
        if d == "hang":
            self.release.wait(5)
        else:
            time.sleep(d)
        return types.SimpleNamespace(content=[types.SimpleNamespace(text="ok")], stop_reason="end_turn",
                                     usage=types.SimpleNamespace(input_tokens=1, output_tokens=self.out,
                                                                 output_tokens_details=self.details))


def upstream(client, deadline, workers=1, retries=0, warn_tokens=0):
    up = gw_proxy.Upstream(["k"], 10, 5, retries, deadline=deadline, workers=workers, warn_tokens=warn_tokens)
    up.client = lambda: (0, client)
    return up


class TestDeadline(unittest.TestCase):
    def test_slow_call_is_abandoned_and_counted(self):
        release = threading.Event()
        up = upstream(FakeClient(["hang"], release), deadline=0.3)
        t = time.time()
        with self.assertRaises(RuntimeError):
            up.chat({"model": "m", "messages": [{"role": "user", "content": "hi"}]})
        self.assertLess(time.time() - t, 2.0)
        self.assertEqual(up.usage["abandoned"], 1)
        self.assertEqual(up.error_kinds["TimeoutError"], 1)
        release.set()

    def test_queue_time_does_not_count(self):
        # one worker: the second call waits ~0.4 s in the queue, then runs 0.2 s; deadline 0.5 s
        up = upstream(FakeClient([0.4, 0.2]), deadline=0.5)
        out = []
        th = threading.Thread(target=lambda: out.append(up.chat({"model": "m", "messages": []})))
        th.start()
        time.sleep(0.05)
        out.append(up.chat({"model": "m", "messages": []}))
        th.join()
        self.assertEqual(len(out), 2)
        self.assertEqual(up.usage["abandoned"], 0)
        self.assertEqual(up.usage["calls"], 2)

    def test_default_deadline_is_300(self):
        import argparse  # noqa: F401
        src = open(gw_proxy.__file__, encoding="utf-8").read()
        self.assertIn('ap.add_argument("--deadline", type=float, default=300', src)


class TestUsageCounters(unittest.TestCase):
    def call(self, up, k=1):
        for _ in range(k):
            up.chat({"model": "m", "messages": [{"role": "user", "content": "hi"}]})

    def test_thinking_tokens_are_summed(self):
        up = upstream(FakeClient([], out=50, details=types.SimpleNamespace(thinking_tokens=30)), deadline=5)
        self.call(up, 2)
        self.assertEqual(up.usage["out"], 100)
        self.assertEqual(up.usage["thinking_tokens"], 60)

    def test_thinking_tokens_from_a_dict(self):
        up = upstream(FakeClient([], out=50, details={"thinking_tokens": 7}), deadline=5)
        self.call(up)
        self.assertEqual(up.usage["thinking_tokens"], 7)
        self.assertEqual(up.usage["reasoning_calls"], 1)

    def test_no_details_counts_zero(self):
        up = upstream(FakeClient([], out=50), deadline=5)
        self.call(up)
        self.assertEqual(up.usage["thinking_tokens"], 0)
        self.assertEqual(up.usage["reasoning_calls"], 0)

    def test_over_warn_is_counted_and_reply_kept(self):
        up = upstream(FakeClient([], out=9000), deadline=5, warn_tokens=8000)
        text, _, out, _, _ = up.chat({"model": "m", "messages": []})
        self.assertEqual((text, out), ("ok", 9000))
        self.assertEqual(up.usage["over_warn"], 1)

    def test_warn_off_counts_nothing(self):
        up = upstream(FakeClient([], out=9000), deadline=5, warn_tokens=0)
        self.call(up)
        self.assertEqual(up.usage["over_warn"], 0)


if __name__ == "__main__":
    unittest.main()
