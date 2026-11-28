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
    def __init__(self, delays, release=None):
        self.delays, self.release = list(delays), release
        self.messages = self

    def create(self, **kwargs):
        d = self.delays.pop(0) if self.delays else 0.0
        if d == "hang":
            self.release.wait(5)
        else:
            time.sleep(d)
        return types.SimpleNamespace(content=[types.SimpleNamespace(text="ok")], stop_reason="end_turn",
                                     usage=types.SimpleNamespace(input_tokens=1, output_tokens=1))


def upstream(client, deadline, workers=1, retries=0):
    up = gw_proxy.Upstream(["k"], 10, 5, retries, deadline=deadline, workers=workers)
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


if __name__ == "__main__":
    unittest.main()
