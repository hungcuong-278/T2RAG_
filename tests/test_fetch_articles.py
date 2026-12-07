"""fetch_articles.Api: waits as long as Wikipedia asks on HTTP 429 (no network used)."""
import os
import sys
import unittest
from unittest import mock

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data_vi"))

import fetch_articles as fa  # noqa: E402


class FakeResponse:
    def __init__(self, status, data=None, headers=None):
        self.status_code, self._data, self.headers = status, data or {}, headers or {}

    def json(self):
        return self._data


class TestApi(unittest.TestCase):
    def test_retry_after_is_honoured(self):
        api = fa.Api(sleep=0)
        replies = [FakeResponse(429, headers={"Retry-After": "120"}), FakeResponse(429),
                   FakeResponse(200, {"query": {"pages": []}})]
        waits = []
        with mock.patch.object(api.session, "get", side_effect=replies), \
                mock.patch.object(fa.time, "sleep", side_effect=waits.append):
            data = api.get({"titles": "Nhà Mạc"})
        self.assertEqual(data, {"query": {"pages": []}})
        self.assertEqual(waits[:2], [120, 30])   # server's Retry-After, then normal backoff (15 * 2)
        self.assertEqual(api.calls, 3)

    def test_user_agent_has_contact(self):
        self.assertIn("https://github.com/", fa.USER_AGENT)


if __name__ == "__main__":
    unittest.main()
