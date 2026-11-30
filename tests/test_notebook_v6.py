"""Checks on the generated Colab notebook v6 (no Colab, no network)."""
import json
import os
import subprocess
import sys
import tempfile
import unittest

REPO = os.getcwd()


def build(tmp):
    out = os.path.join(tmp, "nb.ipynb")
    subprocess.run([sys.executable, os.path.join(REPO, "build_notebook_v6.py"), out], check=True,
                   capture_output=True, cwd=REPO)
    return json.load(open(out, encoding="utf-8"))


class TestGatewayCell(unittest.TestCase):
    def setUp(self):
        with tempfile.TemporaryDirectory() as tmp:
            nb = build(tmp)
        cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
        self.cell = next(c for c in cells if "data_vi/gw_proxy.py" in c and "Popen" in c)

    def test_old_proxy_is_stopped_first(self):
        # a proxy left from a gateway outage keeps port 4000 and answers 502 to every call
        self.assertLess(self.cell.index("pkill"), self.cell.index("Popen"))

    def test_kernel_interpreter_and_fresh_log(self):
        self.assertIn("[sys.executable, 'data_vi/gw_proxy.py'", self.cell)
        self.assertIn("open(GW_LOG, 'w')", self.cell)

    def test_waits_for_the_new_proxy(self):
        self.assertIn("'listening' in open(GW_LOG).read()", self.cell)
        self.assertIn("'--deadline', '300'", self.cell)


if __name__ == "__main__":
    unittest.main()
