"""Colab: OpenIE for the passages appended in vnhistory_ext_corpus.json (c0896 on), via the gateway.

Use in a Colab cell (the repo is cloned to /content/ext first):
    !git clone -q -b data/vnhistory-ext https://github.com/hungcuong-278/T2RAG_.git /content/ext
    %run /content/ext/tools/colab_openie_ext.py

Runs inside the notebook kernel (Drive mount and Colab Secrets work only there).
The OpenIE cache lives on Drive (MyDrive/T2RAG_outputs/openie_ext_cache), so a new session
continues where the last one stopped and a finished chunk is never paid for twice.
Output: MyDrive/T2RAG_outputs/openie_ext/openie_ext_results_ner.json (frozen records + new ones).
"""
import os
import subprocess
import sys

from google.colab import drive, userdata

REPO = "/content/ext"
DRIVE_OUT = "/content/drive/MyDrive/T2RAG_outputs"
CACHE = os.path.join(DRIVE_OUT, "openie_ext_cache")
OUT = os.path.join(DRIVE_OUT, "openie_ext", "openie_ext_results_ner.json")
COMMON = ["--corpus", "reproduce/dataset/vnhistory_ext_corpus.json", "--meta", "none", "--thinking", "off"]

drive.mount("/content/drive")
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "anthropic"], check=True)
os.makedirs(CACHE, exist_ok=True)
link = os.path.join(REPO, "data_vi", "cache")
if not os.path.islink(link):
    subprocess.run(["rm", "-rf", link], check=True)
    os.symlink(CACHE, link)

env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONUTF8="1")
for name in ["GWAI_API_KEY", "GWAI_API_KEY_2", "GWAI_API_KEY_3", "GWAI_API_KEY_4"]:
    try:
        env[name] = userdata.get(name)  # never printed
    except Exception:
        pass
if not any(n.startswith("GWAI_API_KEY") for n in env):
    raise SystemExit("No GWAI_API_KEY secret: add it in Colab Secrets and allow notebook access.")


def run(args):
    """Run openie_vi.py and stream its output line by line; return the exit code."""
    proc = subprocess.Popen([sys.executable, "-u", "data_vi/openie_vi.py"] + args, cwd=REPO, env=env,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    for line in proc.stdout:
        print(line, end="", flush=True)
    return proc.wait()


code = run(["run", "--from_index", "896", "--workers", "4", "--min_interval", "1.0"] + COMMON)
print(f"===== OpenIE run exit {code}", flush=True)
if code == 0:
    code = run(["build", "--base_openie", "data_vi/release/openie_results_ner.json", "--out", OUT] + COMMON)
    print(f"===== OpenIE build exit {code} -> {OUT}", flush=True)
