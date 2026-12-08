"""Colab: OpenIE for the passages appended in vnhistory_ext_corpus.json (c0896 on), via the gateway.

Use in a Colab cell (the repo is cloned to /content/ext first):
    !git clone -q -b data/vnhistory-ext https://github.com/hungcuong-278/T2RAG_.git /content/ext
    %run /content/ext/tools/colab_openie_ext.py

Runs inside the notebook kernel (Drive mount and Colab Secrets work only there).
The OpenIE cache lives on Drive (MyDrive/T2RAG_outputs/openie_ext_cache), so a new session
continues where the last one stopped and a finished chunk is never paid for twice.
Output: MyDrive/T2RAG_outputs/openie_ext/openie_ext_results_ner_<model>.json (frozen records + new ones).
The model is OPENIE_MODEL (default gemini-4-hydrogen: gemini-3.8-flash, which made the frozen 896, is gone);
PRICE_IN / PRICE_OUT (USD per 1M tokens) and KEY_BUDGET (USD per key) follow it.
OPENIE_THINKING: off (default) or low. OPENIE_IDS="c0896 c0897 ...": only these chunks, no build (a trial).
"""
import os
import subprocess
import sys

from google.colab import drive, userdata

REPO = "/content/ext"
DRIVE_OUT = "/content/drive/MyDrive/T2RAG_outputs"
CACHE = os.path.join(DRIVE_OUT, "openie_ext_cache")
MODEL = os.environ.get("OPENIE_MODEL", "gemini-4-hydrogen")
OUT = os.path.join(DRIVE_OUT, "openie_ext", f"openie_ext_results_ner_{MODEL}.json")
THINKING = os.environ.get("OPENIE_THINKING", "off")
IDS = os.environ.get("OPENIE_IDS", "").split()
COMMON = ["--corpus", "reproduce/dataset/vnhistory_ext_corpus.json", "--meta", "none", "--thinking", THINKING,
          "--model", MODEL]
PRICES = ["--price_in", os.environ.get("PRICE_IN", "1.0"), "--price_out", os.environ.get("PRICE_OUT", "5.0"),
          "--key_budget", os.environ.get("KEY_BUDGET", "30")]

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


print(f"OpenIE model {MODEL}, thinking {THINKING}" + (f", trial on {len(IDS)} chunks" if IDS else ""), flush=True)
select = ["--ids"] + IDS if IDS else ["--from_index", "896"]
code = run(["run"] + select + ["--workers", "4", "--min_interval", "1.0"] + COMMON + PRICES)
print(f"===== OpenIE run exit {code}", flush=True)
if code == 0 and not IDS:
    code = run(["build", "--base_openie", "data_vi/release/openie_results_ner.json", "--out", OUT] + COMMON)
    print(f"===== OpenIE build exit {code} -> {OUT}", flush=True)
