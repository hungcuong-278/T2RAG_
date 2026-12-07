"""Colab: run the 6 methods on vnhistory_hard (56 questions) with another gateway model, in one session.

Use in a Colab cell with a GPU runtime (T4):
    !rm -rf /content/runner && git clone -q -b exp/model-hydrogen https://github.com/hungcuong-278/T2RAG_.git /content/runner
    %run /content/runner/tools/colab_run_model.py

Settings come from environment variables (defaults in brackets):
    RUN_MODEL [gemini-4-hydrogen], RUN_TAG [hard56_hy1], RUN_CACHE [hy1],
    PRICE_IN / PRICE_OUT [1.0 / 5.0 USD per 1M tokens], BUDGET [15 USD: stop before a new batch above it],
    RUN_METHODS [the six below; or a comma list of trag, plus, plus_g, plus_s5, standard, hippo, nor],
    RUN_EXTRA [extra run_colab.py flags for every method, e.g. "--answer_format short"],
    RUN_COMPARE [hard56_h1 on gemini-3.8-flash; or "<model>:<tag>" of the run to compare with]
Every batch is backed up to MyDrive/T2RAG_outputs, so running the cell again skips finished batches.
At the end it prints EM per method next to the gemini-3.8-flash run (tag hard56_h1), if that run is on Drive.
"""
import collections
import json
import os
import re
import subprocess
import sys
import time

from google.colab import drive, userdata

MODEL = os.environ.get("RUN_MODEL", "gemini-4-hydrogen")
TAG = os.environ.get("RUN_TAG", "hard56_hy1")
CACHE = os.environ.get("RUN_CACHE", "hy1")
PRICE_IN = float(os.environ.get("PRICE_IN", "1.0"))
PRICE_OUT = float(os.environ.get("PRICE_OUT", "5.0"))
BUDGET = float(os.environ.get("BUDGET", "15"))
BRANCH = os.environ.get("TEAM_BRANCH", "exp/model-hydrogen")
DATASET, TOTAL = "vnhistory_hard", 56
EXTRA = f"--corpus_from vnhistory --cache_tag {CACHE} " + os.environ.get("RUN_EXTRA", "")
ALL = {"trag": ("trag", ""), "plus": ("trag_plus", "--fixes b,s1,s2,s3,s4"),
       "plus_g": ("trag_plus", "--fixes b,s1,s2,s3,s4,g"), "plus_s5": ("trag_plus", "--fixes b,s1,s2,s3,s4,s5"), "standard": ("standard", ""), "hippo": ("hippo", ""),
       "nor": ("nor", "")}
SIX = "trag,plus,plus_g,standard,hippo,nor"
PLAN = [ALL[k.strip()] for k in os.environ.get("RUN_METHODS", SIX).split(",") if k.strip()]
CMP_MODEL, CMP_TAG = os.environ.get("RUN_COMPARE", "gemini-3.8-flash:hard56_h1").split(":")
ROOT, DRIVE_OUT = "/content/T2RAG", "/content/drive/MyDrive/T2RAG_outputs"
LABEL = MODEL.replace("/", "-").replace(":", "-")


def now():  # Vietnam time (Colab runs in UTC)
    return time.strftime("%H:%M", time.gmtime(time.time() + 7 * 3600))


def sh(cmd, cwd=None, check=True, show=True):
    """Run a shell command, stream its output, return the exit code."""
    proc = subprocess.Popen(cmd, shell=True, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, bufsize=1)
    for line in proc.stdout:
        if show:
            print(line, end="", flush=True)
    code = proc.wait()
    if check and code:
        raise SystemExit(f"STOP: command failed ({code}): {cmd}")
    return code


def backup():
    sh(f"rsync -a {ROOT}/outputs/ {DRIVE_OUT}/", show=False)


def usage():
    try:
        u = json.loads(subprocess.check_output(["curl", "-s", "localhost:4000/v1/usage"]))
        return u, u.get("in", 0) / 1e6 * PRICE_IN + u.get("out", 0) / 1e6 * PRICE_OUT
    except Exception:
        return {}, None


# ---------------------------------------------------------------- setup
print(f"[{now()}] model {MODEL}, tag {TAG}, cache {CACHE}, budget ${BUDGET}", flush=True)
drive.mount("/content/drive")
import torch  # noqa: E402

if not torch.cuda.is_available():
    raise SystemExit("STOP: no GPU. Runtime -> Change runtime type -> T4 GPU, then run the cell again.")
sh(f"""set -e
cd /content
[ -d T2RAG ] || git clone -q https://github.com/Emory-Melody/T2RAG.git
rm -rf team && git clone -q --depth 1 -b {BRANCH} https://github.com/hungcuong-278/T2RAG_.git team
echo "team code: $(git -C team rev-parse --short HEAD) - $(git -C team log -1 --format=%s)"
pip install -q openai tenacity filelock python-igraph sentence-transformers anthropic
rsync -a --exclude .git --exclude README.md --exclude notebooks /content/team/ {ROOT}/
cd {ROOT} && python patch_t2rag.py > /dev/null && echo patched
mkdir -p {DRIVE_OUT} && rsync -a {DRIVE_OUT}/ outputs/
mkdir -p outputs/vnhistory_univ && cp data_vi/release/openie_results_ner.json outputs/vnhistory_univ/
md5sum reproduce/dataset/vnhistory_hard.json outputs/vnhistory_univ/openie_results_ner.json""")

env = dict(os.environ)
for name in ["GWAI_API_KEY", "GWAI_API_KEY_2", "GWAI_API_KEY_3", "GWAI_API_KEY_4"]:
    try:
        env[name] = userdata.get(name)  # never printed
    except Exception:
        pass
subprocess.run(["pkill", "-f", "data_vi/gw_proxy.py"])
time.sleep(2)
log = open("/content/gw_proxy.log", "w")
subprocess.Popen([sys.executable, "data_vi/gw_proxy.py", "--port", "4000", "--timeout", "180", "--deadline", "300"],
                 cwd=ROOT, env=env, start_new_session=True, stdout=log, stderr=subprocess.STDOUT)
for _ in range(30):
    time.sleep(1)
    if "listening" in open("/content/gw_proxy.log").read():
        break
print(open("/content/gw_proxy.log").read()[-300:], flush=True)

from openai import OpenAI  # noqa: E402

try:
    reply = OpenAI(api_key="local-proxy", base_url="http://localhost:4000/v1", max_retries=0).chat.completions.create(
        model=MODEL, temperature=0, messages=[{"role": "user", "content": "Ai lãnh đạo trận Bạch Đằng năm 1288? Trả lời một tên."}])
except Exception as e:  # e.g. 403 model_not_allowed: stop before any batch
    raise SystemExit(f"STOP: smoke test with {MODEL} failed: {str(e)[:300]}")
print(f"[{now()}] smoke test {MODEL} -> {reply.choices[0].message.content!r} | usage {usage()[0]}", flush=True)
os.environ["OPENAI_API_KEY"] = "local-proxy"
COMMON = f"--llm_name {MODEL} --llm_base_url http://localhost:4000/v1 --min_interval 0"
KEEP = re.compile(r"^\[\d+/\d+\]|WARNING|Traceback|Error|error:|=== Results|ExactMatch|EM_lenient|-hop|STOP")


# ---------------------------------------------------------------- batches
def run_batches(method, extra, size=10):
    fixes = extra.split("--fixes")[1].split()[0] if "--fixes" in extra else ""
    label = method + ("_fx-" + "-".join(sorted(f for f in fixes.split(",") if f)) if method == "trag_plus" else "")
    starts = list(range(0, TOTAL, size))
    files, times = [], []
    for k, s in enumerate(starts, 1):
        n = min(size, TOTAL - s)
        path = f"outputs/results/{DATASET}_{label}_{LABEL}" + (f"_from{s}" if s else "") + f"_{n}q_{TAG}.json"
        head = f"[{now()}] {label} batch {k}/{len(starts)} (q {s}..{s + n - 1})"
        if os.path.exists(os.path.join(ROOT, path)):
            print(head, "already done, skipped", flush=True)
        else:
            spent = usage()[1]
            if spent is not None and spent > BUDGET:
                raise SystemExit(f"STOP: ${spent:.2f} spent in this session > budget ${BUDGET}")
            print(head, "start", flush=True)
            t0, tail = time.time(), collections.deque(maxlen=30)
            proc = subprocess.Popen(f"python run_colab.py --dataset {DATASET} --method {method} --start {s} --limit {n} "
                                    f"--tag {TAG} {EXTRA} {extra} {COMMON}", shell=True, cwd=ROOT,
                                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
            for line in proc.stdout:
                tail.append(line)
                if KEEP.search(line):
                    print("    " + line.rstrip(), flush=True)
            proc.wait()
            backup()
            if not os.path.exists(os.path.join(ROOT, path)):
                print("".join(tail))
                raise SystemExit(f"STOP: batch {s}..{s + n - 1} did not finish ({path}); run the cell again.")
            times.append((time.time() - t0) / 60)
            em = json.load(open(os.path.join(ROOT, path)))["summary"].get("ExactMatch")
            left = len(starts) - k
            print(f"[{now()}] done {k}/{len(starts)} in {times[-1]:.1f} min | EM {em} | session cost "
                  f"${usage()[1] or 0:.2f} | {left} left ≈ {left * sum(times) / len(times):.0f} min", flush=True)
        files.append(path)
    out = f"outputs/results/{DATASET}_{label}_{LABEL}_{TAG}.json"
    sh(f"python merge_results.py {' '.join(files)} -o {out}", cwd=ROOT, show=False)
    backup()
    sm = json.load(open(os.path.join(ROOT, out)))["summary"]
    print(f"===== {label} DONE: EM {sm.get('ExactMatch')} | F1 {sm.get('F1')} | by hops "
          f"{ {h: v.get('em') for h, v in (sm.get('by_hops') or {}).items()} }", flush=True)
    return label, out


results = [run_batches(m, x) for m, x in PLAN]

# ---------------------------------------------------------------- comparison with an earlier run
print(f"\n[{now()}] EM on {DATASET} ({TOTAL} q): {MODEL} {TAG} vs {CMP_MODEL} {CMP_TAG}")
for label, out in results:
    new = json.load(open(os.path.join(ROOT, out)))["summary"]
    old_path = os.path.join(ROOT, f"outputs/results/{DATASET}_{label}_{CMP_MODEL}_{CMP_TAG}.json")
    old = json.load(open(old_path))["summary"] if os.path.exists(old_path) else {}
    print(f"  {label:32s} new: {new.get('ExactMatch')}   earlier: {old.get('ExactMatch')}")
print(f"session usage: {usage()}")
