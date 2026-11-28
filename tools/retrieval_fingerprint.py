"""Retrieval fingerprint: does T2RAG+ retrieval give the same passages on another runtime?

No LLM call is made. The same retrieval calls as a T2RAG+ run are replayed and their results saved;
two fingerprints (e.g. T4 runtime A, T4 runtime B, CPU) are then compared.

    # 1) fingerprint (from the repo root, after the setup cells of the notebook)
    python tools/retrieval_fingerprint.py run --dataset vnhistory --dev 50 \
        --traces outputs/traces/<run with traces> --out outputs/retrieval_check/fp_t4a.json
    # 2) compare two fingerprints
    python tools/retrieval_fingerprint.py compare outputs/retrieval_check/fp_t4a.json outputs/retrieval_check/fp_cpu.json
    # 3) one runtime only: replay the calls of a run and compare with the passages its traces recorded
    python tools/retrieval_fingerprint.py check --dataset vnhistory --traces outputs/traces/<run> \
        --out outputs/retrieval_check/check_<run>.json

The environment part records the device, versions, the commit, and a fingerprint of the proposition
embeddings (MD5 of the matrix rounded to 5 decimals, its shape, and whether it was loaded from the
cache file or computed in this runtime): if the corpus is re-encoded on each runtime, drift can start
there and not only in the query embeddings.

Queries: the first --dev questions of the dataset (question only, no clue), plus every retrieval call
recorded in --traces (the traceable clues sent in each round, with the question), so the replay uses
the exact inputs of a real run. A query list can also be given with --queries (JSON list of strings,
or of {"query": ..., "clues": [...]}).
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import time

sys.path.insert(0, os.getcwd())


# ------------------------------------------------------------------ queries
def trace_dirs(spec):
    """'dir', 'dir1,dir2' or a glob ('outputs/traces/*_dev50_*new2'): the folders of a merged run's batches."""
    import glob
    out = []
    for part in [x.strip() for x in str(spec).split(",") if x.strip()]:
        out += sorted(d for d in glob.glob(part) if os.path.isdir(d)) or ([part] if os.path.isdir(part) else [])
    return list(dict.fromkeys(out))


def queries_from_traces(spec):
    """Every retrieval call of a T2RAG / T2RAG+ run: (question, traceable clues of that round)."""
    out = []
    files = [os.path.join(d, n) for d in trace_dirs(spec) for n in sorted(os.listdir(d)) if n.endswith("_results.json")]
    for path in files:
        name = os.path.basename(path)
        with open(path, encoding="utf-8") as f:
            trace = json.load(f)
        query = trace.get("query", "")
        for it in trace.get("iterations", []):
            step2 = it.get("step_2_retrieval_and_expansion") or {}
            if "input_traceable_clues" in step2 and "graph_fallback" not in it:
                # trace query_id restarts at query_0 in every batch folder: the folder makes the id unique
                out.append({"id": f"{os.path.basename(os.path.dirname(path))}/{name[:-len('_results.json')]}"
                                  f"#it{it.get('iteration')}",
                            "query": query, "clues": step2["input_traceable_clues"],
                            "recorded_ids": [str(p.get("passage_id")) for p in step2.get("retrieved_passages", [])]})
    return out


def load_queries(args):
    items = []
    if args.dev:
        with open(f"reproduce/dataset/{args.dataset}.json", encoding="utf-8") as f:
            samples = json.load(f)[:args.dev]
        items += [{"id": str(s.get("id", s.get("_id", i))), "query": s["question"], "clues": []}
                  for i, s in enumerate(samples)]
    if args.traces:
        items += queries_from_traces(args.traces)
    if args.queries:
        with open(args.queries, encoding="utf-8") as f:
            for i, q in enumerate(json.load(f)):
                q = {"query": q, "clues": []} if isinstance(q, str) else q
                items.append({"id": q.get("id", f"q{i}"), "query": q["query"], "clues": q.get("clues", [])})
    return items


# ------------------------------------------------------------------ fingerprint
def id_hash(ids):
    return hashlib.md5("\n".join(map(str, ids)).encode("utf-8")).hexdigest()[:12]


def fingerprint_entry(item, retrieval, digits=4):
    passages = retrieval.get("retrieved_passages", [])
    ids = [str(p.get("passage_id")) for p in passages]
    return {"id": item["id"], "query": item["query"][:200], "n_clues": len(item["clues"]),
            "ids": ids, "scores": [round(float(p.get("score", 0.0)), digits) for p in passages],
            "hash": id_hash(ids)}


def environment(args):
    env = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "embedding": args.embedding_name, "fixes": args.fixes,
           "qa_top_k": args.qa_top_k}
    try:
        # on Colab the team code is copied into a clone of the original repo: report the team commit
        team = os.environ.get("TEAM_DIR", "/content/team")
        repo = team if os.path.isdir(os.path.join(team, ".git")) else "."
        env["commit"] = subprocess.check_output(["git", "-C", repo, "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        env["commit"] = None
    try:
        import torch
        env["torch"] = torch.__version__
        env["device"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    except Exception:
        env["torch"], env["device"] = None, "unknown"
    try:
        import sentence_transformers
        env["sentence_transformers"] = sentence_transformers.__version__
    except Exception:
        env["sentence_transformers"] = None
    return env


def embedding_fingerprint(rag, built_after):
    """MD5 / shape of the proposition embeddings and whether this runtime computed them."""
    import numpy as np
    out = {"emb_md5": None, "emb_shape": None, "emb_source": None}
    emb = getattr(rag, "proposition_embeddings", None)
    if emb is None or len(emb) == 0:
        return out
    arr = np.round(np.asarray(emb, dtype=np.float64), 5).astype(np.float32)
    out["emb_md5"] = hashlib.md5(np.ascontiguousarray(arr).tobytes()).hexdigest()
    out["emb_shape"] = list(arr.shape)
    path = os.path.join(getattr(rag, "embedding_dir", "") or "", "proposition_embeddings.pkl")
    if os.path.exists(path):
        out["emb_source"] = "computed in this runtime" if os.path.getmtime(path) >= built_after else "cache file"
    else:
        out["emb_source"] = "computed, not cached"
    return out


def build_rag(args):
    """A TRAGPlus set up like run_colab.py (same corpus, OpenIE and embedding caches); no LLM call."""
    os.environ.setdefault("OPENAI_API_KEY", "unused")
    lang = "vi" if args.dataset.startswith("vnhistory") else "en"
    os.environ["T2RAG_LANG"] = lang
    from src.utils.config_utils import BaseConfig
    from src.TRAG_plus import TRAGPlus
    with open(f"reproduce/dataset/{args.dataset}_corpus.json", encoding="utf-8") as f:
        corpus = json.load(f)
    docs = [f"{d['title']}\n{d['text']}" for d in corpus]
    config = BaseConfig(save_dir=f"outputs/{args.dataset}_trag_plus", llm_base_url="http://localhost:9/v1",
                        llm_name="unused", dataset=f"{args.dataset}_univ", embedding_model_name=args.embedding_name,
                        force_index_from_scratch=False, force_openie_from_scratch=False, qa_top_k=args.qa_top_k,
                        embedding_batch_size=64, corpus_len=len(corpus), openie_mode="online")
    config.save_dir = f"outputs/{args.dataset}_trag_plus"
    config.exclude_llm_from_paths = True
    config.embedding_base_dir = f"outputs/{args.dataset}_univ"
    fixes = [f for f in args.fixes.split(",") if f]
    rag = TRAGPlus(global_config=config, fixes=fixes)
    rag.index(docs)
    return rag


def replay(args, items):
    built_after = time.time() - 1
    rag = build_rag(args)
    entries = []
    t0 = time.time()
    for item in items:
        e = fingerprint_entry(item, rag.retrieve_and_double_check(item["clues"], item["query"]))
        if "recorded_ids" in item:
            e["recorded_ids"] = item["recorded_ids"]
        entries.append(e)
    env = dict(environment(args), **embedding_fingerprint(rag, built_after))
    return {"env": env, "n": len(entries), "seconds": round(time.time() - t0, 1), "entries": entries}


def run(args):
    items = load_queries(args)
    if not items:
        raise SystemExit("No queries: give --dev, --traces or --queries.")
    out = replay(args, items)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(f"{out['n']} queries on {out['env']['device']} (embeddings {out['env'].get('emb_md5')}, "
          f"{out['env'].get('emb_source')}) -> {args.out}")


def check_against_traces(fp, show=10):
    """Replayed ids vs the ids recorded in the trace of the same round."""
    recorded = {"entries": [dict(e, ids=e["recorded_ids"]) for e in fp["entries"] if "recorded_ids" in e]}
    return compare(recorded, {"entries": [e for e in fp["entries"] if "recorded_ids" in e]}, show)


def check(args):
    if not args.traces:
        raise SystemExit("check needs --traces")
    items = queries_from_traces(args.traces)
    if not items:
        raise SystemExit(f"No retrieval call found in {args.traces}")
    out = replay(args, items)
    out["check"] = check_against_traces(out)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print_compare(out["check"], "trace", "replay")
    print(f"embeddings {out['env'].get('emb_md5')} {out['env'].get('emb_shape')} ({out['env'].get('emb_source')})")


# ------------------------------------------------------------------ compare
def compare(a, b, show=10):
    """Count queries with identical id lists, same ids in another order, and different passages."""
    for x in (a, b):
        ids = [e["id"] for e in x["entries"]]
        if len(ids) != len(set(ids)):
            raise SystemExit(f"Duplicate query ids in a fingerprint ({len(ids) - len(set(ids))}): "
                             "it was made by an older version, run it again")
    eb = {e["id"]: e for e in b["entries"]}
    same, order, diff, examples = 0, 0, 0, []
    common = [e for e in a["entries"] if e["id"] in eb]
    for e in common:
        f = eb[e["id"]]
        if e["ids"] == f["ids"]:
            same += 1
        elif sorted(e["ids"]) == sorted(f["ids"]):
            order += 1
        else:
            diff += 1
            if len(examples) < show:
                examples.append({"id": e["id"], "query": e["query"][:80],
                                 "only_a": [x for x in e["ids"] if x not in f["ids"]],
                                 "only_b": [x for x in f["ids"] if x not in e["ids"]]})
    max_score_diff = 0.0
    for e in common:
        f = eb[e["id"]]
        if e["ids"] == f["ids"]:
            for x, y in zip(e["scores"], f["scores"]):
                max_score_diff = max(max_score_diff, abs(x - y))
    return {"n_common": len(common), "only_in_a": len(a["entries"]) - len(common),
            "identical": same, "order_only": order, "different": diff,
            "max_score_diff_identical": round(max_score_diff, 6), "examples": examples}


def print_compare(res, name_a, name_b):
    print(f"{res['n_common']} common queries: identical {res['identical']}, same passages in another order "
          f"{res['order_only']}, different passages {res['different']}; "
          f"max score difference on identical lists {res['max_score_diff_identical']}")
    for ex in res["examples"]:
        print(f"  {ex['id']}: only {name_a} {ex['only_a']} | only {name_b} {ex['only_b']} | {ex['query']}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--dataset", default="vnhistory")
    r.add_argument("--dev", type=int, default=0, help="first N questions of the dataset")
    r.add_argument("--traces", default="", help="trace folder(s) of a run (comma list or glob): replay its retrieval calls")
    r.add_argument("--queries", default="", help="JSON list of query strings or {query, clues}")
    r.add_argument("--fixes", default="b,s1,s2,s3,s4", help="T2RAG+ fixes (retrieval uses b and s2)")
    r.add_argument("--qa_top_k", type=int, default=5)
    r.add_argument("--embedding_name", default="BAAI/bge-m3")
    r.add_argument("--out", required=True)
    k = sub.add_parser("check", help="replay the calls of --traces and compare with the recorded passages")
    for a in r._actions[1:]:
        if a.dest not in ("dev", "queries"):
            k._add_action(a)
    c = sub.add_parser("compare")
    c.add_argument("a")
    c.add_argument("b")
    args = ap.parse_args(argv)
    if args.cmd == "run":
        run(args)
        return 0
    if args.cmd == "check":
        check(args)
        return 0
    with open(args.a, encoding="utf-8") as f:
        a = json.load(f)
    with open(args.b, encoding="utf-8") as f:
        b = json.load(f)
    res = compare(a, b)
    for tag, x in (("A", a), ("B", b)):
        e = x["env"]
        print(f"{tag}: {e.get('device')} commit {e.get('commit')} embeddings {e.get('emb_md5')} ({e.get('emb_source')})")
    if a["env"].get("emb_md5") and a["env"].get("emb_md5") != b["env"].get("emb_md5"):
        print("NOTE: the proposition embeddings differ between A and B (corpus re-encoded)")
    print_compare(res, "A", "B")
    return 0


if __name__ == "__main__":
    sys.exit(main())
