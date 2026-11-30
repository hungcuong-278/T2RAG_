"""Build reproduce/dataset/vnhistory_hard.json from the reviewed hard drafts (hard_selected.jsonl).

Same MuSiQue-style record as vnhistory.json, plus `hard_types` and, on a step, `bridge_alias`.
The hard set shares the frozen vnhistory corpus (896 passages, chunk cNNNN = corpus[NNNN]),
so it is run with `run_colab.py --dataset vnhistory_hard --corpus_from vnhistory`.

    python data_vi/build_hard_dataset.py --drafts hard_selected.jsonl
"""
import argparse
import collections
import hashlib
import json
import os
import sys
import unicodedata

CORPUS = "reproduce/dataset/vnhistory_corpus.json"
BASE = "reproduce/dataset/vnhistory.json"
OUT = "reproduce/dataset/vnhistory_hard.json"
CORPUS_MD5 = "323a1f751b94db33823dd482579628e5"
BASE_MD5 = "1c08823261d204eb1fbdf5334bee88c4"


def low(text):
    return unicodedata.normalize("NFC", text).lower()


def md5(path):
    return hashlib.md5(open(path, "rb").read()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--drafts", required=True, help="hard_selected.jsonl (one reviewed draft per line)")
    ap.add_argument("--out", default=OUT)
    args = ap.parse_args()

    for path, want in ((CORPUS, CORPUS_MD5), (BASE, BASE_MD5)):
        if md5(path) != want:
            sys.exit(f"STOP: {path} is not the frozen file (md5 {md5(path)}, expected {want})")
    corpus = json.load(open(CORPUS, encoding="utf-8"))
    base = json.load(open(BASE, encoding="utf-8"))
    drafts = [json.loads(line) for line in open(args.drafts, encoding="utf-8") if line.strip()]

    # Final passages of the 116 test questions must not be reused (K11).
    by_text = {d["title"] + "\n" + d["text"]: f"c{i:04d}" for i, d in enumerate(corpus)}
    test_final = set()
    for s in base:
        if s["split"] == "test":
            last = s["paragraphs"][s["question_decomposition"][-1]["paragraph_support_idx"]]
            test_final.add(by_text[last["title"] + "\n" + last["paragraph_text"]])

    errors, samples, seen = [], [], set()
    for d in drafts:
        did = d["draft_id"]
        chunks = [s["chunk"] for s in d["steps"]]
        if d.get("status") != "ok":
            errors.append(f"{did}: status {d.get('status')!r}")
        if did in seen:
            errors.append(f"{did}: duplicate draft_id")
        seen.add(did)
        if len(chunks) != d["hops"] or len(set(chunks)) != len(chunks):
            errors.append(f"{did}: steps do not match hops or repeat a passage")
        idx = []
        for c in chunks:
            i = int(c[1:]) if c[:1] == "c" and c[1:].isdigit() else -1
            if not 0 <= i < len(corpus):
                errors.append(f"{did}: unknown passage {c}")
            idx.append(i)
        if chunks[-1] in test_final:
            errors.append(f"{did}: final passage {chunks[-1]} is a test final")
        if min(idx) < 0:
            continue
        last_text = low(corpus[idx[-1]]["title"] + "\n" + corpus[idx[-1]]["text"])
        if not any(low(a) in last_text for a in [d["answer"]] + d.get("answer_aliases", [])):
            errors.append(f"{did}: answer not found verbatim in the final passage")
        if low(d["steps"][-1]["answer"]) != low(d["answer"]):
            errors.append(f"{did}: last step answer differs from the answer")

        aliases = []
        for a in d.get("answer_aliases", []):
            if a.strip() and low(a) != low(d["answer"]) and a not in aliases:
                aliases.append(a)
        decomposition = []
        for k, s in enumerate(d["steps"]):
            step = {"question": s["question"], "answer": s["answer"], "paragraph_support_idx": k}
            if s.get("bridge_alias"):
                step["bridge_alias"] = {"from": s["bridge_alias"]["from"], "to": s["bridge_alias"]["to"]}
            decomposition.append(step)
        samples.append({
            "id": f"{d['hops']}hop_{did}",
            "question": d["question"],
            "answer": d["answer"],
            "answer_aliases": aliases,
            "paragraphs": [{"idx": k, "title": corpus[i]["title"], "paragraph_text": corpus[i]["text"],
                            "is_supporting": True} for k, i in enumerate(idx)],
            "question_decomposition": decomposition,
            "split": "hard",
            "qtype": "chain",
            "hard_types": d["hard_types"],
            "draft_id": did,
        })

    if errors:
        sys.exit("STOP:\n  " + "\n  ".join(errors))
    # Stable order: by hops, then draft id.
    samples.sort(key=lambda s: (len(s["question_decomposition"]), s["draft_id"]))
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(samples, f, ensure_ascii=False, indent=1)
    hops = collections.Counter(len(s["question_decomposition"]) for s in samples)
    types = collections.Counter(t for s in samples for t in s["hard_types"])
    print(f"Wrote {args.out}: {len(samples)} questions ({hops[2]} two-hop, {hops[3]} three-hop), "
          f"md5 {md5(args.out)}")
    print("Hard types: " + ", ".join(f"{t} {n}" for t, n in sorted(types.items())))


if __name__ == "__main__":
    main()
