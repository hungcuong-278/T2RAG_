"""Automatic checks and review sheet for vnhistory_hard drafts (stage 4 of the data plan).

Run from the project root:
    python data_vi/check_hard.py data_vi/work/hard_drafts.jsonl                 # report
    python data_vi/check_hard.py data_vi/work/hard_drafts.jsonl --sheet out.csv # + review sheet

ERR (must be fixed before review):
  K3     a bridge answer (or its alias name) appears in the question
  K4     final answer longer than 6 syllables
  K5     a step answer does not appear verbatim in its passage (title included)
  K5b    bridge_alias: "to" missing from the next passage, "from" present in it, no valid source, or
         "to" already written in the previous passage (the alias bridge is not real)
  K6     hops != number of steps, or two steps share a passage
  K9     the final answer or an alias appears in the question
  K10    a hard type in hard_types does not hold (H1 needs a bridge_alias; H2 a look-alike bridge
         article; H3 a non-lead last passage; H4 low word overlap; H5 three articles; H6 a year bridge)
  K11    the last passage is the last passage of a test question, or the chain is already used
  last   final answer differs from the last step answer
WARN (for the reviewer):
  K12    syllable overlap >= 0.6 with a released question or an old draft
  K13    other passages that also contain the final answer (possible second answer or shortcut)
  K15    a 5-7 syllable window of the question puts the last passage first in BM25: the asked
         relation alone may lead to the answer without the earlier steps
  K14    a phrase of the question that is rare in the corpus (<= 3 passages) occurs in passage 2 or 3:
         the question may lead straight to a later passage and skip a step
"""
import argparse
import csv
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import find_chains  # noqa: E402
import find_hard_chains as fh  # noqa: E402

WORK = os.path.join("data_vi", "work")
H4_MAX_OVERLAP = 0.8  # 25th percentile of question / gold passage overlap in vnhistory v1.1
YEAR = re.compile(r"^\d{3,4}$")
K15_MARGIN = 1.3  # the last passage must beat the next one clearly


def syllables(text):
    return re.findall(r"\w+", fh.nfc(text).lower())


def overlap(question, passages):
    q = set(syllables(question))
    p = {w for t in passages for w in syllables(t)}
    return len(q & p) / max(1, len(q))


def jaccard(a, b):
    a, b = set(syllables(a)), set(syllables(b))
    return len(a & b) / max(1, len(a | b))


def ngrams(words, n_min=2, n_max=4):
    return {" ".join(words[i:i + n]) for n in range(n_min, n_max + 1) for i in range(len(words) - n + 1)}


def rare_cues(question, passage, ctx, max_df=3):
    """Phrases (2-4 syllables) of the question that occur in the passage and in at most max_df passages."""
    df = ctx.setdefault("_df", {})
    texts = ctx.setdefault("_texts", [" ".join(syllables(m["title"] + " " + m["text"])) for m in ctx["meta"]])
    p = " " + " ".join(syllables(passage)) + " "
    out = []
    for g in sorted(ngrams(syllables(question)), key=len, reverse=True):
        if " " + g + " " not in p or any(g in o for o in out):
            continue
        if g not in df:
            df[g] = sum(1 for t in texts if " " + g + " " in " " + t + " ")
        if df[g] <= max_df:
            out.append(g)
    return out


def bm25_ranker(meta):
    """BM25 over title + text of every passage; returns rank(query, short_id) (1 = best)."""
    import math
    from collections import Counter
    docs = [syllables(m["title"] + " " + m["text"]) for m in meta]
    n, avg = len(docs), sum(map(len, docs)) / max(1, len(docs))
    df = Counter(w for d in docs for w in set(d))
    tf = [Counter(d) for d in docs]
    ids = [m["short_id"] for m in meta]

    def rank(query, sid):
        q = syllables(query)
        scores = []
        for d, L in zip(tf, map(len, docs)):
            sc = 0.0
            for w in q:
                if w in d:
                    idf = math.log(1 + (n - df[w] + 0.5) / (df[w] + 0.5))
                    sc += idf * d[w] * 2.2 / (d[w] + 1.2 * (0.25 + 0.75 * L / avg))
            scores.append(sc)
        target = scores[ids.index(sid)]
        others = sorted((x for i, x in enumerate(scores) if ids[i] != sid), reverse=True)
        margin = target / others[0] if others and others[0] > 0 else float("inf")
        return 1 + sum(1 for x in scores if x > target), margin
    return rank


def same_entity(a, b, aliases):
    """True when both names belong to one article of aliases.json (title, title without "(...)", aliases)."""
    norm = lambda x: fh.nfc(x).lower()
    for title, al in aliases.items():
        names = {norm(n) for n in [title, re.sub(r"\s*\(.*\)$", "", title)] + al}
        if norm(a) in names and norm(b) in names:
            return True
    return False


def check(draft, ctx):
    by_id, aliases, look, forbidden = ctx["by_id"], ctx["aliases"], ctx["look"], ctx["forbidden"]
    errs, warns = [], []
    steps = draft["steps"]
    chunks = [s["chunk"] for s in steps]
    if draft["hops"] != len(steps) or len(set(chunks)) != len(chunks):
        errs.append("K6")
    if any(c not in by_id for c in chunks):
        return ["chunk"], warns
    texts = [by_id[c]["title"] + "\n" + by_id[c]["text"] for c in chunks]
    q = draft["question"]
    for i, (s, t) in enumerate(zip(steps, texts), 1):
        if not fh.contains(t, s["answer"]):
            errs.append(f"K5-step{i}")
        b = s.get("bridge_alias")
        if b:
            src = b.get("source", "")
            src_ok = (src == "aliases.json" and same_entity(b["from"], b["to"], aliases)) or (
                src in by_id and fh.contains(by_id[src]["text"], b["from"]) and fh.contains(by_id[src]["text"], b["to"]))
            prev = texts[i - 2] if i >= 2 else ""
            if not fh.contains(t, b["to"]) or fh.contains(t, b["from"]) or not src_ok:
                errs.append(f"K5b-step{i}")
            elif prev and fh.contains(prev, b["to"]):
                errs.append(f"K5b-step{i}-prev")  # the previous passage already gives the new name
    for i, s in enumerate(steps[:-1], 1):
        names = [s["answer"]] + [x["bridge_alias"]["to"] for x in steps[i:i + 1] if x.get("bridge_alias")]
        if any(fh.contains(q, n) for n in names):
            errs.append(f"K3-step{i}")
    if fh.nfc(steps[-1]["answer"]).lower() != fh.nfc(draft["answer"]).lower():
        errs.append("last")
    if any(fh.contains(q, a) for a in [draft["answer"]] + draft["answer_aliases"]):
        errs.append("K9")
    if len(syllables(draft["answer"])) > 6:
        errs.append("K4")
    # K10: each claimed hard type must hold
    types = set(draft.get("hard_types", []))
    last = by_id[chunks[-1]]
    bridge_titles = [by_id[c]["title"] for c in chunks[1:]]
    holds = {
        "H1": any(s.get("bridge_alias") for s in steps[1:]),
        "H2": any(look.get(t) for t in bridge_titles) or any(look.get(fh.nfc(s["answer"])) for s in steps[:-1]),
        "H3": last["section"] != "(lead)",
        "H4": overlap(q, texts) <= H4_MAX_OVERLAP,
        "H5": len({by_id[c]["title"] for c in chunks}) == 3,
        "H6": any(YEAR.match(s["answer"].strip()) for s in steps[:-1]),
    }
    for t in sorted(types):
        if not holds.get(t, False):
            errs.append(f"K10-{t}")
    if not types:
        errs.append("K10-none")
    # K11: leakage into the test split and reuse of an old chain
    if chunks[-1] in set(forbidden.get("test_final", [])):
        errs.append("K11-test_final")
    if ">".join(chunks) in set(forbidden.get("chains", [])):
        errs.append("K11-chain")
    # K12: near-duplicate of an old question or draft
    best = max(((jaccard(q, o), oid) for oid, o in ctx["old_questions"]), default=(0, ""))
    if best[0] >= 0.6:
        warns.append(f"K12~{best[1]}({best[0]:.2f})")
    # K14: a phrase of the question that is rare in the corpus and sits in passage 2 or 3
    for i, c in enumerate(chunks[1:], 2):
        cues = rare_cues(q, texts[i - 1], ctx)
        if cues:
            warns.append(f"K14-step{i}:" + "|".join(cues[:3]))
    # K15: some 5-7 syllable window of the question puts the last passage first in BM25
    rank = ctx.setdefault("_rank", bm25_ranker(ctx["meta"]))
    w = syllables(q)
    hits = []
    for n in (5, 6, 7):
        for i in range(max(1, len(w) - n + 1)):
            g = " ".join(w[i:i + n])
            r, margin = rank(g, chunks[-1])
            if r == 1 and margin >= K15_MARGIN:
                hits.append((margin, g))
    if hits:
        m, g = max(hits)
        warns.append(f"K15:'{g}' puts the last passage first ({m:.1f}x the next passage)")
    # K13: other passages with the final answer
    others = [m["short_id"] for m in ctx["meta"] if m["short_id"] not in chunks
              and any(fh.contains(m["title"] + "\n" + m["text"], a) for a in [draft["answer"]] + draft["answer_aliases"])]
    if others:
        warns.append("K13:" + ",".join(others[:8]) + ("…" if len(others) > 8 else ""))
    return errs, warns, holds


def load_ctx():
    meta, aliases = find_chains.load()
    titles = sorted({m["title"] for m in meta})
    forbidden = json.load(open(os.path.join(WORK, "hard_forbidden.json"), encoding="utf-8"))
    old = []
    path = os.path.join("reproduce", "dataset", "vnhistory.json")
    for q in json.load(open(path, encoding="utf-8")):
        old.append((q["id"], q["question"]))
    drafts_path = os.path.join(WORK, "questions_draft.jsonl")
    if os.path.exists(drafts_path):
        for line in open(drafts_path, encoding="utf-8"):
            if line.strip():
                d = json.loads(line)
                old.append((d.get("id", d.get("draft_id", "?")), d["question"]))
    return {"meta": meta, "by_id": {m["short_id"]: m for m in meta}, "aliases": aliases,
            "look": fh.lookalikes(titles), "forbidden": forbidden, "old_questions": old}


def write_sheet(path, drafts, results, by_id):
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["draft_id", "hops", "hard_types", "question", "answer", "answer_aliases", "steps",
                    "passages", "auto_errors", "warnings", "note",
                    "status (ok/sua/loai)", "reason (K1-K13)", "one meaning? (y/n)", "shortcut? (y/n)",
                    "hard types right? (y/n)", "reviewer", "comment"])
        for d in drafts:
            errs, warns, _ = results[d["draft_id"]]
            steps = " | ".join(f"{i}. [{s['chunk']}] {s['question']} -> {s['answer']}"
                               + (f" (tên khác: {s['bridge_alias']['from']} = {s['bridge_alias']['to']})"
                                  if s.get("bridge_alias") else "")
                               for i, s in enumerate(d["steps"], 1))
            passages = "\n\n".join(f"[{s['chunk']}] {by_id[s['chunk']]['title']} / {by_id[s['chunk']]['section']}\n"
                                   + (mark_spans(by_id[s["chunk"]]["text"], s["evidence"]) if s.get("evidence")
                                      else mark(by_id[s["chunk"]]["text"], s["answer"], s["question"]))
                                   for s in d["steps"])
            w.writerow([d["draft_id"], d["hops"], ",".join(d["hard_types"]), d["question"], d["answer"],
                        "; ".join(d["answer_aliases"]), steps, passages, " ".join(errs), " ".join(warns),
                        d.get("note", ""), "", "", "", "", "", "", ""])


def sentences(text):
    """Split on . ! ? … but not inside "(? - 1259)" or before a lower-case word."""
    parts, out = re.split(r"(?<=[.!?…])\s+", text), []
    for p in parts:
        if out and (not p[:1].isupper() or out[-1].endswith("(?")):
            out[-1] += " " + p
        else:
            out.append(p)
    return out


def mark_spans(text, spans):
    """Mark hand-picked evidence spans (exact substrings, given in a step's "evidence" list)."""
    for sp in spans:
        if sp in text:
            text = text.replace(sp, f">>> {sp} <<<", 1)
    return text


def mark(text, answer, question=""):
    """Put the sentence holding the step answer, and closest to the step question, between >>> and <<<."""
    short = " ".join(answer.split()[-2:])  # a name is often written without its family name ("Đăng Dung")
    sents = [x for x in sentences(text) if fh.contains(x, answer) or fh.contains(x, short)]
    if not sents:
        return text
    q = set(syllables(question))
    best = max(sents, key=lambda x: len(q & set(syllables(x))))
    # The fact may continue in the next sentence ("He opened a school ... like X"): extend when that sentence adds question words.
    alls = sentences(text)
    i = alls.index(best)
    end = i
    for j in range(i + 1, min(i + 3, len(alls))):  # look at most two sentences ahead
        if len((q & set(syllables(alls[j]))) - set(syllables(best))) >= 2:
            end = j
    if end > i:
        start = text.find(best)
        span = text[start:text.find(alls[end], start) + len(alls[end])]
        return text.replace(span, f">>> {span} <<<", 1)
    return text.replace(best, f">>> {best} <<<", 1)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("drafts")
    ap.add_argument("--sheet", default="")
    args = ap.parse_args(argv)
    drafts = [json.loads(l) for l in open(args.drafts, encoding="utf-8") if l.strip()]
    drafts = [d for d in drafts if d.get("status") != "loai"]  # rejected drafts stay in the file, unchecked
    ctx = load_ctx()
    results, n_err = {}, 0
    for d in drafts:
        r = check(d, ctx)
        if len(r) == 2:  # unknown chunk
            r = (r[0], r[1], {})
        results[d["draft_id"]] = r
        errs, warns, _ = r
        n_err += bool(errs)
        print(f"{d['draft_id']} {'ERR ' + ' '.join(errs) if errs else 'ok'}" + (f"   WARN {' '.join(warns)}" if warns else ""))
    print(f"\n{len(drafts)} drafts, {n_err} with errors")
    if args.sheet:
        write_sheet(args.sheet, drafts, results, ctx["by_id"])
        print("review sheet ->", args.sheet)
    return 1 if n_err else 0


if __name__ == "__main__":
    sys.exit(main())
