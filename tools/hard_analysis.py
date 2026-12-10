"""Error analysis of several runs on vnhistory_hard (GD7): labels, hard types, first broken hop.

    python tools/hard_analysis.py --questions reproduce/dataset/vnhistory_hard.json \
        --run trag=A.json --run plus=B.json --run standard=C.json --run nor=D.json ... \
        --base trag --new plus --out outputs/errors/hard_analysis.md

Correct = EM 1 (the table metric). Labels come from error_analysis.py (traces needed for trag /
trag_plus). For each question where --base and --new differ, and each --new error, the first
broken hop is found from the decomposition: the gold passage of hop i never retrieved -> missing
passage at hop i; retrieved but the answer of hop i is not in the final clues -> wrong reasoning
at hop i; all hops fine -> final answer. Fix signals of T2RAG+ come from the run record.
"""
import argparse
import json
import os
import sys
from collections import Counter, OrderedDict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import error_analysis as ea  # noqa: E402

HARD_TYPES = OrderedDict([("H1", "alias"), ("H2", "look-alike entity"), ("H3", "answer outside the lead"),
                          ("H5", "three articles"), ("H6", "bridge through a year")])


def load_questions(path):
    with open(path, encoding="utf-8") as f:
        return {q["id"]: q for q in json.load(f)}


def hop_chain(q):
    """[(gold passage text, intermediate answer)] in hop order."""
    paras = q.get("paragraphs", [])
    out = []
    for d in q.get("question_decomposition", []):
        p = paras[d["paragraph_support_idx"]] if d.get("paragraph_support_idx") is not None else None
        body = (p.get("paragraph_text", p.get("text")) if p else None)
        out.append(((p["title"] + "\n" + body) if p and body is not None else None, d.get("answer", "")))
    return out


def retrieved_by_round(trace):
    rounds = []
    for it in (trace or {}).get("iterations", []):
        r = (it.get("step_2_retrieval_and_expansion") or {}).get("retrieved_passages") or []
        rounds.append([p.get("text") for p in r if p.get("text")])
    return rounds


def first_break(q, trace):
    """(kind, hop number 1-based, round where the gold passage first came, or None)."""
    if trace is None:
        return ("no trace", None, None)
    rounds = retrieved_by_round(trace)
    fin = trace.get("final_results") or {}
    text = ea.clue_text(fin.get("all_final_clues") or []) + "\n" + str(fin.get("final_evidence") or "")
    chain = hop_chain(q)
    for i, (gold, ans) in enumerate(chain, 1):
        seen = next((k for k, r in enumerate(rounds, 1) if gold and gold in r), None)
        if gold and seen is None:
            return ("missing passage", i, None)
        if i < len(chain) and ans and not ea.contains(text, ans):
            return ("wrong reasoning", i, seen)
    return ("final answer", len(chain), None)


def label_rows(path, questions_path):
    s, rows, n_trace, tdir = ea.label_run(path, questions_path, None, [], 0.5)
    with open(path, encoding="utf-8") as f:
        recs = {r["qid"]: r for r in json.load(f)["records"]}
    out = {}
    for r in rows:
        rec = recs[r["qid"]]
        d = rec.get("trace_dir") if rec.get("trace_dir") and os.path.isdir(rec["trace_dir"]) else tdir
        trace = ea.load_trace(d, rec) if d and os.path.isdir(d) else None
        out[r["qid"]] = dict(r, rec=rec, trace=trace)
    return s, out, n_trace


def em_label(r):
    if r["em"] >= 1:
        return "dung"
    return "gan_dung" if r["label"] == "dung" else r["label"]


LABEL_VI = dict(ea.LABEL_VI, gan_dung="Gần đúng (EM 0, F1 ≥ 0,5)")


def pct(a, b):
    return f"{100 * a / b:.1f}" if b else "–"


def report(runs, qs, base, new):
    names = list(runs)
    md = ["# Phân tích lỗi GĐ7 (vnhistory_hard)\n"]
    md.append("| Phương pháp | EM | số câu | có trace |\n|---|---|---|---|")
    for n in names:
        rows = runs[n]["rows"]
        md.append(f"| {n} | {pct(sum(r['em'] >= 1 for r in rows.values()), len(rows))} | {len(rows)} "
                  f"| {runs[n]['n_trace']} |")

    traced = [n for n in names if runs[n]["n_trace"]]  # labels need the trace of every wrong answer
    md.append("\n## Nhãn lỗi × phương pháp (số câu, EM = 0; chỉ các lượt có trace)\n")
    md.append("| Nhãn | " + " | ".join(traced) + " |\n|---|" + "---|" * len(traced))
    for lab in ["gan_dung"] + ea.LABELS:
        cells = [sum(em_label(r) == lab for r in runs[n]["rows"].values()) for n in traced]
        if any(cells):
            md.append(f"| {LABEL_VI[lab]} | " + " | ".join(map(str, cells)) + " |")
    cells = [sum(r["em"] < 1 and r.get("format_error") for r in runs[n]["rows"].values()) for n in traced]
    md.append("| (cột phụ) lỗi định dạng | " + " | ".join(map(str, cells)) + " |")

    md.append("\n## Kiểu khó × phương pháp (EM %, số câu trong ngoặc)\n")
    md.append("| Kiểu | n | " + " | ".join(names) + " |\n|---|---|" + "---|" * len(names))
    for t, desc in HARD_TYPES.items():
        ids = [i for i, q in qs.items() if t in q.get("hard_types", [])]
        cells = []
        for n in names:
            rows = runs[n]["rows"]
            k = sum(rows[i]["em"] >= 1 for i in ids if i in rows)
            cells.append(f"{pct(k, len(ids))} ({k})")
        md.append(f"| {t} {desc} | {len(ids)} | " + " | ".join(cells) + " |")

    if base in runs and new in runs:
        b, w = runs[base]["rows"], runs[new]["rows"]
        diff = [i for i in qs if i in b and i in w and (b[i]["em"] >= 1) != (w[i]["em"] >= 1)]
        errs = [i for i in qs if i in w and w[i]["em"] < 1 and i not in diff]
        won = sum(w[i]["em"] >= 1 for i in diff)
        md.append(f"\n## Từng câu: {len(diff)} câu {base} và {new} khác nhau "
                  f"({new} đúng {won}, {base} đúng {len(diff) - won}), cộng {len(errs)} câu {new} sai còn lại\n")
        md.append(f"| Câu | Kiểu | {base}: EM / chỗ hỏng đầu tiên | {new}: EM / chỗ hỏng đầu tiên | "
                  f"đoạn vàng tìm được {base} → {new} | dấu hiệu của {new} | {new} trả lời |\n|---|---|---|---|---|---|---|")
        for i in diff + errs:
            cols = []
            for n in (base, new):
                r = runs[n]["rows"][i]
                if r["em"] >= 1:
                    cols.append("1 / –")
                    continue
                kind, hop, seen = first_break(qs[i], r["trace"])
                where = f"bước {hop}" if hop else ""
                extra = f", đoạn vàng có từ vòng {seen}" if seen else ""
                cols.append(f"0 / {kind} {where}{extra}")
            rec = w[i]["rec"]
            sig = ", ".join(f"{k}={rec[k]}" for k in ("bindings_applied", "s4_rejected", "s4_accepted",
                                                      "iterations", "g_round") if rec.get(k))
            gb, gw = b[i].get("gold_docs_found"), w[i].get("gold_docs_found")
            md.append(f"| {i} | {','.join(qs[i].get('hard_types', []))} | {cols[0]} | {cols[1]} | "
                      f"{gb} → {gw} / {w[i].get('gold_docs_total')} | {sig or '–'} | "
                      f"{str(w[i]['prediction'])[:60].replace('|', '/')} |")

    if "standard" in runs and "nor" in runs:
        s, n = runs["standard"]["rows"], runs["nor"]["rows"]
        ids = [i for i in qs if i in s and i in n]
        c = Counter((s[i]["em"] >= 1, n[i]["em"] >= 1) for i in ids)
        md.append("\n## Standard RAG và NoR\n")
        md.append(f"Cả hai đúng {c[(True, True)]}, chỉ Standard đúng {c[(True, False)]}, "
                  f"chỉ NoR đúng {c[(False, True)]}, cả hai sai {c[(False, False)]}.\n")
        md.append("| Nhóm | n | Standard EM | NoR EM | Standard: câu sai có đủ đoạn vàng trong top 5 |\n|---|---|---|---|---|")
        for name, sel in (("H2", lambda q: "H2" in q.get("hard_types", [])),
                          ("không H2", lambda q: "H2" not in q.get("hard_types", []))):
            g = [i for i in ids if sel(qs[i])]
            wrong_full = sum(s[i]["em"] < 1 and s[i]["rec"].get("gold_docs_found_first5") == s[i].get("gold_docs_total")
                             for i in g)
            md.append(f"| {name} | {len(g)} | {pct(sum(s[i]['em'] >= 1 for i in g), len(g))} "
                      f"| {pct(sum(n[i]['em'] >= 1 for i in g), len(g))} | {wrong_full} |")
        md.append("\nChỉ NoR đúng: " + (", ".join(i for i in ids if n[i]["em"] >= 1 > s[i]["em"]) or "–")
                  + ". Chỉ Standard đúng: " + (", ".join(i for i in ids if s[i]["em"] >= 1 > n[i]["em"]) or "–") + ".")
    return "\n".join(md) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--questions", required=True)
    ap.add_argument("--run", action="append", required=True, help="name=result.json (rescored)")
    ap.add_argument("--base", default="trag")
    ap.add_argument("--new", default="plus")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    qs = load_questions(args.questions)
    runs = OrderedDict()
    for item in args.run:
        name, path = item.split("=", 1)
        _, rows, n_trace = label_rows(path, args.questions)
        runs[name] = {"rows": rows, "n_trace": n_trace}
    md = report(runs, qs, args.base, args.new)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        f.write(md)
    print(md)
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
