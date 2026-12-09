"""Free check for a G-alias change: does rewriting a stuck clue with another name of its entity
bring the gold passage into the retrieved passages? No LLM call (retrieval only).

    python tools/alias_probe.py --result outputs/results/<T2RAG+ hard56 run>.json \
        --qids 2hop_h058,3hop_h003 [--dataset vnhistory_hard --corpus_from vnhistory]

For each question: the clues still holding a placeholder at the end of the T2RAG+ trace are
retrieved once as they are and once per alias of a name in them (alias = an OpenIE triple whose
relation reads "còn gọi là", "tên thật là", "tức là", ...), with the same retrieval code as the
run (TRAGPlus.retrieve_and_double_check, fixes b,s1,s2,s3,s4). Reports which gold passages come
back in each case.
"""
import argparse
import json
import os
import re
import sys
import unicodedata

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

ALIAS_REL = re.compile(r"(còn được gọi là|còn gọi là|gọi là|tên thật|tên húy|tên huý|tên khác|tức là|chính là|"
                       r"lấy hiệu|có hiệu|hiệu là|miếu hiệu|tôn hiệu|biệt danh)", re.IGNORECASE)
PH = re.compile(r"(?<![\w?])\?\w*(?![\w?])")
FIELDS = ("subject", "predicate", "object")


def norm(s):
    return " ".join(unicodedata.normalize("NFC", str(s)).lower().split())


def alias_map(openie):
    """{normalized name: set of other names} from alias-like triples, both directions."""
    amap = {}
    for doc in openie.get("docs", []):
        for t in doc.get("extracted_triples", []):
            if len(t) == 3 and ALIAS_REL.search(str(t[1])) and norm(t[0]) != norm(t[2]):
                a, b = str(t[0]).strip(), str(t[2]).strip()
                amap.setdefault(norm(a), set()).add(b)
                amap.setdefault(norm(b), set()).add(a)
    return amap


def stuck_clues(trace):
    fin = (trace or {}).get("final_results") or {}
    clues = list(fin.get("remaining_fuzzy_clues") or [])
    clues += [c for c in fin.get("all_final_clues") or [] if any(PH.search(str(c.get(f, ""))) for f in FIELDS)]
    out, seen = [], set()
    for c in clues:
        key = tuple(str(c.get(f, "")) for f in FIELDS)
        if key not in seen:
            seen.add(key)
            out.append({f: str(c.get(f, "")) for f in FIELDS})
    return out


def variants(clue, amap):
    """[(name replaced, alias, new clue)] for each name in the clue's subject / object with an alias."""
    out = []
    for f in ("subject", "object"):
        value = clue.get(f, "")
        if PH.fullmatch(value.strip() or "?"):
            continue
        for alias in sorted(amap.get(norm(value), ())):
            out.append((value, alias, dict(clue, **{f: alias})))
    return out


def gold_found(passages, gold_docs):
    texts = [p.get("text", "") for p in passages]
    return [g.split("\n")[0] for g in gold_docs if g in texts]


def build_rag(corpus_name, embedding):
    from src.utils.config_utils import BaseConfig
    from src.TRAG_plus import TRAGPlus
    reusable = f"outputs/{corpus_name}_univ"
    config = BaseConfig(save_dir="outputs/alias_probe", llm_base_url="http://localhost:4000/v1",
                        llm_name="gemini-3.8-flash", dataset=f"{corpus_name}_univ", embedding_model_name=embedding,
                        force_index_from_scratch=False, force_openie_from_scratch=False,
                        rerank_dspy_file_path="src/prompts/dspy_prompts/filter_llama3.3-70B-Instruct.json",
                        recall_eval_top_k=200, linking_top_k=5, max_qa_steps=5, qa_top_k=5,
                        graph_type="facts_and_sim_passage_node_unidirectional", embedding_batch_size=64,
                        max_new_tokens=None, openie_mode="online", synonymy_edge_topk=200)
    config.exclude_llm_from_paths = True
    config.embedding_base_dir = reusable
    rag = TRAGPlus(global_config=config, max_qa_steps=5, fixes=["b", "s1", "s2", "s3", "s4"])
    corpus = json.load(open(f"reproduce/dataset/{corpus_name}_corpus.json", encoding="utf-8"))
    rag.index([f"{d['title']}\n{d['text']}" for d in corpus])
    with open(os.path.join(reusable, "openie_results_ner.json"), encoding="utf-8") as f:
        return rag, json.load(f)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--result", required=True, help="T2RAG+ result file whose traces are read")
    ap.add_argument("--qids", required=True)
    ap.add_argument("--dataset", default="vnhistory_hard")
    ap.add_argument("--corpus_from", default="vnhistory")
    ap.add_argument("--embedding_name", default="BAAI/bge-m3")
    args = ap.parse_args(argv)
    os.environ["T2RAG_LANG"] = "vi"
    os.environ.setdefault("OPENAI_API_KEY", "unused")  # no LLM call is made
    import error_analysis as ea
    gold = ea.load_dataset(f"reproduce/dataset/{args.dataset}.json")
    questions = {q["id"]: q["question"] for q in json.load(open(f"reproduce/dataset/{args.dataset}.json",
                                                                 encoding="utf-8"))}
    with open(args.result, encoding="utf-8") as f:
        res = json.load(f)
    recs = {r["qid"]: r for r in res["records"]}
    rag, openie = build_rag(args.corpus_from, args.embedding_name)
    amap = alias_map(openie)
    print(f"Alias triples give other names for {len(amap)} entities.")
    for qid in [q.strip() for q in args.qids.split(",") if q.strip()]:
        rec = recs[qid]
        tdir = rec.get("trace_dir") or res["summary"].get("trace_dir")
        trace = ea.load_trace(tdir, rec)
        golds = gold[qid]["gold_docs"]
        print(f"\n===== {qid}: {questions[qid]}\n  gold: {[g.split(chr(10))[0] for g in golds]}")
        clues = stuck_clues(trace)
        if not clues:
            print("  no clue with a placeholder at the end of the trace")
        for clue in clues:
            base = rag.retrieve_and_double_check([clue], questions[qid])["retrieved_passages"]
            print(f"  clue: {clue['subject']} | {clue['predicate']} | {clue['object']}")
            print(f"    as is      -> gold {gold_found(base, golds)} | top: {[p['text'].split(chr(10))[0] for p in base[:5]]}")
            vs = variants(clue, amap)
            if not vs:
                print("    no alias for the names in this clue")
            for name, alias, v in vs:
                got = rag.retrieve_and_double_check([v], questions[qid])["retrieved_passages"]
                print(f"    {name} -> {alias}: gold {gold_found(got, golds)} | top: "
                      f"{[p['text'].split(chr(10))[0] for p in got[:5]]}")


if __name__ == "__main__":
    main()
