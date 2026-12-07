"""Build reproduce/dataset/vnhistory_ext_corpus.json: the frozen vnhistory corpus plus new articles.

The 896 frozen passages keep their order, so cNNNN ids of vnhistory stay valid; new passages
follow from c0896. New articles are chunked exactly like build_corpus.py (same defaults).
Articles already in the frozen corpus are skipped.

    python data_vi/fetch_articles.py probe    --seeds data_vi/ext_seed_titles.txt --work data_vi/work/ext
    python data_vi/fetch_articles.py download --articles data_vi/work/ext/articles_ext.txt --work data_vi/work/ext
    python data_vi/build_ext_corpus.py --stats
    python data_vi/build_ext_corpus.py
"""
import argparse
import hashlib
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import build_corpus as bc  # noqa: E402

BASE = os.path.join("reproduce", "dataset", "vnhistory_corpus.json")
BASE_MD5 = "323a1f751b94db33823dd482579628e5"
OUT = os.path.join("reproduce", "dataset", "vnhistory_ext_corpus.json")


def md5(path):
    with open(path, "rb") as f:
        return hashlib.md5(f.read()).hexdigest()


def new_items(args, base_titles, base_passages):
    """Chunks of the new raw articles, minus articles and passages already in the frozen corpus."""
    bc.RAW_DIR = args.raw_dir
    articles, drop_stats = bc.build(args)
    fresh = [(raw, kept) for raw, kept in articles if bc.nfc(raw["title"]) not in base_titles]
    skipped = sorted(bc.nfc(raw["title"]) for raw, _ in articles if bc.nfc(raw["title"]) in base_titles)
    items = [it for it in bc.select(fresh, args.max_per_article, args.lead_first)
             if it["title"] + "\n" + it["text"] not in base_passages]
    return fresh, items, skipped, drop_stats


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw_dir", default=os.path.join("data_vi", "work", "ext", "raw"))
    ap.add_argument("--base", default=BASE)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--meta", default=os.path.join("data_vi", "work", "ext", "chunks_meta.jsonl"))
    ap.add_argument("--max_per_article", type=int, default=7)
    ap.add_argument("--lead_first", type=int, default=2)
    ap.add_argument("--target", type=int, default=200)
    ap.add_argument("--hard_max", type=int, default=250)
    ap.add_argument("--min_len", type=int, default=60)
    ap.add_argument("--drop_below", type=int, default=20)
    ap.add_argument("--stats", action="store_true", help="Only print sizes; write nothing")
    ap.add_argument("--base_md5", default=BASE_MD5, help="Expected md5 of --base ('' = do not check)")
    args = ap.parse_args(argv)

    if args.base_md5 and md5(args.base) != args.base_md5:
        sys.exit(f"STOP: {args.base} is not the frozen corpus (md5 {md5(args.base)})")
    base = json.load(open(args.base, encoding="utf-8"))
    base_titles = {bc.nfc(d["title"]) for d in base}
    base_passages = {d["title"] + "\n" + d["text"] for d in base}

    fresh, items, skipped, drop_stats = new_items(args, base_titles, base_passages)
    if not fresh:
        sys.exit(f"STOP: no new article in {args.raw_dir}")
    if skipped:
        print(f"Skipped {len(skipped)} article(s) already in the frozen corpus: {', '.join(skipped)}")
    print(f"Dropped syllables by section: {dict(drop_stats.most_common(8))}")
    if args.stats:
        for cap in (4, 5, 6, 7, 8, 10):
            bc.describe(bc.select(fresh, cap, args.lead_first), f"new, cap {cap:2d}")
        return
    bc.describe(items, f"new, cap {args.max_per_article}")

    corpus = [{"title": d["title"], "text": d["text"]} for d in base]
    corpus += [{"title": it["title"], "text": it["text"]} for it in items]
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(corpus, f, ensure_ascii=False, indent=1)
    check = json.load(open(args.out, encoding="utf-8"))
    assert check[:len(base)] == [{"title": d["title"], "text": d["text"]} for d in base], "frozen part changed"
    os.makedirs(os.path.dirname(args.meta) or ".", exist_ok=True)
    with open(args.meta, "w", encoding="utf-8") as f:
        for i, it in enumerate(items, start=len(base)):
            meta = {"short_id": f"c{i:04d}", **{k: v for k, v in it.items() if k != "text"}}
            f.write(json.dumps(meta, ensure_ascii=False) + "\n")
    print(f"Wrote {args.out}: {len(base)} frozen + {len(items)} new = {len(corpus)} passages "
          f"from {len(fresh)} new articles (new ids c{len(base):04d}..c{len(corpus) - 1:04d}), md5 {md5(args.out)}")
    print(f"Wrote {args.meta}")


if __name__ == "__main__":
    main()
