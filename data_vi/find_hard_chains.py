"""Find candidate chains for the harder question set vnhistory_hard (stage 2 of the data plan).

Run from the project root (needs data_vi/work/aliases.json and data_vi/work/hard_forbidden.json):
    python data_vi/find_hard_chains.py                  # writes data_vi/work/hard_candidates.jsonl
    python data_vi/find_hard_chains.py --per_final 2 --top 300

A chain links passages through articles, as in find_chains.py: passage A mentions article Y, then a
passage B of Y; for 3 hops, B mentions article Z, then a passage C of Z. Unlike find_chains.py, the
last hop may be any passage (not only the lead). Each hop is tagged with the hard types it meets:

  H1  the name of Y written in A is a real alias of Y (not a spelling variant) and does not occur
      in B (title included); B names Y in another way
  H2  Y has look-alike articles (same first and last syllable and length, e.g. "Trần ... Tông")
  H3  the last passage is not the lead passage of its article (old chains always ended on a lead)
  H5  (chain) every passage comes from a different article
  H6  is not searched here; years_index() lists years shared by a few passages for manual chains

Forbidden: a chain whose last passage is the last passage of a test question, or whose passages
(in order) equal a chain already used by a released question or an old draft.
"""
import argparse
import json
import os
import re
import sys
import unicodedata
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import find_chains  # noqa: E402

WORK = os.path.join("data_vi", "work")
YEAR = re.compile(r"(?<!\d)(1[0-5]\d\d|9\d\d)(?!\d)")


def nfc(text):
    return unicodedata.normalize("NFC", text)


def fold(text):
    """Lower case without diacritics: used to tell spelling variants from real aliases."""
    text = unicodedata.normalize("NFD", nfc(text).lower().replace("đ", "d"))
    text = "".join(ch for ch in text if unicodedata.category(ch) != "Mn")
    return " ".join(re.findall(r"\w+", text))  # drop dashes and punctuation


def contains(haystack, needle):
    return re.search(r"(?<!\w)" + re.escape(nfc(needle).lower()) + r"(?!\w)", nfc(haystack).lower()) is not None


def is_real_alias(name, title):
    """True when name is another name of the article, not the title or a spelling variant of it."""
    base = re.sub(r"\s*\(.*\)$", "", title)
    if fold(name) in (fold(title), fold(base)):
        return False
    # names that keep every syllable of the title (e.g. "Phật Hoàng Trần Nhân Tông") are not hard
    return not set(fold(base).split()) <= set(fold(name).split())


def lookalikes(titles):
    """Title -> other titles with the same length, first syllable and last syllable."""
    groups = defaultdict(list)
    for t in titles:
        w = re.sub(r"\s*\(.*\)$", "", t).split()
        if len(w) >= 3:
            groups[(len(w), fold(w[0]), fold(w[-1]))].append(t)
    return {t: [u for u in g if u != t] for g in groups.values() for t in g}


def clean_mention(text, name):
    """True when name occurs at least once as a whole name: not glued to another capitalised
    syllable ("Trần Mạnh" inside "Trần Mạnh Hảo") and not followed by a title that makes it someone
    else ("Thiên Thành công chúa" is a princess, not the article "Thiên Thành")."""
    text, name = nfc(text), nfc(name)
    for m in re.finditer(r"(?<!\w)" + re.escape(name) + r"(?!\w)", text):
        before = text[:m.start()].split()[-1:]
        after = text[m.end():].split()[:2]
        if before and before[0][:1].isupper():
            continue
        if after and after[0][:1].isupper():
            continue
        if after and " ".join(after).lower().startswith(FOLLOWING_TITLES):
            continue
        return True
    return False


FOLLOWING_TITLES = ("công chúa", "phu nhân", "hầu", "quận chúa", "thái tử", "hoàng hậu")


def names_in(text, names):
    return [n for n in names if clean_mention(text, n)]


def hop_types(a, b, bridge, names_of, aliases, look):
    """Hard types of one hop A -> B through article `bridge`, and the name used in A."""
    used = sorted(names_in(a["text"], names_of[bridge]), key=len, reverse=True)
    types = set()
    b_text = b["title"] + "\n" + b["text"]
    real = [n for n in used if is_real_alias(n, bridge)]
    # H1 only when A does not also write a name of Y that B uses
    b_names = [n for n in names_of[bridge] if contains(b_text, n)]
    if real and not any(contains(b_text, n) for n in used) and not any(contains(a["text"], n) for n in b_names):
        types.add("H1")
    if len(look.get(bridge, [])) >= 1:
        types.add("H2")
    return types, (real or used or [bridge])[0]


def years_index(meta, max_chunks=4):
    """Year -> passages that mention it, for years in 2..max_chunks passages of different articles."""
    idx = defaultdict(set)
    for m in meta:
        for y in set(YEAR.findall(m["text"])):
            idx[y].add(m["short_id"])
    by_id = {m["short_id"]: m for m in meta}
    return {y: sorted(s) for y, s in idx.items()
            if 2 <= len(s) <= max_chunks and len({by_id[x]["title"] for x in s}) == len(s)}


def build(meta, aliases, forbidden, per_final=2, top=300, share_2hop=1 / 3):
    by_id = {m["short_id"]: m for m in meta}
    titles = sorted({m["title"] for m in meta})
    table = find_chains.name_table(titles, aliases)
    names_of = defaultdict(list)
    for n, t in table.items():
        names_of[t].append(n)
    mentions = find_chains.find_mentions(meta, table)
    chunks_of = defaultdict(list)
    for m in meta:
        chunks_of[m["title"]].append(m["short_id"])
    look = lookalikes(titles)
    banned_final = set(forbidden.get("test_final", []))
    used_chains = set(forbidden.get("chains", []))
    used_chunks = {c for ch in used_chains for c in ch.split(">")}

    def ok(chain):
        return chain[-1] not in banned_final and ">".join(chain) not in used_chains

    cands = []
    for a in meta:
        for y in mentions[a["short_id"]]:
            if y in find_chains.GENERIC or not names_in(a["text"], names_of[y]):
                continue
            for b_id in chunks_of[y]:
                b = by_id[b_id]
                t1, name1 = hop_types(a, b, y, names_of, aliases, look)
                t2h = t1 | ({"H3"} if b["section"] != "(lead)" else set())
                if ok([a["short_id"], b_id]) and len(t2h) >= 2:
                    cands.append({"hops": 2, "chain": [a["short_id"], b_id], "bridges": [y], "names": [name1],
                                  "types": sorted(t2h)})
                for z in mentions[b_id]:
                    if z in find_chains.GENERIC or z in (a["title"], y) or not names_in(b["text"], names_of[z]):
                        continue
                    for c_id in chunks_of[z]:
                        c = by_id[c_id]
                        t2, name2 = hop_types(b, c, z, names_of, aliases, look)
                        types = t1 | t2 | ({"H3"} if c["section"] != "(lead)" else set())
                        if len({a["title"], b["title"], c["title"]}) == 3:
                            types.add("H5")
                        if ok([a["short_id"], b_id, c_id]) and len(types) >= 2:
                            cands.append({"hops": 3, "chain": [a["short_id"], b_id, c_id], "bridges": [y, z],
                                          "names": [name1, name2], "types": sorted(types),
                                          "hop_types": [sorted(t1), sorted(t2)]})
    for c in cands:
        # score: number of types, H1 counts double (rarest and closest to the observed errors),
        # +1 when no passage was used by an old question
        c["score"] = len(c["types"]) + ("H1" in c["types"]) + all(x not in used_chunks for x in c["chain"])
    cands.sort(key=lambda c: (-c["score"], c["hops"] == 2, c["chain"]))
    # keep variety: at most per_final candidates per last passage and per first passage
    seen_last, seen_first, out = Counter(), Counter(), []
    quota = {2: round(top * share_2hop), 3: top - round(top * share_2hop)}
    for c in cands:
        if quota[c["hops"]] == 0:
            continue
        if seen_last[c["chain"][-1]] >= per_final or seen_first[c["chain"][0]] >= per_final:
            continue
        quota[c["hops"]] -= 1
        seen_last[c["chain"][-1]] += 1
        seen_first[c["chain"][0]] += 1
        c["snippets"] = [find_chains.sentences_with(by_id[x]["text"], [n])[:2]
                         for x, n in zip(c["chain"][:-1], c["names"])]
        out.append(c)
    return cands, out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--per_final", type=int, default=2, help="max candidates per first / last passage")
    ap.add_argument("--top", type=int, default=300)
    ap.add_argument("--out", default=os.path.join(WORK, "hard_candidates.jsonl"))
    args = ap.parse_args(argv)
    meta, aliases = find_chains.load()
    forbidden = json.load(open(os.path.join(WORK, "hard_forbidden.json"), encoding="utf-8"))
    cands, out = build(meta, aliases, forbidden, args.per_final, args.top)
    with open(args.out, "w", encoding="utf-8") as f:
        for c in out:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    count = Counter(t for c in cands for t in c["types"])
    print(f"{len(cands)} candidate chains ({sum(c['hops'] == 3 for c in cands)} with 3 hops); types: {dict(count)}")
    kept = Counter(t for c in out for t in c["types"])
    print(f"kept {len(out)} -> {args.out}; 3 hops {sum(c['hops'] == 3 for c in out)}; types: {dict(kept)}")
    print(f"years shared by 2-4 passages of different articles: {len(years_index(meta))}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
