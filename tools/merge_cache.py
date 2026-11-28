"""Merge a shared LLM cache folder into the local one (union by cache key, local rows kept).

    python tools/merge_cache.py /content/drive/MyDrive/Hung_shared/T2RAG_outputs/vnhistory_llm_cache_new2 \
        outputs/vnhistory_llm_cache_new2

The cache is one SQLite file per model (<llm>_cache.sqlite, table cache(key, message, metadata)).
The source is opened read only and never changed. A local row is never deleted or overwritten:
rows of the source are added only for keys the local file does not have. If the source cannot
be read, the merge stops with an error, so a run never goes on silently with an empty cache.
"""
import argparse
import glob
import os
import sqlite3
import sys

SCHEMA = "CREATE TABLE IF NOT EXISTS cache (key TEXT PRIMARY KEY, message TEXT, metadata TEXT)"


def count_rows(path):
    if not os.path.exists(path):
        return 0
    con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    try:
        return con.execute("SELECT count(*) FROM cache").fetchone()[0]
    except sqlite3.OperationalError:  # file without the cache table
        return 0
    finally:
        con.close()


def merge_cache(src_dir, dst_dir):
    """Return one dict per cache file: local_before, source, local_after, added."""
    files = sorted(glob.glob(os.path.join(src_dir, "*.sqlite"))) if os.path.isdir(src_dir) else []
    if not files:
        raise SystemExit(f"Cannot read the shared cache {src_dir} (missing folder or no .sqlite file). "
                         "Stop here: an empty local cache would make every call paid.")
    os.makedirs(dst_dir, exist_ok=True)
    report = []
    for src in files:
        dst = os.path.join(dst_dir, os.path.basename(src))
        try:
            n_src = count_rows(src)
        except sqlite3.Error as err:
            raise SystemExit(f"Cannot read {src}: {err}")
        before = count_rows(dst)
        con = sqlite3.connect(f"file:{dst}", uri=True)
        try:
            con.execute(SCHEMA)
            con.execute("ATTACH DATABASE ? AS shared", (f"file:{src}?mode=ro",))
            con.execute("INSERT OR IGNORE INTO main.cache (key, message, metadata) "
                        "SELECT key, message, metadata FROM shared.cache")
            con.commit()
            con.execute("DETACH DATABASE shared")
        finally:
            con.close()
        after = count_rows(dst)
        report.append({"file": os.path.basename(src), "local_before": before, "source": n_src,
                       "local_after": after, "added": after - before})
    return report


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src", help="Shared cache folder (read only)")
    ap.add_argument("dst", help="Local cache folder, e.g. outputs/vnhistory_llm_cache_new2")
    args = ap.parse_args(argv)
    for r in merge_cache(args.src, args.dst):
        print(f"{r['file']}: local before {r['local_before']} | shared {r['source']} | "
              f"local after {r['local_after']} | added {r['added']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
