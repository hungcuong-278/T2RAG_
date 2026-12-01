# Run guide (v6)

How to run the experiments with `notebooks/T2RAG_Colab_v6.ipynb`. Replaces `docs/HUONG_DAN_CHAY_COLAB_v4.md`.

## 1. Setup (free)

1. Colab Secrets: `GWAI_API_KEY` (gateway, optional `_2`.._4`) or `GOOGLE_API_KEY`. Turn on *Notebook access* only for paid runs. Never print a key.
2. Runtime: T4 GPU for any run that retrieves (embeddings). CPU is enough for rescoring, tables and error analysis.
3. Cell 1: mount Drive and set `TEAM_BRANCH` (`main`, or a branch under review).
4. Cell 2: clones the original repo and the team repo, installs, copies `MyDrive/T2RAG_outputs` into `outputs/`.
5. Tests (fake LLM, free): `python -m unittest discover tests` must end with `OK`.
6. Gateway cell: starts `data_vi/gw_proxy.py` on `localhost:4000` (`--thinking off`, `--deadline 300`). Model cell: `LLM_NAME = gemini-3.8-flash`. Helper cell: `backup()`, `usage()`, `run_batches()`.

## 2. Methods

`run_colab.py --method`:

| Method | Flag | Notes |
|---|---|---|
| T²RAG (original) | `trag` | |
| T²RAG+ | `trag_plus --fixes b,s1,s2,s3,s4` | add `s5` (answer guard) or `g` (graph fallback), both off by default |
| HippoRAG2 | `hippo` | needs the OpenIE file of the dataset |
| Standard RAG | `standard` | |
| No retrieval | `nor` | |

Run in batches with `run_batches(dataset, method, start, total, tag, extra='--cache_tag X --fixes ...')`. Each batch is backed up; rerunning the cell skips finished batches, then merges them (`merge_results.py`) into `outputs/results/<dataset>_<method>_<llm>_<tag>.json`.

vnhistory split: dev = questions 0–49, test = questions 50–165 (`start=50, total=116`).

## 3. Caches and tags

- `--cache_tag NAME` uses `outputs/<dataset>_llm_cache_NAME`. Same prompt + same cache = no new call, no cost.
- An independent repeated run needs a **new** cache tag. A rerun on the same cache is a replay, and `make_table.py --pool_runs` refuses to average it.
- To measure an option that only adds calls (for example `g`), run it on the **same** cache as the run without it: unchanged prompts are cache hits.
- Known caches: `r1`/`r2` (old model, before 2026-11-18 16:40), `new1`/`new2` (new model, thinking off), `t1` (test run 1, new model), `gd1new` (MuSiQue stage 1).
- Use one Colab session for runs that are compared question by question: retrieval can drift between runtimes.

## 4. Where outputs go

| What | Path (in `outputs/`, backed up to `MyDrive/T2RAG_outputs/`) |
|---|---|
| Results | `results/<run>.json` (summary + one record per question) |
| Traces | `traces/<run batch>/<qid>_results.json` |
| LLM cache | `<dataset>_llm_cache_<tag>/` |
| Errors | `errors/` (`error_analysis.py`) |
| Retrieval checks | `retrieval_check/` (`tools/retrieval_fingerprint.py`) |

Thinking fields of a result summary: `thinking_requested` is what the run asked the gateway for (`off` = `thinking: disabled`; older files call it `thinking`). It is a request, not a guarantee: the new model still reasons in hidden tokens, billed as output. `thinking_tokens` is the count the gateway reports (null if it reports none); `thinking_tokens_est` = output tokens minus len(returned text) / 3.5 per call, summed; `thinking_share_est` = that estimate / all output tokens.

Never write into a shared folder (for example `Hung_shared/T2RAG_outputs`): copy from it, write to your own Drive.

## 5. Rescore, tables, analysis (free)

```bash
# score again with the current question file (aliases, NFC, tone placement)
python rescore.py outputs/results/A.json outputs/results/B.json \
    --questions reproduce/dataset/vnhistory.json --out_dir outputs/results/rescored
# table: one row per method, mean of repeated runs, two-sided paired bootstrap
python make_table.py --glob "outputs/results/rescored/*test116*_rescored.json" --pool_runs \
    --two_sided --baseline trag:test116 --price_in 0.75 --price_out 3.75 --out_dir outputs/tables
# exact grouping of files into rows
python make_table.py --pool_map rows.json --two_sided --out_dir outputs/tables
# question by question
python compare_methods.py A.json B.json
# error labels from the traces (+ format_error column); --sample N for hand labels
python error_analysis.py A.json --compare B.json --out_dir outputs/errors
```

## 6. Cost

Price of `gemini-3.8-flash` on the gateway: 0.75 USD / M input tokens, 3.75 USD / M output tokens. Print `usage()` before and after each paid cell. Before any paid run, post the number of calls and the estimated cost and wait for an OK.
