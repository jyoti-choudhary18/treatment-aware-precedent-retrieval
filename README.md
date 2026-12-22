# Treatment-Aware and Temporally Informed Precedent Retrieval for Indian Case Law

Minor Project (BAI-451), Group 43, CSE-AI, IGDTUW. Supervisor: Dr. Himanshu Mittal.

**Research question.** Does adding precedent-treatment information and legal history to a
retrieval system improve results beyond text-based and citation-aware methods?

| System | What it uses | Script |
|---|---|---|
| System 1 | Text only: BM25, dense (MiniLM, BGE-small, InLegalBERT), RRF hybrid | `base1_ilpcsr.py` |
| System 2 | + citation links from train: popularity prior, CiteKNN, Doc+Anchor BM25, fusions | `base2_ilpcsr.py` |
| System 3 | + treatment (followed / distinguished / overruled) and legal history, time-aware | `system3/` |

Benchmark: [IL-PCSR](https://huggingface.co/datasets/Exploration-Lab/IL-PCSR) (EMNLP 2025),
gated, CC-BY-NC-SA 4.0. Do **not** commit the data or anything derived from it (embeddings,
runs); `.gitignore` already excludes them.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                                    # then fill in HF_TOKEN (and later the others)
```

A GPU (e.g. Colab) is recommended for the dense models; BM25 and all citation methods run on CPU.
Run every command from the repository root.

## 1. Baselines, statistics and error analysis

```bash
python base1_ilpcsr.py      # System 1 on all 627 test queries; full text and facts-only
python base2_ilpcsr.py      # System 2; tunes on dev, SELECTS the best system on dev, reports test
python stats.py             # bootstrap 95% CIs + paired randomization tests (Holm), nDCG@10
python stats.py --metric MRR
python error_analysis.py    # cold-start buckets, examples where citations help / hurt
```

What changed compared with the first version:

* **All 627 test queries** (was the first 300) and all dev queries.
* **Selection on dev.** Every system is evaluated on dev; the system reported as "best" is
  chosen there (`selected_on_dev` in `baseline2_results.json`), never on test.
* **Significance.** Per-query scores are saved in `runs/`; `stats.py` gives confidence
  intervals and p-values.
* **Wider K grid** for CiteKNN (1, 2, 3, 5, 10, 30, 50); K = 5 was at the edge of the old grid.
* **Second and third dense model** (BGE-small, InLegalBERT) and the **facts-only ablation**
  (`QUERY_MODES` in `base1_ilpcsr.py`; `QUERY_MODE = "facts"` in `base2_ilpcsr.py` for System 2).
* **Temporal variants.**
  * `+date`: candidates dated after the query are removed (a judgment cannot cite a later one).
  * `[TR]` time-respecting: citation signals only use train cases decided **before** the
    query. In the original setting CiteKNN and Doc+Anchor could use train cases decided
    after the test query, which a real system would not have. Anchor and prior indexes are
    rebuilt per 5-year bucket of query dates (`YEAR_BUCKET`).

## 2. System 3 (treatment-aware retrieval, H3)

This is the pipeline as it was run for the paper (`run_system3.sh` has the same commands):

```bash
python system3/s3_1_candidates.py                              # 2,819 precedents seen in System-2 top-10 (dev+test)
python system3/s3_2_fetch_indiankanoon.py --dry-run            # API cost estimate
python system3/s3_2_fetch_indiankanoon.py --max-citedby 0 --budget 450   # negative-treatment search only
#   if it stops on a server error, re-run with --already-spent <Rs shown>; the cache makes re-runs free
python system3/s3_4_verify.py export                           # verification sheet
python system3/s3_4_verify.py score                            # -> system3/data/legal_status.csv
python system3/s3_5_base_rate.py --include-unverified          # how many test queries are affected
python system3/s3_6_rank.py --include-unverified               # System 3, ablation, ORR@10
python stats.py --include S3_ --ref S3_System2 --metric nDCG@10
python stats.py --include S3_ --ref S3_System2 --metric ORR@10
python stats.py --include S3_ --ref S3_System2 --metric MRR
```

* **Indian Kanoon API** (`IK_API_TOKEN` in `.env`). Only the search for overruling wording
  ("overruled", "per incuriam", "not good law") was used, within the free signup credit
  (about Rs 450). All responses are cached in `system3/data/ik_cache/`.
* **Labels.** 349 passages (222 precedents) that contain overruling wording were each read and
  labelled by an LLM (Claude) under `system3/LABELLING_GUIDE.md` as overruled (whole/partial),
  doubted, distinguished, mentioned or not_this_case. Most hits (314) were *not this case*:
  the word "overruled" referred to another judgment or to an objection. `s3_3_label_llm.py`
  does the same through any LLM API and writes the same file (`system3/data/labels_llm.jsonl`).
* **Event date** = date of the overruling judgment when the passage names it (end of its year),
  otherwise the date of the reporting judgment. Only events before the query date count.
* **Not yet human-verified**, hence `--include-unverified`. Two members can fill
  `annotator_1 / annotator_2 / adjudicated` in the verification sheet, run
  `s3_4_verify.py score`, and then drop `--include-unverified`.
* **Released labels** (`system3/release/`): `treatment_labels.csv` (every passage with its label,
  evidence and an Indian Kanoon link), `overruling_events.csv` (35 events, 21 precedents) and
  `verify_sheet.csv`. These come from public Indian Kanoon judgments, not from the IL-PCSR files.

**Score.** `S3 = minmax(S2) - alpha*O + beta*F - gamma*D` (O = overruled before the query date,
F/D = followed/distinguished counts). alpha, beta, gamma are tuned on dev (lowest dev ORR with
at most 0.005 nDCG@10 loss): alpha = 0.2, beta = 0, gamma = 0.02. **ORR@10** = share of the top 10
that had been overruled before the query date (lower is better).

**Plan B** (`system3/planb_treatment_clf.py [--bert]`, treatment classification with
cross-validation) is optional and was not needed, because H3 could be tested directly.

## 3. Main results (test, 626 queries)

| System | nDCG@10 |
|---|---|
| BM25 (words) | 0.197 |
| Hybrid BM25 + MiniLM (RRF) | 0.235 |
| BM25 word 5-grams | 0.506 |
| BM25 5-grams + date filter | 0.515 |
| Doc+Anchor BM25 (System 2, static) | 0.564 |
| Doc+Anchor BM25 + date filter | 0.573 |
| RRF(BM25, CiteKNN, Anchor), time-respecting (System 2 [TR]) | 0.537 |
| System 3 (on System 2 [TR]) | 0.533 |

* **H1** (hybrid beats lexical): holds for word BM25 only; n-gram BM25 is far stronger.
* **H2** (citations help): Doc+Anchor +0.058 nDCG@10 over BM25 5-grams (p < 0.001); about 40%
  of the gain remains when only earlier train cases are used ([TR]).
* **H3** (treatment-aware ranking): 62 of 626 test queries had an overruled precedent in the
  top 10. ORR@10 fell from 0.011 to 0.000 (p < 0.001) at a cost of 0.004 nDCG@10 (p = 0.044),
  because about 1% of relevant precedents had already been overruled at query time.

## Outputs

| File | Contents |
|---|---|
| `baseline1_results.json` | System 1, test, full and facts-only |
| `baseline2_results.json` | System 2, dev and test, tuned parameters, systems selected on dev |
| `stats_test_queries_nDCGat10.md` | System 1 significance tests |
| `stats_test_nDCGat10_vs_hybrid_date.md` | System 2 vs System 1 significance tests |
| `stats_test_nDCGat10.md`, `stats_test_ORRat10.md`, `stats_test_MRR.md` | System 3 significance tests |
| `error_analysis_test.md` | error analysis and qualitative examples |
| `system3_results.json` | System 3 ablation with ORR@10 (dev and test) |
| `system3/release/` | treatment labels, overruling events, verification sheet |
| `paper/` | IEEE paper: LaTeX source (`main.tex`, `refs.bib`), figure and compiled PDF |
| `docs/` | end-term report and final presentation |
