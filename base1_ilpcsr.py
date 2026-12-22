"""
Baseline 1 (System 1): text-based precedent retrieval on IL-PCSR
  - BM25 (sparse, fast, CPU)
  - Dense retrieval with one or more sentence encoders (GPU recommended)
  - Hybrid via Reciprocal Rank Fusion (BM25 + dense)
  - "+date" variants: candidates dated after the query judgment are removed
    (a judgment cannot cite a later one)

Task: for each query judgment, rank all candidate precedents; the relevant
precedents are the ones the query case actually cites (relevant_precedent_ids).

This file is also the shared module for base2_ilpcsr.py and the system3/ scripts
(data loading, BM25, dense embeddings, RRF, metrics, run saving).

Setup:   pip install -r requirements.txt     (HF_TOKEN in a .env file, see README)
Run:     python base1_ilpcsr.py
"""
import hashlib
import json
import os
from collections import defaultdict

import numpy as np
import scipy.sparse as sp
from sklearn.feature_extraction.text import CountVectorizer, HashingVectorizer

# Load HF_TOKEN from a .env file (next to this script) so gated datasets work
try:
    from dotenv import load_dotenv
    load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env"))
except ImportError:
    print("Tip: pip install python-dotenv to load HF_TOKEN from .env")

# ----------------------------- SETTINGS ------------------------------------
DATASET = "Exploration-Lab/IL-PCSR"
QUERY_CONFIG = "queries"      # config name of the query split
POOL_CONFIG = None            # None = auto-detect the precedent-pool config
SPLIT = None                  # None = auto-pick "test" (else dev/validation)
MAX_QUERIES = None            # None = all 627 test queries (was 300)
QUERY_MODES = ("full", "facts")   # "full" = whole judgment, "facts" = only Facts sentences
FACT_KEYWORDS = ("fact",)     # matched against rhetorical_roles (lowercased)
KS = (5, 10, 20, 50)
# Lexical BM25 variants. IL-PCSR's own best lexical baseline is BM25 on word 5-grams of the full
# judgment: Indian judgments quote earlier judgments verbatim, and n-grams catch those quotes.
BM25_NGRAMS = {"BM25": (1, 1), "BM25-2g": (2, 2), "BM25-3g": (3, 3), "BM25-5g": (5, 5)}
HYBRID_LEXICAL = ("BM25", "BM25-5g")   # lexical runs fused with each dense model in System 1

# Pool column names (None = auto-detect).
POOL_ID_COL = None
POOL_TEXT_COL = None
POOL_TITLE_COL = None
DATE_COLS = ("date", "judgment_date", "decision_date")

RUN_DENSE = True              # dense + hybrid (BM25 always runs)
DENSE_MODELS = [              # comment a model out to skip it
    "sentence-transformers/all-MiniLM-L6-v2",   # general-purpose (original baseline)
    "BAAI/bge-small-en-v1.5",                   # stronger general-purpose retriever
    "law-ai/InLegalBERT",                       # Indian legal domain (mean pooling)
]
CHUNK_WORDS = 150             # ~200 tokens, safe for 256/512-token models
MAX_CHUNKS = 10               # first ~1500 words of each judgment are embedded
USE_CACHE = True              # embeddings saved in ./emb_cache so reruns are instant
RUN_DIR = "runs"              # per-query scores and rankings (used by stats.py etc.)
TOPN_SAVE = 100               # length of the ranking saved per query
N_EXAMPLES = 3                # example queries printed for slides
# ---------------------------------------------------------------------------


def to_text(x):
    if isinstance(x, (list, tuple)):
        return " ".join(str(s) for s in x)
    return "" if x is None else str(x)


def query_text(row, mode="full"):
    sents = row["text"]
    roles = row.get("rhetorical_roles")
    if mode == "facts" and roles and len(roles) == len(sents):
        picked = [s for s, r in zip(sents, roles)
                  if any(k in str(r).lower() for k in FACT_KEYWORDS)]
        if picked:
            return " ".join(picked)
    return to_text(sents)


# ------------------------------- Dates -------------------------------------
def parse_date(x):
    """Return numpy datetime64[D] or NaT. Accepts YYYY-MM-DD (and DD-MM-YYYY)."""
    if x is None:
        return np.datetime64("NaT")
    s = str(x).strip()[:10]
    try:
        return np.datetime64(s, "D")
    except ValueError:
        parts = s.replace("/", "-").split("-")
        if len(parts) == 3 and len(parts[2]) == 4:
            try:
                return np.datetime64(f"{parts[2]}-{parts[1]:0>2}-{parts[0]:0>2}", "D")
            except ValueError:
                pass
    return np.datetime64("NaT")


def row_date(row):
    for c in DATE_COLS:
        if c in row and row[c]:
            return parse_date(row[c])
    return np.datetime64("NaT")


def date_allowed(q_dates, pool_dates):
    """Boolean (n_queries x n_pool): True where the candidate is not later than
    the query. Unknown dates are always allowed."""
    q = np.asarray(q_dates, dtype="datetime64[D]")[:, None]
    p = np.asarray(pool_dates, dtype="datetime64[D]")[None, :]
    ok = p <= q
    return ok | np.isnat(q) | np.isnat(p)


def date_filter(scores, allowed):
    """Push not-allowed candidates to the bottom of the ranking."""
    low = scores.min() - 1.0
    return np.where(allowed, scores, low)


# ------------------------------- BM25 --------------------------------------
class BM25:
    """Sparse BM25: fast because query-doc scoring is one sparse matrix product.
    ngram=(1, 1): words without stop words. ngram=(n, n), n > 1: word n-grams (stop words kept,
    so quoted phrases match), hashed into 2**24 buckets to keep memory bounded."""

    def __init__(self, docs, k1=1.2, b=0.75, ngram=(1, 1)):
        if tuple(ngram) == (1, 1):
            self.vec = CountVectorizer(lowercase=True, stop_words="english",
                                       token_pattern=r"(?u)\b\w\w+\b")
            tf = self.vec.fit_transform(docs)
        else:
            self.vec = HashingVectorizer(lowercase=True, ngram_range=tuple(ngram), n_features=2 ** 24,
                                         alternate_sign=False, norm=None,
                                         token_pattern=r"(?u)\b\w\w+\b", dtype=np.float32)
            tf = self.vec.transform(docs)
        tf = tf.tocsr().astype(np.float32)
        n_docs = tf.shape[0]
        df = np.bincount(tf.indices, minlength=tf.shape[1])
        idf = np.log(1 + (n_docs - df + 0.5) / (df + 0.5)).astype(np.float32)
        dl = np.asarray(tf.sum(1)).ravel()
        avgdl = dl.mean()
        coo = tf.tocoo()
        denom = coo.data + k1 * (1 - b + b * dl[coo.row] / avgdl)
        data = coo.data * (k1 + 1) / denom * idf[coo.col]
        w = sp.csr_matrix((data, (coo.row, coo.col)), shape=tf.shape)
        self.W = w.T.tocsr()  # vocab x docs

    def scores(self, queries, binary=True):
        q = self.vec.transform(queries).astype(np.float32)
        if binary:  # long queries: count each term once
            q.data[:] = 1.0
        return (q @ self.W).toarray()  # n_queries x n_docs


# ------------------------------- Dense -------------------------------------
def dense_embed(texts, model, chunk_words=CHUNK_WORDS, max_chunks=MAX_CHUNKS):
    """Split into word chunks, embed each, average per text, L2-normalise."""
    chunks, owner = [], []
    for i, t in enumerate(texts):
        w = t.split()
        parts = [" ".join(w[j:j + chunk_words]) for j in range(0, len(w), chunk_words)]
        parts = parts[:max_chunks] or [""]
        chunks.extend(parts)
        owner.extend([i] * len(parts))
    emb = model.encode(chunks, batch_size=64, normalize_embeddings=True,
                       show_progress_bar=True)
    out = np.zeros((len(texts), emb.shape[1]), dtype=np.float32)
    np.add.at(out, np.array(owner), emb)
    out /= np.linalg.norm(out, axis=1, keepdims=True) + 1e-9
    return out


def cached_embed(texts, model, model_name, kind):
    """dense_embed with an on-disk cache keyed by model, settings and content."""
    sig = hashlib.md5(("\n".join(t[:200] for t in texts) + str(len(texts)))
                      .encode("utf-8", "ignore")).hexdigest()[:10]
    safe_name = model_name.replace("/", "_")
    path = os.path.join("emb_cache",
                        f"{safe_name}_{kind}_{len(texts)}_{CHUNK_WORDS}x{MAX_CHUNKS}_{sig}.npy")
    if USE_CACHE and os.path.exists(path):
        print(f"Loaded cached {kind} embeddings: {path}")
        return np.load(path)
    emb = dense_embed(texts, model)
    if USE_CACHE:
        os.makedirs("emb_cache", exist_ok=True)
        np.save(path, emb)
    return emb


class LazyModel:
    """Loads the sentence-transformer only if embeddings are not already cached."""

    def __init__(self, name):
        self.name, self.m = name, None

    def encode(self, *args, **kwargs):
        if self.m is None:
            from sentence_transformers import SentenceTransformer
            import torch
            print("Dense device:", "GPU" if torch.cuda.is_available() else "CPU (slower)")
            self.m = SentenceTransformer(self.name)
            if self.m.max_seq_length is None or self.m.max_seq_length > 512:
                self.m.max_seq_length = 512
        return self.m.encode(*args, **kwargs)


def short_name(model_name):
    return model_name.split("/")[-1]


def safe(s):
    """Windows consoles can choke on unicode in case titles."""
    return str(s).encode("ascii", "replace").decode()


def show_examples(score_matrix, q_titles, pool_titles, rel_sets, n=3, topk=5):
    order = np.argsort(-score_matrix, axis=1)
    for qi in range(min(n, len(q_titles))):
        print(f"\nQuery: {safe(q_titles[qi])}  ({len(rel_sets[qi])} relevant precedents)")
        for rank, d in enumerate(order[qi][:topk], 1):
            tag = "[HIT]" if d in rel_sets[qi] else "     "
            name = safe(pool_titles[d]) if pool_titles else f"doc {d}"
            print(f"  {rank}. {tag} {name[:90]}")


# ------------------------------- Fusion ------------------------------------
def rrf(score_mats, k=60):
    """Reciprocal Rank Fusion over several (n_queries x n_docs) score matrices."""
    from scipy.stats import rankdata
    fused = 0
    for s in score_mats:
        # tied scores share their average rank (many candidates score exactly 0 with n-gram BM25;
        # breaking those ties by document order would leak index order into the fused ranking)
        ranks = rankdata(-s, method="average", axis=1)  # 1-based
        fused = fused + 1.0 / (k + ranks)
    return fused


def minmax(s):
    mn, mx = s.min(1, keepdims=True), s.max(1, keepdims=True)
    return (s - mn) / (mx - mn + 1e-9)


# ------------------------------ Metrics ------------------------------------
def per_query_metrics(score_matrix, rel_sets, ks=KS):
    """Per-query metric arrays (binary relevance). Queries with no relevant
    precedent get NaN and are ignored by evaluate()."""
    res = defaultdict(list)
    order = np.argsort(-score_matrix, axis=1, kind="stable")
    for qi, rel in enumerate(rel_sets):
        if not rel:
            for m in ["MRR", "MAP"] + [f"{x}@{k}" for k in ks for x in ("Recall", "nDCG")]:
                res[m].append(np.nan)
            continue
        hits = np.isin(order[qi], list(rel)).astype(float)
        pos = np.arange(len(hits))
        first = np.argmax(hits) if hits.any() else None
        res["MRR"].append(1.0 / (first + 1) if first is not None else 0.0)
        cum = np.cumsum(hits)
        res["MAP"].append(float((hits * cum / (pos + 1)).sum() / len(rel)))
        for k in ks:
            res[f"Recall@{k}"].append(hits[:k].sum() / len(rel))
            dcg = (hits[:k] / np.log2(pos[:k] + 2)).sum()
            ideal = (1.0 / np.log2(np.arange(min(len(rel), k)) + 2)).sum()
            res[f"nDCG@{k}"].append(dcg / ideal)
    return {m: np.asarray(v, dtype=float) for m, v in res.items()}


def evaluate(score_matrix, rel_sets, ks=KS):
    """Mean of each metric over queries that have at least one relevant precedent."""
    pq = per_query_metrics(score_matrix, rel_sets, ks)
    return {m: float(np.nanmean(v)) for m, v in pq.items()}


def print_table(results, metrics=("nDCG@10", "MRR", "MAP", "Recall@10", "Recall@50")):
    width = max(len(n) for n in results) + 2
    print("\n" + "System".ljust(width) + "".join(m.rjust(11) for m in metrics))
    for name, r in results.items():
        print(name.ljust(width) + "".join(f"{r[m]:11.4f}" for m in metrics))


# ------------------------------ Run saving ---------------------------------
def save_run(tag, split, scores, rel_sets, query_ids, topn=TOPN_SAVE, extra=None):
    """Save per-query metrics and the top-n ranking of one system on one split
    to runs/<split>__<tag>.npz (read by stats.py, error_analysis.py, system3/).
    `extra` = additional per-query metric arrays, e.g. {"ORR@10": array}."""
    os.makedirs(RUN_DIR, exist_ok=True)
    pq = per_query_metrics(scores, rel_sets)
    pq.update(extra or {})
    top = np.argsort(-scores, axis=1, kind="stable")[:, :topn].astype(np.int32)
    fname = os.path.join(RUN_DIR, f"{split}__{tag.replace('/', '_')}.npz")
    np.savez_compressed(fname, query_ids=np.asarray([str(q) for q in query_ids]),
                        top=top, **{f"m_{k}": v for k, v in pq.items()})
    return fname


def load_run(split, tag):
    d = np.load(os.path.join(RUN_DIR, f"{split}__{tag.replace('/', '_')}.npz"))
    metrics = {k[2:]: d[k] for k in d.files if k.startswith("m_")}
    return {"query_ids": d["query_ids"], "top": d["top"], "metrics": metrics}


# --------------------------- Data loading ----------------------------------
def pick(cols, preferred):
    for c in preferred:
        if c in cols:
            return c
    return None


def build_relevance(queries, pool_ids, pool_titles, verbose=True):
    """Map each query's relevant precedent ids (or titles as fallback) to pool indices."""
    id2idx = {str(i): k for k, i in enumerate(pool_ids)}
    title2idx = {str(t).strip().lower(): k for k, t in enumerate(pool_titles)} if pool_titles else {}

    def by_ids():
        return [{id2idx[str(i)] for i in (q["relevant_precedent_ids"] or []) if str(i) in id2idx}
                for q in queries]

    def by_titles():
        return [{title2idx[str(t).strip().lower()] for t in (q["relevant_precedents"] or [])
                 if str(t).strip().lower() in title2idx} for q in queries]

    total = sum(len(q["relevant_precedent_ids"] or []) for q in queries) or 1
    a = by_ids()
    cov_ids = sum(len(s) for s in a) / total
    if verbose:
        print(f"Relevant precedents found in pool via ids: {cov_ids:.1%}")
    if cov_ids < 0.5 and title2idx:
        b = by_titles()
        cov_t = sum(len(s) for s in b) / total
        if verbose:
            print(f"... via titles: {cov_t:.1%}")
        if cov_t > cov_ids:
            return b
    return a


def _load_dataset(*args, **kwargs):
    from datasets import load_dataset
    return load_dataset(*args, **kwargs)


def _config_names():
    from datasets import get_dataset_config_names
    return get_dataset_config_names(DATASET)


def load_pool():
    """Return dict with ids, titles, docs, dates of the whole precedent pool."""
    configs = _config_names()
    pool_cfg = POOL_CONFIG or next(
        (c for c in configs if c != QUERY_CONFIG and ("prec" in c.lower() or "case" in c.lower())), None)
    if pool_cfg is None:
        raise SystemExit(f"Could not find the precedent pool config. Set POOL_CONFIG. Configs: {configs}")
    pds = _load_dataset(DATASET, pool_cfg)
    rows, seen, id_col = [], set(), POOL_ID_COL
    for sname in pds:  # use every split: the pool is the full candidate set
        cols = pds[sname].column_names
        id_col = id_col or pick(cols, ["id", "precedent_id", "case_id", "doc_id"])
        for r in pds[sname]:
            key = str(r[id_col])
            if key not in seen:
                seen.add(key)
                rows.append(r)
    cols = list(rows[0].keys())
    text_col = POOL_TEXT_COL or pick(cols, ["text", "content", "judgment"])
    title_col = POOL_TITLE_COL or pick(cols, ["case_title", "title", "name"])
    pool = {
        "ids": [str(r[id_col]) for r in rows],
        "titles": [r[title_col] for r in rows] if title_col else None,
        "docs": [to_text(r[text_col]) for r in rows],
        "dates": np.array([row_date(r) for r in rows], dtype="datetime64[D]"),
    }
    n_dated = int((~np.isnat(pool["dates"])).sum())
    print(f"Pool: {len(rows)} precedents | id={id_col} text={text_col} title={title_col} "
          f"| dated: {n_dated}/{len(rows)}")
    return pool


def load_query_splits():
    qds = _load_dataset(DATASET, QUERY_CONFIG)
    print("Query splits:", {k: len(v) for k, v in qds.items()})
    return qds


def find_split(names, *keys):
    return next((n for n in names if any(k in n.lower() for k in keys)), None)


def main():
    pool = load_pool()
    qds = load_query_splits()
    names = list(qds)
    split = SPLIT or find_split(names, "test") or find_split(names, "dev", "val") or names[-1]
    queries = list(qds[split])
    if MAX_QUERIES:
        queries = queries[:MAX_QUERIES]
    print(f"Using split '{split}' with {len(queries)} queries")

    roles = {r for q in queries[:50] for r in (q.get("rhetorical_roles") or [])}
    print("Rhetorical role labels seen:", sorted(roles)[:20])

    rel_sets = build_relevance(queries, pool["ids"], pool["titles"])
    keep = [i for i, s in enumerate(rel_sets) if s]
    print(f"Queries with >=1 relevant precedent in pool: {len(keep)}/{len(queries)}")
    queries = [queries[i] for i in keep]
    rel_sets = [rel_sets[i] for i in keep]
    qids = [q.get("id", i) for i, q in enumerate(queries)]
    allowed = date_allowed([row_date(q) for q in queries], pool["dates"])

    lexical = {name: BM25(pool["docs"], ngram=ng) for name, ng in BM25_NGRAMS.items()}
    all_results, best_mats = {}, {}
    for mode in QUERY_MODES:
        q_texts = [query_text(q, mode) for q in queries]
        results, mats = {}, {}
        for name, bm in lexical.items():
            mats[name] = bm.scores(q_texts)
        if RUN_DENSE:
            for name in DENSE_MODELS:
                short = short_name(name)
                model = LazyModel(name)
                d_emb = cached_embed(pool["docs"], model, name, "pool")
                q_emb = cached_embed(q_texts, model, name, f"queries_{split}_{mode}")
                mats[f"Dense:{short}"] = q_emb @ d_emb.T
                for lex in HYBRID_LEXICAL:
                    tag = "Hybrid" if lex == "BM25" else f"Hybrid-{lex.split('-')[1]}"
                    mats[f"{tag}:{short}"] = rrf([mats[lex], mats[f"Dense:{short}"]])
        for name in list(mats):
            mats[f"{name} +date"] = date_filter(mats[name], allowed)
        for name, s in mats.items():
            results[name] = evaluate(s, rel_sets)
            save_run(f"S1_{mode}_{name}", split, s, rel_sets, qids)
        print(f"\n=== Query mode: {mode} ({len(q_texts)} queries) ===")
        print_table(results)
        all_results[mode] = results
        if mode == "full":
            best_mats = mats

    best = max(all_results["full"], key=lambda n: all_results["full"][n]["nDCG@10"])
    print(f"\nBest System-1 run on {split} by nDCG@10 (full mode): {best}  "
          f"(for reporting only; selection is done on dev in base2_ilpcsr.py)")
    show_examples(best_mats[best], [q.get("case_title", "") for q in queries],
                  pool["titles"], rel_sets, n=N_EXAMPLES)
    with open("baseline1_results.json", "w") as f:
        json.dump({"split": split, "n_queries": len(queries), "query_modes": list(QUERY_MODES),
                   "results": all_results}, f, indent=2)
    print("\nSaved baseline1_results.json and per-query runs in ./runs")


if __name__ == "__main__":
    main()
