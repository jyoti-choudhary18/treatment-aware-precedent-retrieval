"""
Baseline 2 (System 2): citation-aware precedent retrieval on IL-PCSR

Uses ONLY the train split's citation links to build citation signals, tunes
hyperparameters on dev, SELECTS the best system on dev, and reports test (no leakage).

Systems (each in three versions):
  static  : citation signals from all train cases (the original setting)
  +date   : static, plus candidates dated after the query are removed
  [TR]    : time-respecting. Citation signals only use train cases decided
            BEFORE the query (as in real use, later citing cases do not exist yet),
            plus the date filter.

  BM25               text-only baseline (System 1)
  BM25+Prior         BM25 + popularity prior (log of how often train cases cite a precedent)
  CiteKNN            most similar TRAIN cases vote for the precedents they cite
  Doc+Anchor BM25    precedent text enriched with text of train cases that cite it
  RRF(...)           fusions, including with the Baseline-1 hybrid

Outputs:
  baseline2_results.json             dev + test metrics, tuned params, dev-selected systems
  runs/<split>__S2_<system>.npz      per-query metrics + top-100 ranking (stats.py, error_analysis.py)
  runs/scores_<split>__<system>.npy  full score matrix of the dev-selected systems (system3/)
  runs/meta_<split>.json             query ids, dates, titles, cold-start info

Needs base1_ilpcsr.py in the same folder. Run:  python base2_ilpcsr.py
"""
import json
import os

import numpy as np
import scipy.sparse as sp

from base1_ilpcsr import (BM25, BM25_NGRAMS, DENSE_MODELS, RUN_DIR, LazyModel,
                          build_relevance, cached_embed, date_allowed, date_filter,
                          evaluate, find_split, load_pool, load_query_splits, minmax,
                          print_table, query_text, row_date, rrf, save_run, short_name)

# ----------------------------- SETTINGS ------------------------------------
MAX_TEST = None         # None = all 627 test queries (was 300)
MAX_DEV = None          # None = all dev queries (used for tuning AND system selection)
QUERY_MODE = "full"     # "facts" to run the facts-only ablation of System 2
LAMBDAS = (0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0)   # weight of the popularity prior
NEIGHBOURS = (1, 2, 3, 5, 10, 30, 50)            # K for CiteKNN (grid widened below 5)
MAX_CITERS = 5          # citing train cases appended per precedent (anchor docs)
ANCHOR_WORDS = 800      # words kept from each citing case
TUNE_METRIC = "nDCG@10"
USE_DENSE = True        # also fuse with the Baseline-1 hybrid (uses cached embeddings)
DENSE_FOR_HYBRID = DENSE_MODELS[0]   # which dense model the hybrid uses
MAX_TRAIN = None        # e.g. 2000 if you run out of RAM (lowers citation coverage)
TEMPORAL = True         # build +date and [TR] variants when dates are available
LEX_CANDIDATES = ("BM25", "BM25-2g", "BM25-3g", "BM25-5g")  # lexical variants compared on dev
YEAR_BUCKET = 5         # [TR] anchor/prior indexes are rebuilt per bucket of query years;
                        # cutoff = 1 Jan of the bucket's first year (conservative)
# ---------------------------------------------------------------------------


def citation_matrix(rel_sets, n_pool):
    """Binary matrix: row = train case, column = precedent it cites."""
    rows, cols = [], []
    for i, rs in enumerate(rel_sets):
        for j in rs:
            rows.append(i)
            cols.append(j)
    return sp.csr_matrix((np.ones(len(rows), np.float32), (rows, cols)),
                         shape=(len(rel_sets), n_pool))


def knn_cite_scores(q2q, cite, k):
    """Score precedents by the similarity-weighted votes of the k most similar train
    cases. Entries of q2q < 0 mark train cases that may not be used (time-respecting)."""
    n_q, n_train = q2q.shape
    k = min(k, n_train)
    idx = np.argpartition(-q2q, k - 1, axis=1)[:, :k]
    w = np.clip(np.take_along_axis(q2q, idx, 1), 0, None)
    w = w / (w.max(1, keepdims=True) + 1e-9)
    rows = np.repeat(np.arange(n_q), k)
    wmat = sp.csr_matrix((w.ravel(), (rows, idx.ravel())), shape=(n_q, n_train))
    return (wmat @ cite).toarray()


def build_anchor_docs(train_texts, train_rel, n_pool, use=None,
                      max_citers=MAX_CITERS, max_words=ANCHOR_WORDS):
    """For each precedent: concatenated (truncated) text of train cases that cite it.
    `use` (bool array over train) restricts which train cases may contribute."""
    trunc = [" ".join(t.split()[:max_words]) for t in train_texts]
    citers = [[] for _ in range(n_pool)]
    for ti, rs in enumerate(train_rel):
        if use is not None and not use[ti]:
            continue
        for p in rs:
            citers[p].append(ti)
    return [" ".join(trunc[t] for t in c[:max_citers]) for c in citers]


def popularity_prior(cite_sub):
    indeg = np.asarray(cite_sub.sum(0)).ravel()
    prior = np.log1p(indeg)
    return prior / (prior.max() + 1e-9), indeg


class CitationSignals:
    """Citation signals built from all train cases. lex/knn/anchor n-grams are chosen on dev."""

    def __init__(self, pool_docs, train_texts, train_rel, lex_ngram=(1, 1), knn_ngram=(1, 1),
                 anchor_ngram=(1, 1), bm_pool=None, bm_train=None):
        self.n_pool = len(pool_docs)
        self.pool_docs = pool_docs
        self.train_texts, self.train_rel = train_texts, train_rel
        self.anchor_ngram = anchor_ngram
        self.cite = citation_matrix(train_rel, self.n_pool)
        self.prior, self.indeg = popularity_prior(self.cite)
        self.bm_pool = bm_pool or BM25(pool_docs, ngram=lex_ngram)
        self.bm_train = bm_train or BM25(train_texts, ngram=knn_ngram)
        anchors = build_anchor_docs(train_texts, train_rel, self.n_pool)
        self.bm_anchor = BM25([d + " " + a for d, a in zip(pool_docs, anchors)], ngram=anchor_ngram)

    def raw(self, texts):
        return self.bm_pool.scores(texts), self.bm_train.scores(texts), self.bm_anchor.scores(texts)


def time_respecting_scores(sig, texts, q_dates, train_dates, q2q, lam, k):
    """[TR] versions of Prior, CiteKNN and Doc+Anchor: only train cases decided before
    the query may contribute. Anchor and prior indexes are rebuilt per YEAR_BUCKET."""
    n_q = len(texts)
    q_dates = np.asarray(q_dates, dtype="datetime64[D]")
    train_dates = np.asarray(train_dates, dtype="datetime64[D]")

    # CiteKNN: mask train neighbours that are not strictly earlier than the query
    usable = train_dates[None, :] < q_dates[:, None]
    usable |= np.isnat(q_dates)[:, None]          # undated query: no restriction
    usable &= ~np.isnat(train_dates)[None, :] | np.isnat(q_dates)[:, None]
    knn = knn_cite_scores(np.where(usable, q2q, -1.0), sig.cite, k)

    prior_s = np.zeros((n_q, sig.n_pool), np.float32)
    anc = np.zeros((n_q, sig.n_pool), np.float32)
    years = np.array([d.astype(object).year if not np.isnat(d) else -1 for d in q_dates])
    buckets = np.where(years >= 0, years - years % YEAR_BUCKET, -1)
    cited_before = np.zeros((n_q, sig.n_pool), bool)
    for b in sorted(set(buckets.tolist())):
        qi = np.where(buckets == b)[0]
        if b < 0:  # undated queries: fall back to the static signals
            use = np.ones(len(sig.train_texts), bool)
        else:
            cutoff = np.datetime64(f"{b:04d}-01-01")
            use = (~np.isnat(train_dates)) & (train_dates < cutoff)
        cite_sub = sig.cite.multiply(use[:, None].astype(np.float32)).tocsr()
        prior_b, indeg_b = popularity_prior(cite_sub)
        if use.any():
            anchors = build_anchor_docs(sig.train_texts, sig.train_rel, sig.n_pool, use=use)
            bm_anchor = BM25([d + " " + a for d, a in zip(sig.pool_docs, anchors)], ngram=sig.anchor_ngram)
            anc[qi] = bm_anchor.scores([texts[i] for i in qi])
        else:  # nothing decided before the cutoff: anchors are just the documents
            anc[qi] = sig.bm_pool.scores([texts[i] for i in qi])
        prior_s[qi] = prior_b[None, :]
        cited_before[qi] = indeg_b[None, :] > 0
        print(f"  [TR] bucket {b}: {len(qi)} queries, {int(use.sum())} usable train cases")
    return knn, prior_s, anc, cited_before


def build_systems(sig, texts, dense, lam, k, q_dates=None, pool_dates=None,
                  train_dates=None, temporal=False):
    bm, q2q, anc = sig.raw(texts)
    knn = knn_cite_scores(q2q, sig.cite, k) + 1e-6 * minmax(bm)  # BM25 breaks ties
    systems = {
        "BM25": bm,
        "BM25+Prior": minmax(bm) + lam * sig.prior[None, :],
        f"CiteKNN(K={k})": knn,
        "Doc+Anchor BM25": anc,
        "RRF(BM25,KNN)": rrf([bm, knn]),
        "RRF(BM25,KNN,Anc)": rrf([bm, knn, anc]),
    }
    hyb = None
    if dense is not None:
        hyb = rrf([bm, dense])
        systems["Hybrid (B1)"] = hyb
        systems["RRF(Hybrid,KNN)"] = rrf([hyb, knn])
        systems["RRF(Hybrid,KNN,Anc)"] = rrf([hyb, knn, anc])
    extra = {}
    if temporal:
        allowed = date_allowed(q_dates, pool_dates)
        for name in list(systems):
            systems[f"{name} +date"] = date_filter(systems[name], allowed)
        knn_t, prior_t, anc_t, cited_before = time_respecting_scores(
            sig, texts, q_dates, train_dates, q2q, lam, k)
        knn_t = knn_t + 1e-6 * minmax(bm)
        tr = {
            "BM25+Prior": minmax(bm) + lam * prior_t,
            f"CiteKNN(K={k})": knn_t,
            "Doc+Anchor BM25": anc_t,
            "RRF(BM25,KNN)": rrf([bm, knn_t]),
            "RRF(BM25,KNN,Anc)": rrf([bm, knn_t, anc_t]),
        }
        if hyb is not None:
            tr["RRF(Hybrid,KNN)"] = rrf([hyb, knn_t])
            tr["RRF(Hybrid,KNN,Anc)"] = rrf([hyb, knn_t, anc_t])
        for name, s in tr.items():
            systems[f"{name} [TR]"] = date_filter(s, allowed)
        extra["cited_before"] = cited_before
    return systems, extra


def tune(sig, dev_texts, dev_rel):
    dev_bm, dev_q2q, _ = sig.raw(dev_texts)
    by_l = {l: evaluate(minmax(dev_bm) + l * sig.prior[None, :], dev_rel)[TUNE_METRIC]
            for l in LAMBDAS}
    by_k = {k: evaluate(knn_cite_scores(dev_q2q, sig.cite, k) + 1e-6 * minmax(dev_bm),
                        dev_rel)[TUNE_METRIC] for k in NEIGHBOURS}
    best_l, best_k = max(by_l, key=by_l.get), max(by_k, key=by_k.get)
    print(f"Dev {TUNE_METRIC} by lambda: {by_l}")
    print(f"Dev {TUNE_METRIC} by K:      {by_k}")
    print(f"Tuned on dev: lambda={best_l}, K={best_k}")
    if best_k == min(NEIGHBOURS) or best_k == max(NEIGHBOURS):
        print("  Note: best K is at the edge of the grid; consider widening NEIGHBOURS.")
    return best_l, best_k, by_l, by_k


# --------------------------- Data loading ----------------------------------
def main():
    pool = load_pool()
    pool_docs, pool_ids, pool_titles = pool["docs"], pool["ids"], pool["titles"]
    qds = load_query_splits()
    names = list(qds)
    tr_n, dv_n, te_n = (find_split(names, "train"), find_split(names, "dev", "val"),
                        find_split(names, "test"))
    if not tr_n or not te_n:
        raise SystemExit(f"Could not find train/test splits in {names}")
    train, test = list(qds[tr_n]), list(qds[te_n])
    if MAX_TEST:
        test = test[:MAX_TEST]
    if MAX_TRAIN:
        train = train[:MAX_TRAIN]
    if dv_n:
        dev = list(qds[dv_n])
        if MAX_DEV:
            dev = dev[:MAX_DEV]
    else:
        print("No dev split found: holding out the last 600 cases of train for tuning")
        dev, train = train[-600:], train[:-600]

    # Safety: never let a dev/test case sit inside the train graph
    if "id" in train[0]:
        held = {str(r["id"]) for r in dev + test}
        before = len(train)
        train = [r for r in train if str(r["id"]) not in held]
        print(f"Removed {before - len(train)} train cases that overlap with dev/test")

    def prep(rs, drop_empty):
        texts = [query_text(r, QUERY_MODE) for r in rs]
        rel = build_relevance(rs, pool_ids, pool_titles, verbose=False)
        if drop_empty:
            keep = [i for i, s in enumerate(rel) if s]
            rs = [rs[i] for i in keep]
            texts, rel = [texts[i] for i in keep], [rel[i] for i in keep]
        dates = np.array([row_date(r) for r in rs], dtype="datetime64[D]")
        ids = [str(r.get("id", i)) for i, r in enumerate(rs)]
        titles = [r.get("case_title", "") for r in rs]
        return {"texts": texts, "rel": rel, "dates": dates, "ids": ids, "titles": titles}

    tr, dv, te = prep(train, False), prep(dev, True), prep(test, True)
    print(f"train={len(tr['texts'])} dev={len(dv['texts'])} test={len(te['texts'])}")

    temporal = TEMPORAL and (~np.isnat(pool["dates"])).any() and (~np.isnat(te["dates"])).any()
    if TEMPORAL and not temporal:
        print("Dates missing in pool or queries: +date and [TR] variants are skipped.")
    if temporal:
        later = [(pool["dates"][j] > te["dates"][i])
                 for i, rs in enumerate(te["rel"]) for j in rs
                 if not np.isnat(pool["dates"][j]) and not np.isnat(te["dates"][i])]
        print(f"Data check: test relevant pairs where the precedent is dated AFTER the "
              f"query: {np.mean(later):.2%} (should be ~0)")
        print(f"Undated: train {np.isnat(tr['dates']).sum()}, dev {np.isnat(dv['dates']).sum()}, "
              f"test {np.isnat(te['dates']).sum()}, pool {np.isnat(pool['dates']).sum()}")

    # ---- choose lexical n-grams on DEV ----
    lex_models = {n: BM25(pool_docs, ngram=BM25_NGRAMS[n]) for n in LEX_CANDIDATES}
    lex_dev = {n: evaluate(m.scores(dv["texts"]), dv["rel"])[TUNE_METRIC] for n, m in lex_models.items()}
    best_lex = max(lex_dev, key=lex_dev.get)
    print(f"Dev {TUNE_METRIC} by lexical variant: {lex_dev} -> {best_lex}")
    cite_tmp = citation_matrix(tr["rel"], len(pool_docs))
    knn_dev, train_models = {}, {}
    for n in dict.fromkeys(("BM25", best_lex)):
        train_models[n] = BM25(tr["texts"], ngram=BM25_NGRAMS[n])
        q2q = train_models[n].scores(dv["texts"])
        for k in NEIGHBOURS:
            knn_dev[(n, k)] = evaluate(knn_cite_scores(q2q, cite_tmp, k), dv["rel"])[TUNE_METRIC]
    best_knn_lex = max(knn_dev, key=knn_dev.get)[0]
    print(f"Dev {TUNE_METRIC} of CiteKNN by (similarity, K): best {max(knn_dev, key=knn_dev.get)}")
    anchors_all = build_anchor_docs(tr["texts"], tr["rel"], len(pool_docs))
    anc_dev = {}
    for n in dict.fromkeys(("BM25", best_lex)):
        bm = BM25([d + " " + a for d, a in zip(pool_docs, anchors_all)], ngram=BM25_NGRAMS[n])
        anc_dev[n] = evaluate(bm.scores(dv["texts"]), dv["rel"])[TUNE_METRIC]
    best_anc_lex = max(anc_dev, key=anc_dev.get)
    print(f"Dev {TUNE_METRIC} of Doc+Anchor by n-gram: {anc_dev} -> {best_anc_lex}")

    sig = CitationSignals(pool_docs, tr["texts"], tr["rel"], lex_ngram=BM25_NGRAMS[best_lex],
                          knn_ngram=BM25_NGRAMS[best_knn_lex], anchor_ngram=BM25_NGRAMS[best_anc_lex],
                          bm_pool=lex_models[best_lex], bm_train=train_models[best_knn_lex])
    cited = sig.indeg > 0
    pairs = [j for rs in te["rel"] for j in rs]
    ceiling = float(np.mean([cited[j] for j in pairs])) if pairs else 0.0
    print(f"Test relevant precedents cited >=1 time in train: {ceiling:.1%} "
          f"(ceiling for citation-only signals)")

    lam, k, by_l, by_k = tune(sig, dv["texts"], dv["rel"])

    def dense_scores(texts, split):
        if not USE_DENSE:
            return None
        model = LazyModel(DENSE_FOR_HYBRID)
        d_emb = cached_embed(pool_docs, model, DENSE_FOR_HYBRID, "pool")
        q_emb = cached_embed(texts, model, DENSE_FOR_HYBRID, f"queries_{split}_{QUERY_MODE}")
        return q_emb @ d_emb.T

    out = {"params": {"lambda": lam, "K": k, "train_cases": len(tr["texts"]),
                      "lexical": best_lex, "knn_similarity": best_knn_lex, "anchor_ngram": best_anc_lex,
                      "dev_lexical": lex_dev, "dev_anchor": anc_dev,
                      "cold_start_ceiling": ceiling, "query_mode": QUERY_MODE,
                      "hybrid_dense_model": short_name(DENSE_FOR_HYBRID) if USE_DENSE else None,
                      "dev_by_lambda": by_l, "dev_by_K": by_k},
           "n_dev": len(dv["texts"]), "n_test": len(te["texts"])}
    sel_scores = {}
    for split, d in (("dev", dv), ("test", te)):
        print(f"\n--- building systems on {split} ---")
        dense = dense_scores(d["texts"], split)
        systems, extra = build_systems(sig, d["texts"], dense, lam, k,
                                       d["dates"], pool["dates"], tr["dates"], temporal)
        for n, m in lex_models.items():   # every lexical variant, for the comparison table
            if n != best_lex:
                systems[f"Lexical {n}"] = m.scores(d["texts"])
        if dense is not None and best_lex != "BM25":
            systems["Hybrid unigram (B1)"] = rrf([lex_models["BM25"].scores(d["texts"]), dense])
        res = {}
        for name, s in systems.items():
            res[name] = evaluate(s, d["rel"])
            save_run(f"S2_{QUERY_MODE}_{name}", split, s, d["rel"], d["ids"])
        out[f"{split}_results"] = res
        print(f"\n=== {split} ({len(d['texts'])} queries) ===")
        print_table(res)
        sel_scores[split] = systems
        # per-query cold-start info for error analysis
        cb = extra.get("cited_before")
        meta = {
            "query_ids": d["ids"], "titles": d["titles"],
            "dates": [str(x) for x in d["dates"]],
            "rel": [sorted(int(j) for j in rs) for rs in d["rel"]],
            "n_rel_cited_in_train": [int(sum(cited[j] for j in rs)) for rs in d["rel"]],
            "n_rel_cited_before_query": ([int(sum(cb[i, j] for j in rs)) for i, rs in enumerate(d["rel"])]
                                         if cb is not None else None),
            "pool_ids": pool_ids, "pool_titles": pool_titles,
            "pool_dates": [str(x) for x in pool["dates"]],
        }
        with open(os.path.join(RUN_DIR, f"meta_{split}.json"), "w") as f:
            json.dump(meta, f)

    # ---- select on DEV (not test) ----
    dev_res = out["dev_results"]
    static = [n for n in dev_res if not n.endswith(("+date", "[TR]"))]
    selected = {"static": max(static, key=lambda n: dev_res[n][TUNE_METRIC])}
    # time-respecting candidates: [TR] citation systems + date-filtered text-only systems
    tr_names = [n for n in dev_res if n.endswith("[TR]")
                or n in ("BM25 +date", "Hybrid (B1) +date")]
    if tr_names:
        selected["time_respecting"] = max(tr_names, key=lambda n: dev_res[n][TUNE_METRIC])
    out["selected_on_dev"] = selected
    for kind, name in selected.items():
        t = out["test_results"][name]
        print(f"\nSelected on dev ({kind}): {name}  ->  test {TUNE_METRIC} = {t[TUNE_METRIC]:.4f}")
        for split in ("dev", "test"):
            np.save(os.path.join(RUN_DIR, f"scores_{split}__{kind}.npy"),
                    sel_scores[split][name].astype(np.float32))
    with open(os.path.join(RUN_DIR, "selected.json"), "w") as f:
        json.dump({"selected": selected, "query_mode": QUERY_MODE}, f, indent=2)

    with open("baseline2_results.json", "w") as f:
        json.dump(out, f, indent=2)
    print("\nSaved baseline2_results.json and runs/ (per-query metrics, rankings, scores)")


if __name__ == "__main__":
    main()
