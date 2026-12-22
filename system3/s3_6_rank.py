"""
Step 6: System 3 = System 2 + treatment and legal-history signals (tests H3).

  S3(q, d) = minmax(S2)(q, d)
             - alpha * O(q, d)                       O = 1 if d was overruled before q's date
             + beta  * log(1 + F(q, d)) / norm        F = # judgments before q that followed d
             - gamma * log(1 + D(q, d)) / norm        D = # judgments before q that distinguished d

Only treatment by judgments dated BEFORE the query counts (no future information).
Overrulings count only if a human verified them (use --include-unverified to change).

Tuning on dev:
  alpha: smallest overruled-result rate (ORR@10) whose nDCG@10 loss vs System 2 is <= --tol
  beta, gamma: best nDCG@10
Ablation (each signal added on its own, then all together) is reported on dev and test,
with ORR@10 on all queries and on the affected queries (>= 1 overruled result in S2 top 10).
An "oracle filter" that removes every overruled candidate is shown as a reference point.

Per-query runs are saved as runs/<split>__S3_*.npz, so stats.py works on them:
  python stats.py --include S3_ --ref S3_System2 --metric nDCG@10
  python stats.py --include S3_ --ref S3_System2 --metric ORR@10

Run:  python system3/s3_6_rank.py [--tol 0.005]
"""
import argparse
import json
import os

import numpy as np

from s3_common import (ROOT, default_kind, event_matrices, load_events, load_meta, load_scores,
                       orr_at_k)
from base1_ilpcsr import evaluate, minmax, print_table, save_run

ALPHAS = (0.0, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0)
BETAS = (0.0, 0.02, 0.05, 0.1, 0.2)
GAMMAS = (0.0, 0.02, 0.05, 0.1, 0.2)
K = 10


def s3_scores(s2, over, fol, dis, a, b, g):
    nf = np.log1p(fol)
    nd = np.log1p(dis)
    nf = nf / (nf.max() + 1e-9)
    nd = nd / (nd.max() + 1e-9)
    return minmax(s2) - a * over + b * nf - g * nd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", default=None)
    ap.add_argument("--tol", type=float, default=0.005, help="max nDCG@10 loss on dev for alpha")
    ap.add_argument("--include-unverified", action="store_true")
    args = ap.parse_args()
    kind = args.kind or default_kind()
    events = load_events(only_verified_negative=not args.include_unverified)

    data = {}
    for split in ("dev", "test"):
        meta = load_meta(split)
        s2 = load_scores(split, kind)
        over, fol, dis = event_matrices(events, meta["dates"], s2.shape[1])
        rel = [set(r) for r in meta["rel"]]
        data[split] = dict(meta=meta, s2=s2, over=over, fol=fol, dis=dis, rel=rel,
                           affected=orr_at_k(s2, over, K) > 0)

    d = data["dev"]
    base = evaluate(minmax(d["s2"]), d["rel"])["nDCG@10"]
    # alpha: lowest ORR within the nDCG tolerance
    best_a, best_orr = 0.0, orr_at_k(d["s2"], d["over"], K).mean()
    for a in ALPHAS:
        s = s3_scores(d["s2"], d["over"], d["fol"], d["dis"], a, 0, 0)
        nd, orr = evaluate(s, d["rel"])["nDCG@10"], orr_at_k(s, d["over"], K).mean()
        print(f"  dev alpha={a}: nDCG@10={nd:.4f} ORR@10={orr:.4f}")
        if base - nd <= args.tol and orr < best_orr - 1e-12:
            best_a, best_orr = a, orr
    best_b = max(BETAS, key=lambda b: evaluate(s3_scores(d["s2"], d["over"], d["fol"], d["dis"], 0, b, 0),
                                               d["rel"])["nDCG@10"])
    best_g = max(GAMMAS, key=lambda g: evaluate(s3_scores(d["s2"], d["over"], d["fol"], d["dis"], 0, 0, g),
                                                d["rel"])["nDCG@10"])
    print(f"Tuned on dev: alpha={best_a}, beta={best_b}, gamma={best_g} (nDCG tolerance {args.tol})")

    configs = {
        "S3_System2": (0, 0, 0),
        "S3_+overruled": (best_a, 0, 0),
        "S3_+followed": (0, best_b, 0),
        "S3_+distinguished": (0, 0, best_g),
        "S3_full": (best_a, best_b, best_g),
    }
    out = {"params": {"alpha": best_a, "beta": best_b, "gamma": best_g, "tol": args.tol,
                      "system2_run": kind, "only_verified_overruled": not args.include_unverified}}
    for split, d in data.items():
        res = {}
        systems = {n: s3_scores(d["s2"], d["over"], d["fol"], d["dis"], *c) for n, c in configs.items()}
        systems["S3_oracle_filter"] = np.where(d["over"], -10.0, minmax(d["s2"]))
        for name, s in systems.items():
            orr = orr_at_k(s, d["over"], K)
            r = evaluate(s, d["rel"])
            r["ORR@10"] = float(orr.mean())
            r["ORR@10_affected"] = float(orr[d["affected"]].mean()) if d["affected"].any() else float("nan")
            if d["affected"].any():
                sub = [x if m else set() for x, m in zip(d["rel"], d["affected"])]
                r["nDCG@10_affected"] = evaluate(s, sub)["nDCG@10"]
            res[name] = r
            save_run(name, split, s, d["rel"], d["meta"]["query_ids"], extra={"ORR@10": orr})
        out[split] = res
        out[f"{split}_n_affected"] = int(d["affected"].sum())
        print(f"\n=== {split}: {len(d['rel'])} queries, {int(d['affected'].sum())} affected ===")
        print_table(res, metrics=("nDCG@10", "MRR", "Recall@10", "ORR@10", "ORR@10_affected"))
    path = os.path.join(ROOT, "system3_results.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved {path} and runs/{{dev,test}}__S3_*.npz (use stats.py for significance).")


if __name__ == "__main__":
    main()
