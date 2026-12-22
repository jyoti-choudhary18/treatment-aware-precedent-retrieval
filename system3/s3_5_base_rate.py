"""
Step 5: feasibility check for H3. Do this BEFORE building more of System 3.

Counts, for the System-2 ranking:
  - share of top-k results that were overruled before the query date (overruled-result rate)
  - number of queries with at least one such result in the top k ("affected queries")
  - share of GROUND-TRUTH relevant precedents that were overruled before the query
    (courts cite overruled cases, e.g. to note the overruling; demoting them can cost nDCG)

Run:  python system3/s3_5_base_rate.py [--k 10] [--include-unverified]
"""
import argparse

import numpy as np

from s3_common import default_kind, event_matrices, load_events, load_meta, load_scores, orr_at_k


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--kind", default=None)
    ap.add_argument("--include-unverified", action="store_true",
                    help="also count overrulings the LLM found but no human checked yet")
    args = ap.parse_args()
    kind = args.kind or default_kind()
    events = load_events(only_verified_negative=not args.include_unverified)
    print(f"System 2 run: {kind}; overruling events counted: "
          f"{'LLM + human' if args.include_unverified else 'human-verified only'}")
    for split in ("dev", "test"):
        meta = load_meta(split)
        s = load_scores(split, kind)
        over, _, _ = event_matrices(events, meta["dates"], s.shape[1])
        orr = orr_at_k(s, over, args.k)
        affected = orr > 0
        rel_pairs = [(i, j) for i, rs in enumerate(meta["rel"]) for j in rs]
        rel_over = np.mean([over[i, j] for i, j in rel_pairs]) if rel_pairs else 0.0
        print(f"\n[{split}] {len(orr)} queries")
        print(f"  Overruled-result rate @{args.k}: {orr.mean():.4f} "
              f"({int(round(orr.sum() * args.k))} overruled results in all top-{args.k} lists)")
        print(f"  Affected queries (>=1 overruled result in top {args.k}): {int(affected.sum())} "
              f"({affected.mean():.1%})")
        print(f"  Relevant (cited) precedents already overruled at query time: {rel_over:.2%}")
    print("""
How to read this:
  * Affected test queries >= ~30: H3 can be tested on the normal test set; report ORR on
    all queries AND on the affected subset.
  * Fewer than ~30: the effect cannot be measured reliably on random queries. Build a
    targeted stress-test set (queries on points of law with known overrulings) and/or move
    to Plan B (treatment classification, system3/planb_treatment_clf.py).
  * If many RELEVANT precedents are overruled at query time, demoting overruled cases will
    lower nDCG; report both nDCG and ORR, and prefer a soft penalty (alpha tuned on dev).""")


if __name__ == "__main__":
    main()
