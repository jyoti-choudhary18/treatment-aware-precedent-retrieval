"""
Step 1: which precedents need a legal status?

Only precedents that System 2 puts in the top-k for some dev or test query can change
the overruled-result rate or nDCG@10, so we label those (not all 3,183).
Also adds every ground-truth relevant precedent of dev/test (needed for the
"are relevant precedents overruled?" check in step 5).

Run (after base2_ilpcsr.py):  python system3/s3_1_candidates.py [--k 10]
Writes system3/data/candidates.csv sorted by how often each precedent appears
(so a limited budget covers the most frequent ones first).
"""
import argparse
from collections import Counter

import numpy as np

from s3_common import CANDIDATES, default_kind, load_meta, load_scores, write_csv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--kind", default=None, help="time_respecting | static")
    args = ap.parse_args()
    kind = args.kind or default_kind()

    count_top, count_rel = Counter(), Counter()
    meta = None
    for split in ("dev", "test"):
        meta = load_meta(split)
        s = load_scores(split, kind)
        top = np.argsort(-s, axis=1, kind="stable")[:, :args.k]
        count_top.update(top.ravel().tolist())
        for rs in meta["rel"]:
            count_rel.update(rs)

    idx = sorted(set(count_top) | set(count_rel),
                 key=lambda d: (-count_top[d], -count_rel[d]))
    rows = [{"pool_idx": d, "pool_id": meta["pool_ids"][d], "title": meta["pool_titles"][d],
             "date": meta["pool_dates"][d], "times_in_top_k": count_top[d],
             "times_relevant": count_rel[d]} for d in idx]
    write_csv(CANDIDATES, rows)
    in_top = sum(1 for d in idx if count_top[d])
    print(f"System 2 run used: {kind}")
    print(f"{len(rows)} candidate precedents ({in_top} appear in a top-{args.k}, "
          f"{len(rows) - in_top} only as ground truth). Saved {CANDIDATES}")
    cum = np.cumsum([count_top[d] for d in idx]) / max(1, sum(count_top.values()))
    for share in (0.5, 0.8, 0.9):
        n = int(np.searchsorted(cum, share) + 1)
        print(f"  The most frequent {n} precedents cover {share:.0%} of all top-{args.k} slots")


if __name__ == "__main__":
    main()
