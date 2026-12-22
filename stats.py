"""
Significance testing for the runs saved by base1/base2/system3 (runs/<split>__<tag>.npz).

For every system: mean and 95% bootstrap confidence interval (paired resampling of queries).
For every system vs. a reference: mean difference, its 95% bootstrap CI, and a two-sided
paired randomization (sign-flip) test p-value, with Holm correction across comparisons.

Examples:
  python stats.py                                   # test split, nDCG@10, ref = Hybrid
  python stats.py --ref "S2_full_Doc+Anchor BM25"   # compare everything to Doc+Anchor
  python stats.py --metric MRR --include S2_full_  # only System-2 runs
Writes stats_<split>_<metric>.md and .json.
"""
import argparse
import glob
import json
import os

import numpy as np

RUN_DIR = "runs"


def load_metric(split, metric):
    out, ids = {}, None
    for f in sorted(glob.glob(os.path.join(RUN_DIR, f"{split}__*.npz"))):
        d = np.load(f)
        key = f"m_{metric}"
        if key not in d.files:
            continue
        tag = os.path.basename(f)[len(split) + 2:-4]
        v = d[key]
        if ids is None:
            ids = d["query_ids"]
        elif len(d["query_ids"]) != len(ids) or (d["query_ids"] != ids).any():
            print(f"Skipping {tag}: different query set")
            continue
        out[tag] = v
    return out


def bootstrap_ci(x, n_boot=10000, seed=0, alpha=0.05):
    rng = np.random.default_rng(seed)
    x = x[~np.isnan(x)]
    idx = rng.integers(0, len(x), size=(n_boot, len(x)))
    means = x[idx].mean(1)
    return float(x.mean()), float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def randomization_test(a, b, n_perm=10000, seed=0):
    """Two-sided paired sign-flip test on the per-query differences."""
    rng = np.random.default_rng(seed)
    m = ~(np.isnan(a) | np.isnan(b))
    d = a[m] - b[m]
    obs = abs(d.mean())
    signs = rng.choice([-1.0, 1.0], size=(n_perm, len(d)))
    null = np.abs((signs * d).mean(1))
    return float((1 + (null >= obs - 1e-12).sum()) / (n_perm + 1))


def holm(pvals):
    order = np.argsort(pvals)
    adj = np.empty(len(pvals))
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(pvals) - rank) * pvals[i])
        adj[i] = min(1.0, running)
    return adj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test")
    ap.add_argument("--metric", default="nDCG@10")
    ap.add_argument("--ref", default=None, help="run tag of the reference system "
                    "(default: the System-1 hybrid with the first dense model)")
    ap.add_argument("--include", default="", help="only runs whose tag contains this text")
    ap.add_argument("--boot", type=int, default=10000)
    args = ap.parse_args()

    runs = load_metric(args.split, args.metric)
    if args.include:
        runs = {k: v for k, v in runs.items() if args.include in k or k == args.ref}
    if not runs:
        raise SystemExit("No runs found. Run base1_ilpcsr.py / base2_ilpcsr.py first.")
    ref = args.ref or next((k for k in runs if k.startswith("S2_") and k.endswith("Hybrid (B1)")),
                           next((k for k in runs if "Hybrid" in k and "+date" not in k), list(runs)[0]))
    if ref not in runs:
        raise SystemExit(f"Reference '{ref}' not found. Available: {list(runs)}")

    rows = []
    for tag, v in runs.items():
        mean, lo, hi = bootstrap_ci(v, args.boot)
        row = {"system": tag, "mean": mean, "ci_low": lo, "ci_high": hi, "n": int((~np.isnan(v)).sum())}
        if tag != ref:
            diff = v - runs[ref]
            dm, dlo, dhi = bootstrap_ci(diff, args.boot)
            row.update({"diff_vs_ref": dm, "diff_ci_low": dlo, "diff_ci_high": dhi,
                        "p_value": randomization_test(v, runs[ref], args.boot)})
        rows.append(row)
    comp = [r for r in rows if "p_value" in r]
    for r, p in zip(comp, holm(np.array([r["p_value"] for r in comp]))):
        r["p_holm"] = float(p)

    rows.sort(key=lambda r: -r["mean"])
    md = [f"# {args.metric} on {args.split} (n = {rows[0]['n']} queries), reference: `{ref}`", "",
          "| System | Mean | 95% CI | Diff vs ref | 95% CI of diff | p (Holm) |",
          "|---|---|---|---|---|---|"]
    for r in rows:
        if "p_value" in r:
            sig = " *" if r["p_holm"] < 0.05 else ""
            extra = (f"{r['diff_vs_ref']:+.3f} | [{r['diff_ci_low']:+.3f}, {r['diff_ci_high']:+.3f}] | "
                     f"{r['p_holm']:.4f}{sig}")
        else:
            extra = "(reference) | | "
        md.append(f"| {r['system']} | {r['mean']:.3f} | [{r['ci_low']:.3f}, {r['ci_high']:.3f}] | {extra} |")
    md += ["", "* = significant at 0.05 after Holm correction (paired randomization test, "
           f"{args.boot} sign flips; CIs from {args.boot} paired bootstrap resamples)."]
    name = f"stats_{args.split}_{args.metric.replace('@', 'at')}"
    with open(name + ".md", "w") as f:
        f.write("\n".join(md) + "\n")
    with open(name + ".json", "w") as f:
        json.dump({"reference": ref, "metric": args.metric, "split": args.split, "rows": rows}, f, indent=2)
    print("\n".join(md))
    print(f"\nSaved {name}.md / .json")


if __name__ == "__main__":
    main()
