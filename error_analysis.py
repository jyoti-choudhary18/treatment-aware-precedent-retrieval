"""
Error analysis of the saved runs (after base2_ilpcsr.py).

1. nDCG@10 by "cold-start" bucket: are the query's relevant precedents cited in train?
     all cited / some cited / none cited
2. nDCG@10 by number of relevant precedents per query.
3. Where citation signals help or hurt most vs. the text hybrid, with titles and the
   top-5 of both systems (qualitative examples for the paper and slides).

Run:  python error_analysis.py [--split test] [--text "S2_full_Hybrid (B1)"]
                               [--cite "S2_full_Doc+Anchor BM25"]
Writes error_analysis_<split>.md
"""
import argparse
import json
import os

import numpy as np

from base1_ilpcsr import RUN_DIR, load_run, safe


def bucket_table(runs, labels, buckets, metric="nDCG@10"):
    lines = ["| Bucket | Queries | " + " | ".join(labels) + " |",
             "|---|---|" + "---|" * len(labels)]
    for b in buckets:
        name, mask = b
        if mask.sum() == 0:
            continue
        vals = [f"{np.nanmean(runs[l]['metrics'][metric][mask]):.3f}" for l in labels]
        lines.append(f"| {name} | {int(mask.sum())} | " + " | ".join(vals) + " |")
    return lines


def topk_lines(run, qi, rel, pool_titles, k=5):
    out = []
    for r, d in enumerate(run["top"][qi][:k], 1):
        tag = "**HIT**" if int(d) in rel else "miss"
        out.append(f"    {r}. [{tag}] {safe(pool_titles[int(d)])[:90]}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test")
    ap.add_argument("--mode", default="full")
    ap.add_argument("--text", default=None, help="text-only run tag (default: S2 hybrid or BM25)")
    ap.add_argument("--cite", default=None, help="citation-aware run tag (default: Doc+Anchor)")
    ap.add_argument("--n", type=int, default=3, help="examples per direction")
    args = ap.parse_args()

    with open(os.path.join(RUN_DIR, f"meta_{args.split}.json")) as f:
        meta = json.load(f)
    p = f"S2_{args.mode}_"
    available = {f[len(args.split) + 2:-4] for f in os.listdir(RUN_DIR)
                 if f.startswith(args.split + "__") and f.endswith(".npz")}
    text_tag = args.text or next(t for t in (p + "Hybrid (B1)", p + "BM25") if t in available)
    cite_tag = args.cite or p + "Doc+Anchor BM25"
    knn_tag = next((t for t in sorted(available) if t.startswith(p + "CiteKNN") and t.endswith(")")), None)
    labels = [t for t in (p + "BM25", text_tag, knn_tag, cite_tag) if t and t in available]
    labels = list(dict.fromkeys(labels))
    runs = {l: load_run(args.split, l) for l in labels}

    rel = [set(r) for r in meta["rel"]]
    n_rel = np.array([len(r) for r in rel])
    n_cited = np.array(meta["n_rel_cited_in_train"])
    md = [f"# Error analysis ({args.split}, {len(rel)} queries)", "",
          f"Text system: `{text_tag}`; citation system: `{cite_tag}`.", "",
          "## nDCG@10 by whether the relevant precedents were cited in train", ""]
    md += bucket_table(runs, labels, [
        ("All relevant cited in train", n_cited == n_rel),
        ("Some cited", (n_cited > 0) & (n_cited < n_rel)),
        ("None cited (cold start)", n_cited == 0)])
    md += ["", "## nDCG@10 by number of relevant precedents", ""]
    md += bucket_table(runs, labels, [
        ("1", n_rel == 1), ("2-3", (n_rel >= 2) & (n_rel <= 3)),
        ("4-7", (n_rel >= 4) & (n_rel <= 7)), ("8+", n_rel >= 8)])

    diff = runs[cite_tag]["metrics"]["nDCG@10"] - runs[text_tag]["metrics"]["nDCG@10"]
    md += ["", f"Citation system better on {int((diff > 0).sum())} queries, worse on "
           f"{int((diff < 0).sum())}, tied on {int((diff == 0).sum())}.", ""]
    for title, order in (("Citation signals help most", np.argsort(-diff)),
                         ("Citation signals hurt most", np.argsort(diff))):
        md += [f"## {title}", ""]
        for qi in order[:args.n]:
            md += [f"**{safe(meta['titles'][qi])}** ({meta['dates'][qi]}), "
                   f"{n_rel[qi]} relevant, {n_cited[qi]} of them cited in train; "
                   f"nDCG@10 text {runs[text_tag]['metrics']['nDCG@10'][qi]:.3f} vs citation "
                   f"{runs[cite_tag]['metrics']['nDCG@10'][qi]:.3f}", "",
                   "  Text system top 5:"] + topk_lines(runs[text_tag], qi, rel[qi], meta["pool_titles"]) + \
                  ["  Citation system top 5:"] + topk_lines(runs[cite_tag], qi, rel[qi], meta["pool_titles"]) + [""]
    out = f"error_analysis_{args.split}.md"
    with open(out, "w") as f:
        f.write("\n".join(md) + "\n")
    print("\n".join(md))
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
