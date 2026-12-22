"""
Step 4: human verification of the LLM labels, agreement, and the final legal-status table.

  python system3/s3_4_verify.py export [--sample 100] [--double 100]
      Writes system3/data/verify_sheet.csv with
        - EVERY passage the LLM labelled overruled or doubted (these drive System 3), and
        - a random sample of the other passages (to estimate LLM accuracy).
      The first --double rows are marked for BOTH annotators (for Cohen's kappa).
      Open it in Excel / Google Sheets. Each annotator fills annotator_1 / annotator_2 with
      one of: followed, distinguished, overruled, doubted, mentioned, not_this_case.
      Where they disagree, discuss and fill `adjudicated`.
      Labelling guide: system3/LABELLING_GUIDE.md

  python system3/s3_4_verify.py score
      Prints Cohen's kappa between annotators, LLM accuracy / macro-F1 against the human
      labels, and writes system3/data/legal_status.csv (one row per treatment event):
      pool_idx, pool_id, label, event_date, citing_docid, verified (1 = human-checked), source.
"""
import argparse
import random
from collections import Counter

from s3_common import LABELS, LEGAL_STATUS, LLM_LABELS, VERIFY_SHEET, read_csv, read_jsonl, write_csv

FIELDS = ["row_id", "double_annotate", "pool_idx", "pool_id", "pool_title", "pool_date",
          "citing_docid", "citing_title", "citing_date", "source", "fragment",
          "llm_label", "llm_scope", "llm_proposition", "llm_evidence", "llm_confidence",
          "annotator_1", "annotator_2", "adjudicated", "notes"]


def export(args):
    rows = read_jsonl(LLM_LABELS)
    key = [r for r in rows if r["treatment"] in ("overruled", "doubted")]
    rest = [r for r in rows if r["treatment"] not in ("overruled", "doubted")]
    random.Random(args.seed).shuffle(rest)
    picked = key + rest[:args.sample]
    random.Random(args.seed + 1).shuffle(picked)       # annotators should not see LLM order
    out = []
    for i, r in enumerate(picked):
        out.append({"row_id": i, "double_annotate": int(i < args.double),
                    **{k: r[k] for k in ("pool_idx", "pool_id", "pool_title", "pool_date", "citing_docid",
                                         "citing_title", "citing_date", "source", "fragment")},
                    "llm_label": r["treatment"], "llm_scope": r["scope"],
                    "llm_proposition": r["proposition"], "llm_evidence": r["evidence"],
                    "llm_confidence": r["confidence"], "annotator_1": "", "annotator_2": "",
                    "adjudicated": "", "notes": ""})
    write_csv(VERIFY_SHEET, out, FIELDS)
    print(f"Wrote {len(out)} rows to {VERIFY_SHEET}: {len(key)} overruled/doubted + "
          f"{min(args.sample, len(rest))} random others; first {args.double} rows for both annotators.")
    print("Tip: hide the llm_* columns while annotating, so annotators are not anchored by the LLM.")


def cohen_kappa(a, b):
    labels = sorted(set(a) | set(b))
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[l] * cb[l] for l in labels) / (n * n)
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def macro_f1(gold, pred):
    f1s = []
    for l in sorted(set(gold)):
        tp = sum(g == l and p == l for g, p in zip(gold, pred))
        fp = sum(g != l and p == l for g, p in zip(gold, pred))
        fn = sum(g == l and p != l for g, p in zip(gold, pred))
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1s.append(2 * prec * rec / (prec + rec) if prec + rec else 0.0)
    return sum(f1s) / len(f1s) if f1s else 0.0


def human_label(r):
    a1, a2, adj = (r.get(k, "").strip().lower() for k in ("annotator_1", "annotator_2", "adjudicated"))
    if adj:
        return adj
    if a1 and a2:
        return a1 if a1 == a2 else ""        # disagreement without adjudication: unresolved
    return a1 or a2


def score(args):
    sheet = read_csv(VERIFY_SHEET)
    bad = {v for r in sheet for v in (r["annotator_1"], r["annotator_2"], r["adjudicated"])
           if v.strip() and v.strip().lower() not in LABELS}
    if bad:
        print(f"Warning: unknown labels in the sheet: {bad}")
    dbl = [r for r in sheet if r["annotator_1"].strip() and r["annotator_2"].strip()]
    if dbl:
        a = [r["annotator_1"].strip().lower() for r in dbl]
        b = [r["annotator_2"].strip().lower() for r in dbl]
        print(f"Inter-annotator agreement on {len(dbl)} double-annotated passages: "
              f"raw {sum(x == y for x, y in zip(a, b)) / len(a):.1%}, Cohen's kappa {cohen_kappa(a, b):.3f}")
        a_bin = ["overruled" if x == "overruled" else "other" for x in a]
        b_bin = ["overruled" if x == "overruled" else "other" for x in b]
        print(f"  kappa for overruled vs other: {cohen_kappa(a_bin, b_bin):.3f}")
    gold = {(r["pool_id"], r["citing_docid"]): human_label(r) for r in sheet}
    gold = {k: v for k, v in gold.items() if v}
    llm = read_jsonl(LLM_LABELS)
    pairs = [(gold[(r["pool_id"], r["citing_docid"])], r["treatment"]) for r in llm
             if (r["pool_id"], r["citing_docid"]) in gold]
    if pairs:
        g, p = zip(*pairs)
        print(f"LLM vs human on {len(pairs)} passages: accuracy {sum(x == y for x, y in pairs) / len(pairs):.1%}, "
              f"macro-F1 {macro_f1(g, p):.3f}")
        over = [(x, y) for x, y in pairs if y == "overruled"]
        if over:
            print(f"  precision of LLM 'overruled': {sum(x == 'overruled' for x, _ in over) / len(over):.1%} "
                  f"({len(over)} passages)")
        print("  confusion (human -> LLM):", dict(Counter(pairs).most_common(12)))

    events = []
    for r in llm:
        k = (r["pool_id"], r["citing_docid"])
        lab, verified = (gold[k], 1) if k in gold else (r["treatment"], 0)
        if lab in ("mentioned", "not_this_case", "parse_error"):
            continue
        events.append({"pool_idx": r["pool_idx"], "pool_id": r["pool_id"], "label": lab,
                       "event_date": r["citing_date"], "citing_docid": r["citing_docid"],
                       "verified": verified, "source": r["source"]})
    write_csv(LEGAL_STATUS, events,
              ["pool_idx", "pool_id", "label", "event_date", "citing_docid", "verified", "source"])
    c = Counter((e["label"], e["verified"]) for e in events)
    over_prec = {e["pool_id"] for e in events if e["label"] == "overruled" and e["verified"] == 1}
    print(f"Wrote {len(events)} treatment events to {LEGAL_STATUS}: {dict(c)}")
    print(f"Precedents with a human-verified overruling: {len(over_prec)}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("export")
    e.add_argument("--sample", type=int, default=100)
    e.add_argument("--double", type=int, default=100)
    e.add_argument("--seed", type=int, default=0)
    sub.add_parser("score")
    args = ap.parse_args()
    export(args) if args.cmd == "export" else score(args)


if __name__ == "__main__":
    main()
