"""
Plan B: citation-treatment CLASSIFICATION on the human-labelled passages
(the fallback if H3 cannot be tested in retrieval; also a useful result on its own).

Gold data = passages with a human label in system3/data/verify_sheet.csv (from s3_4_verify.py).
Compared with 5-fold stratified cross-validation (same folds for every model):
  1. Majority class
  2. TF-IDF (word 1-2 grams) + linear SVM
  3. InLegalBERT fine-tuned (optional: --bert, needs transformers + torch, GPU recommended)
  4. The LLM labels from step 3 (zero-shot), scored against the same gold labels
Metrics: accuracy, macro-F1, and F1 of the "overruled" class.

Run:  python system3/planb_treatment_clf.py [--bert] [--min-count 5]
"""
import argparse
import json
import os
from collections import Counter

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import LinearSVC

from s3_common import LLM_LABELS, ROOT, VERIFY_SHEET, read_csv, read_jsonl
from s3_4_verify import human_label


def bert_predict(train_x, train_y, test_x, labels, model_name="law-ai/InLegalBERT", epochs=4):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=len(labels)).to(dev)
    lab2id = {l: i for i, l in enumerate(labels)}
    enc = tok(list(train_x), truncation=True, max_length=384, padding=True, return_tensors="pt")
    y = torch.tensor([lab2id[l] for l in train_y])
    opt = torch.optim.AdamW(model.parameters(), lr=2e-5)
    model.train()
    for _ in range(epochs):
        perm = torch.randperm(len(y))
        for i in range(0, len(y), 8):
            b = perm[i:i + 8]
            out = model(input_ids=enc["input_ids"][b].to(dev), attention_mask=enc["attention_mask"][b].to(dev),
                        labels=y[b].to(dev))
            out.loss.backward()
            opt.step()
            opt.zero_grad()
    model.eval()
    preds = []
    with torch.no_grad():
        for i in range(0, len(test_x), 16):
            e = tok(list(test_x[i:i + 16]), truncation=True, max_length=384, padding=True, return_tensors="pt")
            logits = model(**{k: v.to(dev) for k, v in e.items()}).logits
            preds += [labels[j] for j in logits.argmax(-1).tolist()]
    return preds


def scores(gold, pred):
    return {"accuracy": accuracy_score(gold, pred),
            "macro_F1": f1_score(gold, pred, average="macro", zero_division=0),
            "F1_overruled": f1_score(gold, pred, labels=["overruled"], average="macro", zero_division=0)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bert", action="store_true")
    ap.add_argument("--min-count", type=int, default=5, help="merge rarer classes into 'mentioned'")
    ap.add_argument("--folds", type=int, default=5)
    args = ap.parse_args()

    sheet = [r for r in read_csv(VERIFY_SHEET) if human_label(r)]
    if len(sheet) < 30:
        raise SystemExit(f"Only {len(sheet)} human-labelled passages; label more in {VERIFY_SHEET}.")
    y = [human_label(r) for r in sheet]
    cnt = Counter(y)
    y = np.array([l if cnt[l] >= args.min_count else "mentioned" for l in y])
    x = np.array([f"{r['pool_title']} || {r['fragment']}" for r in sheet])
    llm = {(r["pool_id"], r["citing_docid"]): r["treatment"] for r in read_jsonl(LLM_LABELS)}
    llm_pred = np.array([llm.get((r["pool_id"], r["citing_docid"]), "mentioned") for r in sheet])
    labels = sorted(set(y))
    print(f"{len(y)} gold passages, classes: {dict(Counter(y.tolist()))}")

    folds = StratifiedKFold(n_splits=min(args.folds, min(Counter(y).values())), shuffle=True, random_state=0)
    preds = {"Majority": np.empty(len(y), dtype=object), "TF-IDF + SVM": np.empty(len(y), dtype=object)}
    if args.bert:
        preds["InLegalBERT (fine-tuned)"] = np.empty(len(y), dtype=object)
    for tr, te in folds.split(x, y):
        preds["Majority"][te] = Counter(y[tr]).most_common(1)[0][0]
        vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
        clf = LinearSVC(class_weight="balanced").fit(vec.fit_transform(x[tr]), y[tr])
        preds["TF-IDF + SVM"][te] = clf.predict(vec.transform(x[te]))
        if args.bert:
            preds["InLegalBERT (fine-tuned)"][te] = bert_predict(x[tr], y[tr], x[te], labels)
    preds["LLM zero-shot (step 3)"] = np.where(np.isin(llm_pred, labels), llm_pred, "mentioned")

    res = {name: scores(y, p.astype(str)) for name, p in preds.items()}
    print(f"\n{'Model':28s}{'Accuracy':>10s}{'Macro-F1':>10s}{'F1(overr.)':>12s}")
    for name, r in res.items():
        print(f"{name:28s}{r['accuracy']:10.3f}{r['macro_F1']:10.3f}{r['F1_overruled']:12.3f}")
    with open(os.path.join(ROOT, "planb_results.json"), "w") as f:
        json.dump({"n": len(y), "classes": dict(Counter(y.tolist())), "results": res}, f, indent=2)
    print("\nSaved planb_results.json")


if __name__ == "__main__":
    main()
