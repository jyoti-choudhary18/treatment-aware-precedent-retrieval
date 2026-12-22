"""Shared paths and helpers for the System 3 (treatment-aware) pipeline."""
import csv
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from base1_ilpcsr import RUN_DIR as _RUN_DIR  # noqa: E402

RUN_DIR = os.path.join(ROOT, _RUN_DIR)
DATA = os.path.join(ROOT, "system3", "data")
os.makedirs(DATA, exist_ok=True)

CANDIDATES = os.path.join(DATA, "candidates.csv")
IK_MAP = os.path.join(DATA, "ik_map.csv")
CONTEXTS = os.path.join(DATA, "contexts.jsonl")
LLM_LABELS = os.path.join(DATA, "labels_llm.jsonl")
VERIFY_SHEET = os.path.join(DATA, "verify_sheet.csv")
LEGAL_STATUS = os.path.join(DATA, "legal_status.csv")

# Treatment labels (adapted from the multi-label scheme of Demir & Canbaz, NLLP 2025)
LABELS = ["followed", "distinguished", "overruled", "doubted", "mentioned", "not_this_case"]
NEGATIVE = {"overruled"}


def load_meta(split):
    with open(os.path.join(RUN_DIR, f"meta_{split}.json")) as f:
        return json.load(f)


def load_selected():
    with open(os.path.join(RUN_DIR, "selected.json")) as f:
        return json.load(f)["selected"]


def load_scores(split, kind):
    """kind = 'time_respecting' (preferred for System 3) or 'static'."""
    return np.load(os.path.join(RUN_DIR, f"scores_{split}__{kind}.npy"))


def default_kind():
    sel = load_selected()
    return "time_respecting" if "time_respecting" in sel else "static"


def read_jsonl(path):
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def append_jsonl(path, rows):
    with open(path, "a", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def read_csv(path):
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows, fields=None):
    fields = fields or (list(rows[0].keys()) if rows else [])
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def to_day(s):
    try:
        return np.datetime64(str(s)[:10], "D")
    except ValueError:
        return np.datetime64("NaT")


def load_events(only_verified_negative=True):
    """legal_status.csv -> {pool_idx: [(label, date), ...]}.
    Negative treatment (overruled) counts only if a human verified it, by default."""
    events = {}
    if not os.path.exists(LEGAL_STATUS):
        raise SystemExit(f"{LEGAL_STATUS} not found. Run s3_4_verify.py score first.")
    for r in read_csv(LEGAL_STATUS):
        lab = r["label"]
        if lab in NEGATIVE and only_verified_negative and r.get("verified") != "1":
            continue
        events.setdefault(int(r["pool_idx"]), []).append((lab, to_day(r["event_date"])))
    return events


def event_matrices(events, q_dates, n_pool):
    """Per (query, candidate): overruled-before-query flag, and counts of followed /
    distinguished treatments by judgments dated BEFORE the query (no future leakage).
    Undated events are ignored; undated queries see all dated events."""
    n_q = len(q_dates)
    q = np.array([to_day(d) for d in q_dates], dtype="datetime64[D]")
    over = np.zeros((n_q, n_pool), bool)
    fol = np.zeros((n_q, n_pool), np.float32)
    dis = np.zeros((n_q, n_pool), np.float32)
    for d, evs in events.items():
        for lab, ed in evs:
            if np.isnat(ed):
                continue
            before = (ed < q) | np.isnat(q)
            if lab == "overruled":
                over[:, d] |= before
            elif lab == "followed":
                fol[:, d] += before
            elif lab == "distinguished":
                dis[:, d] += before
    return over, fol, dis


def orr_at_k(scores, over, k=10):
    """Overruled-result rate: share of the top-k results that were overruled
    before the query date (per query). Lower is better."""
    top = np.argsort(-scores, axis=1, kind="stable")[:, :k]
    return np.take_along_axis(over, top, 1).mean(1)
