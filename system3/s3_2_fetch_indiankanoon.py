"""
Step 2: collect the later judgments that discuss each candidate precedent, with the
paragraph (fragment) where they discuss it, from the Indian Kanoon API
(IL-PCSR itself was compiled from Indian Kanoon, and its citations are masked).

For each candidate precedent:
  a. find its Indian Kanoon document id (title search, closest title + same date)
  b. citing judgments: the document's citedbyList (up to --max-citedby)
  c. targeted search for negative treatment: "<name>" ANDD (overruled ORR "per incuriam"
     ORR "not good law" ORR "no longer good law"), judgments dated after the precedent
  d. for every citing judgment: the fragment that mentions the precedent (docfragment)

Every API response is cached in system3/data/ik_cache/, so re-runs cost nothing.
The API is paid per request: run with --dry-run first to see the number of calls, and
read Indian Kanoon's API terms (non-commercial research use, no redistribution).

Setup: put IK_API_TOKEN=<your token> in the .env file.
Run:   python system3/s3_2_fetch_indiankanoon.py --dry-run
       python system3/s3_2_fetch_indiankanoon.py --limit 200      # first 200 candidates
"""
import argparse
import difflib
import hashlib
import html
import json
import os
import re
import time
from datetime import datetime

from s3_common import CANDIDATES, CONTEXTS, DATA, IK_MAP, append_jsonl, read_csv, read_jsonl, write_csv

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

API = "https://api.indiankanoon.org"
CACHE = os.path.join(DATA, "ik_cache")
NEG_TERMS = '(overruled ORR "per incuriam" ORR "not good law" ORR "no longer good law")'


class IKClient:
    def __init__(self, token, max_requests, sleep=0.3):
        self.token, self.max_requests, self.sleep = token, max_requests, sleep
        self.n_requests = 0
        os.makedirs(CACHE, exist_ok=True)

    def post_raw(self, path, params, retries=5):
        """POST with retries on timeouts and server errors (429, 5xx such as Cloudflare 522)."""
        import requests
        for attempt in range(retries):
            try:
                r = requests.post(API + path, data=params, timeout=60,
                                  headers={"Authorization": f"Token {self.token}",
                                           "Accept": "application/json"})
                if r.status_code == 429 or r.status_code >= 500:
                    raise requests.HTTPError(f"{r.status_code} from server", response=r)
                r.raise_for_status()
                return r.json()
            except (requests.ConnectionError, requests.Timeout, requests.HTTPError, ValueError) as e:
                status = getattr(getattr(e, "response", None), "status_code", None)
                if status is not None and 400 <= status < 500 and status != 429:
                    raise                      # client error (bad token, no balance): do not retry
                if attempt == retries - 1:
                    raise
                wait = 3 * 2 ** attempt
                print(f"  server problem ({e}); retrying in {wait}s")
                time.sleep(wait)

    def call(self, path, params=None):
        params = params or {}
        key = hashlib.md5((path + json.dumps(params, sort_keys=True)).encode()).hexdigest()
        fp = os.path.join(CACHE, key + ".json")
        if os.path.exists(fp):
            with open(fp, encoding="utf-8") as f:
                return json.load(f)
        if self.n_requests >= self.max_requests:
            raise RuntimeError("request budget reached")
        self.n_requests += 1
        data = self.post_raw(path, params)
        with open(fp, "w", encoding="utf-8") as f:
            json.dump(data, f)
        time.sleep(self.sleep)
        return data


def clean(s):
    s = html.unescape(re.sub(r"<[^>]+>", " ", str(s or "")))
    return re.sub(r"\s+", " ", s).strip()


def title_date(title):
    """Indian Kanoon titles end with 'on 24 April, 1973'."""
    m = re.search(r"\bon (\d{1,2} \w+,? \d{4})\s*$", clean(title))
    if not m:
        return ""
    for fmt in ("%d %B, %Y", "%d %B %Y"):
        try:
            return datetime.strptime(m.group(1), fmt).strftime("%Y-%m-%d")
        except ValueError:
            pass
    return ""


def base_title(title):
    return re.sub(r"\s+on \d{1,2} \w+,? \d{4}\s*$", "", clean(title))


def short_name(title, words=4):
    """First party name, e.g. 'Kesavananda Bharati Sripadagalvaru' from 'X vs Y on ...'."""
    first = re.split(r"\s+(?:vs\.?|v\.|versus)\s+", base_title(title), flags=re.I)[0]
    first = re.sub(r"\b(and|&)\s+(ors|anr|others)\.?$", "", first, flags=re.I).strip(" .,")
    return " ".join(first.split()[:words])


def ddmmyyyy(iso):
    return f"{iso[8:10]}-{iso[5:7]}-{iso[:4]}" if iso and len(iso) >= 10 else ""


def find_docid(ik, title, date):
    params = {"formInput": base_title(title), "pagenum": 0}
    if date and date != "NaT":
        params["fromdate"] = params["todate"] = ddmmyyyy(date)
    res = ik.call("/search/", params)
    best, best_score = None, 0.0
    for d in res.get("docs", []):
        sc = difflib.SequenceMatcher(None, base_title(title).lower(), base_title(d.get("title", "")).lower()).ratio()
        if sc > best_score:
            best, best_score = d, sc
    return (str(best["tid"]), clean(best.get("title")), round(best_score, 3)) if best else (None, None, 0.0)


def check_pool_id(ik, pool_id, title):
    """IL-PCSR was built from Indian Kanoon, so pool ids are usually Indian Kanoon doc ids.
    Verify with the cheap docmeta call (Rs 0.02) instead of a title search (Rs 0.50)."""
    try:
        meta = ik.call(f"/docmeta/{pool_id}/")
    except Exception:
        return None, None, 0.0
    t = clean(meta.get("title") or (meta.get("docmeta") or {}).get("title") or "")
    if not t:
        return None, None, 0.0
    a = re.sub(r",\s*\d{4}$", "", base_title(title)).lower()
    sc = difflib.SequenceMatcher(None, a, base_title(t).lower()).ratio()
    return str(pool_id), t, round(sc, 3)


def fragments(ik, citing_docid, name):
    try:
        res = ik.call(f"/docfragment/{citing_docid}/", {"formInput": f'"{name}"'})
    except RuntimeError:
        raise                                  # budget reached: stop the run
    except Exception as e:                     # one bad document should not stop the run
        print(f"  skipped fragment {citing_docid}: {e}")
        return ""
    out = res.get("headline") or res.get("fragments") or ""
    if isinstance(out, list):
        out = " ... ".join(clean(x) for x in out)
    return clean(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None, help="only the first N candidates")
    ap.add_argument("--max-citedby", type=int, default=10, help="citing judgments sampled per precedent")
    ap.add_argument("--neg-pages", type=int, default=1, help="result pages of the negative-treatment search")
    ap.add_argument("--budget", type=float, default=None,
                    help="stop before the TOTAL spent over all runs exceeds this (Rs)")
    ap.add_argument("--already-spent", type=float, default=0.0,
                    help="Rs spent before spend tracking existed (only used on the first tracked run)")
    ap.add_argument("--min-title-match", type=float, default=0.75)
    ap.add_argument("--max-requests", type=int, default=20000)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    cands = read_csv(CANDIDATES)[:args.limit]
    # prices (Rs per request, api.indiankanoon.org/pricing): search 0.50, doc 0.20, docfragment 0.05, docmeta 0.02
    per_rs = 0.02 + (0.20 if args.max_citedby > 0 else 0) + 0.50 * args.neg_pages + 0.05 * (args.max_citedby + 10 * args.neg_pages)
    if args.dry_run:
        print(f"{len(cands)} precedents x at most Rs {per_rs:.2f} = at most Rs {len(cands) * per_rs:.0f} "
              f"(plus Rs 0.50 for each precedent whose id is not an Indian Kanoon id). "
              f"Cached responses are free.")
        if args.budget:
            print(f"With a budget of Rs {args.budget:.0f}: about {int(args.budget / per_rs)} precedents.")
        return
    token = os.getenv("IK_API_TOKEN")
    if not token:
        raise SystemExit("Set IK_API_TOKEN in .env (Indian Kanoon API token).")
    ik = IKClient(token, args.max_requests)
    spend_file = os.path.join(DATA, "ik_spend.json")
    spent = {"rs": json.load(open(spend_file))["rs"] if os.path.exists(spend_file) else args.already_spent}
    print(f"Spent so far (all runs): about Rs {spent['rs']:.2f}; budget Rs {args.budget}")
    price = {"/search/": 0.50, "/doc/": 0.20, "/docfragment/": 0.05, "/docmeta/": 0.02}
    raw_post = ik.post_raw

    def metered(path, params):
        cost = next(v for k, v in price.items() if path.startswith(k))
        if args.budget is not None and spent["rs"] + cost > args.budget:
            raise RuntimeError(f"budget of Rs {args.budget:.0f} reached")
        spent["rs"] += cost
        return raw_post(path, params)
    ik.post_raw = metered

    done_map = {r["pool_id"]: r for r in read_csv(IK_MAP)} if os.path.exists(IK_MAP) else {}
    seen_ctx = {(c["pool_id"], c["citing_docid"]) for c in read_jsonl(CONTEXTS)}
    try:
        for n, c in enumerate(cands, 1):
            pid = c["pool_id"]
            if pid not in done_map:
                docid, ik_title, score = check_pool_id(ik, pid, c["title"])
                if not docid or score < args.min_title_match:
                    docid, ik_title, score = find_docid(ik, c["title"], c["date"])
                done_map[pid] = {"pool_idx": c["pool_idx"], "pool_id": pid, "title": c["title"],
                                 "ik_docid": docid or "", "ik_title": ik_title or "", "match": score}
            m = done_map[pid]
            if not m["ik_docid"] or float(m["match"]) < args.min_title_match:
                continue
            name = short_name(c["title"])
            citing = {}
            doc = (ik.call(f"/doc/{m['ik_docid']}/", {"maxcitedby": args.max_citedby, "maxcites": 0})
                   if args.max_citedby > 0 else {})
            for d in (doc.get("citedbyList") or [])[:args.max_citedby]:
                citing[str(d["tid"])] = (clean(d.get("title")), "citedby")
            for page in range(args.neg_pages):
                params = {"formInput": f'"{name}" ANDD {NEG_TERMS}', "pagenum": page}
                if c["date"] and c["date"] != "NaT":
                    params["fromdate"] = ddmmyyyy(c["date"])
                res = ik.call("/search/", params)
                for d in res.get("docs", []):
                    if str(d["tid"]) != m["ik_docid"]:
                        citing.setdefault(str(d["tid"]), (clean(d.get("title")), "negative_search"))
                if len(res.get("docs", [])) < 10:
                    break
            rows = []
            for cid, (ctitle, source) in citing.items():
                if (pid, cid) in seen_ctx:
                    continue
                frag = fragments(ik, cid, name)
                if not frag:
                    continue
                rows.append({"pool_idx": int(c["pool_idx"]), "pool_id": pid, "pool_title": c["title"],
                             "pool_date": c["date"], "citing_docid": cid, "citing_title": ctitle,
                             "citing_date": title_date(ctitle), "source": source, "fragment": frag[:3000]})
                seen_ctx.add((pid, cid))
            append_jsonl(CONTEXTS, rows)
            if n % 20 == 0:
                print(f"{n}/{len(cands)} precedents, {ik.n_requests} new API requests, "
                      f"total spent about Rs {spent['rs']:.0f}")
                json.dump({"rs": spent["rs"]}, open(spend_file, "w"))
    except RuntimeError as e:
        print(f"Stopped: {e}. Re-run later to continue (cached responses are reused).")
    finally:
        json.dump({"rs": spent["rs"]}, open(spend_file, "w"))
        write_csv(IK_MAP, list(done_map.values()),
                  ["pool_idx", "pool_id", "title", "ik_docid", "ik_title", "match"])
    low = sum(1 for r in done_map.values() if not r["ik_docid"] or float(r["match"]) < args.min_title_match)
    print(f"Spent about Rs {spent['rs']:.2f} in this run.")
    print(f"Done. {ik.n_requests} new API requests. {low} precedents had no confident Indian Kanoon "
          f"match (check {IK_MAP} and fill ik_docid by hand if needed). Contexts: {CONTEXTS}")


if __name__ == "__main__":
    main()
