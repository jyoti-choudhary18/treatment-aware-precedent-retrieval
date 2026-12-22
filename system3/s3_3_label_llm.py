"""
Step 3: an LLM labels how each citing judgment treats the precedent.

Labels: followed | distinguished | overruled | doubted | mentioned | not_this_case
  "not_this_case" matters: a fragment saying "overruled" may be about ANOTHER case.
Also returns scope (whole / partial / unclear), the legal proposition concerned,
a confidence and a short evidence quote, so humans can check quickly in step 4.

Any OpenAI-compatible chat API works (OpenAI, Gemini's OpenAI-compatible endpoint, Groq,
Together, a local Ollama server), or Anthropic. Configure in .env:
  LLM_PROVIDER=openai            # or anthropic
  LLM_BASE_URL=https://api.openai.com/v1      # e.g. http://localhost:11434/v1 for Ollama
  LLM_API_KEY=...
  LLM_MODEL=...                  # model name of your provider
Responses are cached by content hash, so re-runs are free.

Run:  python system3/s3_3_label_llm.py [--limit 50]      # try 50 first and read them
"""
import argparse
import hashlib
import json
import os
import re
import time

from s3_common import CONTEXTS, DATA, LABELS, LLM_LABELS, append_jsonl, read_jsonl

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

CACHE = os.path.join(DATA, "llm_cache")

SYSTEM = (
    "You are an expert in Indian case law. You classify how a later judgment treats an "
    "earlier precedent, using only the passage given. Answer with JSON only."
)

PROMPT = """Precedent (earlier judgment): {pool_title}
Later (citing) judgment: {citing_title}

Passage from the later judgment:
\"\"\"{fragment}\"\"\"

How does the later judgment treat THIS precedent in the passage?
- followed: relies on it / applies it as good law
- distinguished: holds it does not apply because the facts or issue differ
- overruled: declares it (or a proposition in it) wrongly decided / no longer good law,
  including "per incuriam" or "impliedly overruled". Only a court of equal or larger bench
  can overrule; if the passage only reports that ANOTHER court overruled it, still answer
  overruled but say so in evidence.
- doubted: questions or criticises it, or refers it to a larger bench, without overruling
- mentioned: cited or summarised without a clear positive or negative treatment
- not_this_case: the passage is not about this precedent (e.g. "overruled" refers to a different case)

Return JSON with keys:
  "treatment": one of {labels},
  "scope": "whole" | "partial" | "unclear",
  "proposition": the legal point concerned (max 20 words, "" if none),
  "confidence": number from 0 to 1,
  "evidence": the decisive words from the passage (max 30 words)"""


def call_llm(prompt):
    provider = os.getenv("LLM_PROVIDER", "openai").lower()
    import requests
    if provider == "anthropic":
        r = requests.post("https://api.anthropic.com/v1/messages", timeout=120, headers={
            "x-api-key": os.environ["LLM_API_KEY"], "anthropic-version": "2023-06-01",
            "content-type": "application/json"}, json={
            "model": os.environ["LLM_MODEL"], "max_tokens": 400, "temperature": 0,
            "system": SYSTEM, "messages": [{"role": "user", "content": prompt}]})
        r.raise_for_status()
        return r.json()["content"][0]["text"]
    base = os.getenv("LLM_BASE_URL", "https://api.openai.com/v1").rstrip("/")
    r = requests.post(base + "/chat/completions", timeout=120, headers={
        "Authorization": f"Bearer {os.getenv('LLM_API_KEY', 'none')}"}, json={
        "model": os.environ["LLM_MODEL"], "temperature": 0,
        "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}]})
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"]


def parse(text):
    m = re.search(r"\{.*\}", text, flags=re.S)
    try:
        d = json.loads(m.group(0)) if m else {}
    except json.JSONDecodeError:
        d = {}
    t = str(d.get("treatment", "")).strip().lower().replace(" ", "_")
    if t not in LABELS:
        t = "mentioned" if t else "parse_error"
    try:
        conf = float(d.get("confidence", 0))
    except (TypeError, ValueError):
        conf = 0.0
    return {"treatment": t, "scope": str(d.get("scope", "unclear")),
            "proposition": str(d.get("proposition", ""))[:300], "confidence": conf,
            "evidence": str(d.get("evidence", ""))[:400]}


def label(ctx, retries=3):
    prompt = PROMPT.format(pool_title=ctx["pool_title"], citing_title=ctx["citing_title"],
                           fragment=ctx["fragment"][:2500], labels=" | ".join(LABELS))
    key = hashlib.md5((os.getenv("LLM_MODEL", "") + prompt).encode()).hexdigest()
    fp = os.path.join(CACHE, key + ".txt")
    if os.path.exists(fp):
        with open(fp, encoding="utf-8") as f:
            return parse(f.read())
    for attempt in range(retries):
        try:
            text = call_llm(prompt)
            with open(fp, "w", encoding="utf-8") as f:
                f.write(text)
            return parse(text)
        except Exception as e:  # network / rate limit
            wait = 5 * (attempt + 1)
            print(f"  LLM error ({e}); retrying in {wait}s")
            time.sleep(wait)
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    if not os.getenv("LLM_MODEL"):
        raise SystemExit("Set LLM_MODEL (and LLM_API_KEY / LLM_BASE_URL / LLM_PROVIDER) in .env")
    os.makedirs(CACHE, exist_ok=True)
    done = {(r["pool_id"], r["citing_docid"]) for r in read_jsonl(LLM_LABELS)}
    todo = [c for c in read_jsonl(CONTEXTS) if (c["pool_id"], c["citing_docid"]) not in done]
    todo = todo[:args.limit]
    print(f"{len(todo)} passages to label ({len(done)} already labelled)")
    batch = []
    for i, c in enumerate(todo, 1):
        out = label(c)
        if out is None:
            continue
        batch.append({**{k: c[k] for k in ("pool_idx", "pool_id", "pool_title", "pool_date", "citing_docid",
                                            "citing_title", "citing_date", "source", "fragment")}, **out})
        if len(batch) >= 20:
            append_jsonl(LLM_LABELS, batch)
            batch = []
            print(f"  {i}/{len(todo)}")
    append_jsonl(LLM_LABELS, batch)
    rows = read_jsonl(LLM_LABELS)
    counts = {l: sum(r["treatment"] == l for r in rows) for l in LABELS + ["parse_error"]}
    print("Label counts:", counts)


if __name__ == "__main__":
    main()
