#!/bin/bash
# Step 1: baselines, statistics and error analysis on the real IL-PCSR data.
# Run from Terminal:  cd ~/Downloads/projects/Legal_Precedent_Analysis && bash run_step1.sh
set -e
cd "$(dirname "$0")"
if ! grep -q "^HF_TOKEN=hf_" .env 2>/dev/null; then
  echo "Put HF_TOKEN=hf_... in the .env file first (see README)."; exit 1
fi
python3 -m venv .venv
source .venv/bin/activate
pip install -q --upgrade pip
pip install -q -r requirements.txt
python - <<'PY'
import os
from dotenv import load_dotenv; load_dotenv(".env")
from huggingface_hub import HfApi
try:
    api = HfApi()
    if hasattr(api, "auth_check"):
        api.auth_check("Exploration-Lab/IL-PCSR", repo_type="dataset", token=os.getenv("HF_TOKEN"))
    else:
        api.dataset_info("Exploration-Lab/IL-PCSR", token=os.getenv("HF_TOKEN"))
    print("Hugging Face access OK")
except Exception as e:
    raise SystemExit(f"No access to IL-PCSR yet (request pending or wrong token): {e}")
PY
mkdir -p logs
python -u base1_ilpcsr.py      2>&1 | tee logs/base1.log
python -u base2_ilpcsr.py      2>&1 | tee logs/base2.log
python stats.py             2>&1 | tee logs/stats_ndcg.log
python stats.py --metric MRR 2>&1 | tee logs/stats_mrr.log
python stats.py --include "S2_full_" --ref "S2_full_Hybrid (B1) +date" 2>&1 | tee logs/stats_vs_hybrid_date.log
mv stats_test_nDCGat10.md stats_test_nDCGat10_vs_hybrid_date.md; mv stats_test_nDCGat10.json stats_test_nDCGat10_vs_hybrid_date.json
python stats.py             2>&1 | tee logs/stats_ndcg.log
python stats.py --split test_queries --include S1_full_ --ref "S1_full_Hybrid:all-MiniLM-L6-v2" 2>&1 | tee logs/stats_s1_full.log
python error_analysis.py    2>&1 | tee logs/error_analysis.log
echo; echo "STEP 1 DONE. Tell Claude 'step 1 done'."
