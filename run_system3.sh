#!/usr/bin/env bash
# System 3 (H3) exactly as run for the paper. Needs IK_API_TOKEN in .env and the outputs of run_step1.sh.
set -e
source .venv/bin/activate
python -u system3/s3_1_candidates.py
python -u system3/s3_2_fetch_indiankanoon.py --max-citedby 0 --budget 450
# labelling: system3/data/labels_llm.jsonl (see README, "Labels")
python -u system3/s3_4_verify.py export
python -u system3/s3_4_verify.py score
python -u system3/s3_5_base_rate.py --include-unverified
python -u system3/s3_6_rank.py --include-unverified
python -u stats.py --include S3_ --ref S3_System2 --metric nDCG@10
python -u stats.py --include S3_ --ref S3_System2 --metric ORR@10
python -u stats.py --include S3_ --ref S3_System2 --metric MRR
echo "SYSTEM 3 DONE"
