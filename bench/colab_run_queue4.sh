#!/bin/bash
# Runs after queue3 ("ALL DONE"): history-aware retrieval vs LLM-extract on the blind consolidation benchmark.
set -u
cd /content/repo
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
until grep -q "ALL DONE" /content/logs/suite.log 2>/dev/null; do sleep 20; done
echo "[$(date +%T)] START blindhist" | tee -a /content/logs/suite.log
python bench/colab_qwen_dcm.py --only-blind-history --outdir /content/results_v2 --workers 4 --encoder-device cuda > /content/logs/blindhist.log 2>&1
echo "[$(date +%T)] END rc=$?" | tee -a /content/logs/suite.log
echo "[$(date +%T)] FINAL DONE" | tee -a /content/logs/suite.log
