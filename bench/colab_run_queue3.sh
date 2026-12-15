#!/bin/bash
# Recovery queue after the first VM was culled: exp4 -> fc -> metaqa -> exp2 -> exp3, then "ALL DONE".
# Expects /content/results_v2/qwen_exp1_5_cross_backbone_cot.json (uploaded) for exp2/exp3 sub-question reuse.
set -u
cd /content/repo
export ENC=${ENC:-cuda} WORKERS=${WORKERS:-4} N_KG=${N_KG:-200} N_SUB=${N_SUB:-60} N_META=${N_META:-100}
bash bench/colab_run_audit_suite.sh exp4
NOWAIT=1 bash bench/colab_run_extra_benchmarks.sh fc metaqa
bash bench/colab_run_audit_suite.sh exp2 exp3
echo "[$(date +%T)] ALL DONE" | tee -a /content/logs/suite.log
