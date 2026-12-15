#!/bin/bash
# v3 queue on the SECOND GPU: exp8 (PPAP) -> joint (HDQA+DCM scholarly benchmark) -> exp9 (source policy) -> DCM component ablation.
# Writes "V3 DONE" to /content/logs/v3.log. Assumes setup (llama-server on :8000) is healthy.
set -u
cd /content/repo
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
OUT=/content/results_v3; LOGS=/content/logs; mkdir -p "$OUT" "$LOGS"
W=${WORKERS:-4}; ENC=${ENC:-cuda}
stage() { echo "[$(date +%T)] START $1" | tee -a $LOGS/v3.log; shift; "$@" ; echo "[$(date +%T)] END rc=$?" | tee -a $LOGS/v3.log; }
stage exp8  python bench/v3/kgqa_v3.py --only exp8 --outdir $OUT --workers $W --encoder-device $ENC --n-cwq ${N_CWQ:-200} --n-meta ${N_META:-100} --n-dev-cwq ${N_DEV_CWQ:-120} --n-dev-meta ${N_DEV_META:-40} > $LOGS/v3_exp8.log 2>&1
stage joint python bench/v3/joint_eval.py --outdir $OUT --workers $W --encoder-device $ENC --ppap-json $OUT/v3_exp8_dev_grid.json > $LOGS/v3_joint.log 2>&1
stage exp9  python bench/v3/kgqa_v3.py --only exp9 --outdir $OUT --workers $W --encoder-device $ENC --n-dev ${N_DEV:-100} --n-test ${N_TEST:-200} > $LOGS/v3_exp9.log 2>&1
stage dcmabl python bench/v3/dcm_ablation.py --outdir $OUT --workers $W --encoder-device $ENC > $LOGS/v3_dcmabl.log 2>&1
echo "[$(date +%T)] V3 DONE" | tee -a $LOGS/v3.log
