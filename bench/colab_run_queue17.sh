#!/bin/bash
# Queue 17 = comprehensive comparator evaluation (pre-registration amendment 17): C-SGR -> C-ToG (WebQSP, CWQ, MetaQA 3-hop, KGQAGen) -> C-RoG.
# Same cap guard as queues 11-16: a stage whose conservative estimate does not fit before the CU-cap deadline is skipped (from the end) and
# reported as not run.  C-RoG needs the whole L4, so the Qwen llama-server is stopped before it.  Estimates (seconds) come from the smoke
# test on items outside the test set (offset 150) and are set in the environment by the launcher (EST_*).
set -u
cd /content/repo
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
O3=/content/results_v3; LOGS=/content/logs; mkdir -p "$O3" "$LOGS"
ENC=${ENC:-cuda}; W=${WORKERS:-4}
DEADLINE=$(( $(date +%s) + ${CAP_SECONDS_LEFT:-14400} ))
echo "[$(date +%T)] QUEUE 17 START (cap 80 CU; cap deadline in $((DEADLINE - $(date +%s))) s)" | tee -a $LOGS/suite.log
stage() {
  local name=$1 est=$2; shift 2
  local extra=0; [ -f /content/cap_extra_seconds ] && extra=$(cat /content/cap_extra_seconds 2>/dev/null || echo 0)
  local left=$(( DEADLINE + extra - $(date +%s) ))
  if [ "$left" -lt "$est" ]; then
    echo "[$(date +%T)] SKIP $name (needs ~${est}s, ${left}s left before the CU cap)" | tee -a $LOGS/suite.log; return
  fi
  echo "[$(date +%T)] START $name (est ${est}s, ${left}s left)" | tee -a $LOGS/suite.log; "$@"; local rc=$?; echo "[$(date +%T)] END $name rc=$rc" | tee -a $LOGS/suite.log
}
CMP="python bench/colab_comparators.py --outdir $O3 --workers $W --encoder-device $ENC"
stage cmp_sgr      ${EST_SGR:-2400}  env KGQA_FORMAT_RETRY=1 $CMP --only sgr > $LOGS/cmp_sgr.log 2>&1
stage tog_webqsp   ${EST_TOG:-3000}  $CMP --only tog --sets webqsp  > $LOGS/cmp_tog_webqsp.log 2>&1
stage tog_cwq      ${EST_TOG:-3000}  $CMP --only tog --sets cwq     > $LOGS/cmp_tog_cwq.log 2>&1
stage tog_metaqa3  ${EST_TOG:-3000}  $CMP --only tog --sets metaqa3 > $LOGS/cmp_tog_metaqa3.log 2>&1
stage tog_kgqagen  ${EST_TOG:-3000}  $CMP --only tog --sets kgqagen > $LOGS/cmp_tog_kgqagen.log 2>&1
rog() { pkill -f llama-server; sleep 15; nvidia-smi --query-gpu=memory.used --format=csv | tail -1; $CMP --only rog --sets metaqa3,kgqagen; }
stage cmp_rog      ${EST_ROG:-3000}  rog > $LOGS/cmp_rog.log 2>&1
echo "[$(date +%T)] FINAL DONE" | tee -a $LOGS/suite.log
