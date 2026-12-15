#!/bin/bash
# Queue 15 = queue 14 with FactConsolidation v3 re-inserted after H11 using the MemoryAgentBench reference reader prompt (amendment 14).
# No ovblind line: H11 runs under queue 14 at the hand-over and a skipped stage line would truncate its log.
# Queue 14 (single L4) = queue 13 re-ordered after the H10 result, at the user's request to test small fixes and the regimes where the
# system is expected to win (pre-registration amendment 11, H11, H12): FactConsolidation v3 (third-party conflict benchmark, re-ranked
# arms), lossless DCM overlay + re-ranking on the blind benchmark (H11) and on LoCoMo / LongMemEval (H12), exp9 with format repair.
# Dropped: blindhist (superseded by H11), exp2 re-run.  No v3joint line: it runs under queue 13 and a skipped stage line would truncate its log.  Same cap (66 CU) and guard; hand-over via START_FROM as before.
set -u
unset FC_MAXQ BLIND_ARMS_ONLY   # smoke-test caps must never reach a real run (FC_MAXQ=2 leaked from a VM smoke test into the first fcv3 start, 14:18 UTC)
cd /content/repo
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
OUT=/content/results_v2; O3=/content/results_v3; LOGS=/content/logs; STORED=/content/stored; mkdir -p "$OUT" "$O3" "$LOGS" "$STORED"
ENC=${ENC:-cuda}; W=${WORKERS:-4}
DEADLINE=$(( $(date +%s) + ${CAP_SECONDS_LEFT:-21600} ))
while pgrep -f "bench/(colab_qwen_kgqa|colab_qwen_dcm|v3/[a-z_0-9]+)\.py" >/dev/null; do sleep 10; done
echo "[$(date +%T)] HAND-OVER ${HANDOVER_LABEL:-queue 14 -> queue 15} (start at ${START_FROM:-fcv3}; cap 72 CU incl. cap_extra_seconds; cap deadline in $((DEADLINE - $(date +%s))) s)" | tee -a $LOGS/suite.log
STARTED=0
# stage NAME EST_SECONDS cmd...   (EST is deliberately conservative; a stage that cannot finish before DEADLINE is skipped, not started)
stage() {
  local name=$1 est=$2; shift 2
  if [ "$STARTED" -eq 0 ]; then
    if [ "$name" = "${START_FROM:-fcv3}" ]; then STARTED=1; else echo "[$(date +%T)] SKIP $name (done or running under queue 14)" | tee -a $LOGS/suite.log; return; fi
  fi
  local extra=0; [ -f /content/cap_extra_seconds ] && extra=$(cat /content/cap_extra_seconds 2>/dev/null || echo 0)   # optional later cap change (seconds)
  local left=$(( DEADLINE + extra - $(date +%s) ))
  if [ "$left" -lt "$est" ]; then
    echo "[$(date +%T)] SKIP $name (needs ~${est}s, ${left}s left before the CU cap)" | tee -a $LOGS/suite.log; return
  fi
  echo "[$(date +%T)] START $name (est ${est}s, ${left}s left)" | tee -a $LOGS/suite.log; "$@"; local rc=$?; echo "[$(date +%T)] END $name rc=$rc" | tee -a $LOGS/suite.log
}
stage fcv3     5400 env FC_PLAN=v3 FC_PROMPT=official python bench/colab_qwen_dcm.py --only-factconsolidation --outdir $OUT --workers $W --encoder-device $ENC > $LOGS/fc_v3.log 2>&1
stage ovreal   2700 python bench/v3/rawrag_lite.py --stored $STORED --outdir $O3 --workers $W --encoder-device $ENC --store dcm_overlay --out-name v3_dcm_overlay_real.json > $LOGS/ov_real.log 2>&1
stage v3exp9   6000 env KGQA_FORMAT_RETRY=1 python bench/v3/kgqa_v3.py --only exp9 --outdir $O3 --workers $W --encoder-device $ENC --n-dev 100 --n-test 200 > $LOGS/v3_exp9.log 2>&1
stage metaqa   3600 env KGQA_FORMAT_RETRY=1 python bench/colab_qwen_kgqa.py --only exp6 --n-sub ${N_META:-100} --outdir $OUT --workers $W --encoder-device $ENC > $LOGS/metaqa.log 2>&1
stage v3dcmabl 4800 python bench/v3/dcm_ablation.py --outdir $O3 --workers $W --encoder-device $ENC > $LOGS/v3_dcmabl.log 2>&1
stage v3cf     4800 python bench/v3/counterfactual_eval.py --outdir $O3 --workers $W --encoder-device $ENC --n 150 > $LOGS/v3_cf.log 2>&1
stage exp3     3000 python bench/colab_qwen_kgqa.py --only exp3 --n-sub ${N_EXP3:-100} --outdir $OUT --workers $W --encoder-device $ENC > $LOGS/exp3.log 2>&1
echo "[$(date +%T)] FINAL DONE" | tee -a $LOGS/suite.log
