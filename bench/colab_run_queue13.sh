#!/bin/bash
# Queue 13 (single L4) = queue 12 with the CU cap raised from 54 to 66 (user-approved 12:30 UTC) and a cap_extra override file, so the
# cut stages (MetaQA, FactConsolidation, exp3, exp2) are back in the plan.  Hand-over as before (START_FROM).
# Queue 12 (single L4) = queue 11 with the exit-code bug fixed (in queues 1-11 the END line printed `$?` AFTER a command substitution, so every stage
# reported rc=0).  Hand-over: waits for the stage python that queue 11 left running, then continues after it (START_FROM).
# Queue 11 (single L4).  Replaces queue 10 after the measured cost of the exp8 accuracy TEST (~19 s per CWQ item, 6 reader calls per item,
# ~1.5 h more) made the full plan exceed the 54 CU cap.  Changes: (1) exp8 TEST runs retrieval-only (the pre-registered primary family is
# gold-in-context and needs no reader; frozen DEV configuration re-used), (2) stages are ordered by value per CU, (3) a cap guard skips a
# stage whose conservative duration estimate no longer fits before the cap deadline, instead of starting a stage that would be cut.
#   v3 exp8 (retrieval-only) -> RAW-RAG-lite -> v3 joint (H8) -> v3 DCM ablation (H7) -> v3 exp9 (H6) -> v3 counterfactual (H9)
#   -> blindhist -> MetaQA -> FactConsolidation -> exp3 -> exp2 -> "FINAL DONE"
# CAP_SECONDS_LEFT (env) = seconds of GPU time left under the CU cap at launch (computed from the balance by the launcher).
set -u
cd /content/repo
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
OUT=/content/results_v2; O3=/content/results_v3; LOGS=/content/logs; STORED=/content/stored; mkdir -p "$OUT" "$O3" "$LOGS" "$STORED"
ENC=${ENC:-cuda}; W=${WORKERS:-4}
DEADLINE=$(( $(date +%s) + ${CAP_SECONDS_LEFT:-21600} ))
while pgrep -f "bench/(colab_qwen_kgqa|colab_qwen_dcm|v3/[a-z_0-9]+)\.py" >/dev/null; do sleep 10; done
echo "[$(date +%T)] HAND-OVER queue 12 -> queue 13 (start at ${START_FROM:-v3exp8}; cap 66 CU; cap deadline in $((DEADLINE - $(date +%s))) s)" | tee -a $LOGS/suite.log
STARTED=0
# stage NAME EST_SECONDS cmd...   (EST is deliberately conservative; a stage that cannot finish before DEADLINE is skipped, not started)
stage() {
  local name=$1 est=$2; shift 2
  if [ "$STARTED" -eq 0 ]; then
    if [ "$name" = "${START_FROM:-v3exp8}" ]; then STARTED=1; else echo "[$(date +%T)] SKIP $name (done or running under queue 12)" | tee -a $LOGS/suite.log; return; fi
  fi
  local extra=0; [ -f /content/cap_extra_seconds ] && extra=$(cat /content/cap_extra_seconds 2>/dev/null || echo 0)   # optional later cap change (seconds)
  local left=$(( DEADLINE + extra - $(date +%s) ))
  if [ "$left" -lt "$est" ]; then
    echo "[$(date +%T)] SKIP $name (needs ~${est}s, ${left}s left before the CU cap)" | tee -a $LOGS/suite.log; return
  fi
  echo "[$(date +%T)] START $name (est ${est}s, ${left}s left)" | tee -a $LOGS/suite.log; "$@"; local rc=$?; echo "[$(date +%T)] END $name rc=$rc" | tee -a $LOGS/suite.log
}
stage v3exp8   1500 python bench/v3/kgqa_v3.py --only exp8 --outdir $O3 --workers $W --encoder-device $ENC --n-cwq 200 --n-meta 100 --exp8-no-answer --exp8-reuse-dev $O3/v3_exp8_dev_grid.json > $LOGS/v3_exp8_test.log 2>&1
stage rawrag   2700 python bench/v3/rawrag_lite.py --stored $STORED --outdir $O3 --workers $W --encoder-device $ENC > $LOGS/v3_rawrag.log 2>&1
stage v3joint  5400 python bench/v3/joint_eval.py --outdir $O3 --workers $W --encoder-device $ENC --ppap-json $O3/v3_exp8_dev_grid.json > $LOGS/v3_joint.log 2>&1
stage v3dcmabl 4800 python bench/v3/dcm_ablation.py --outdir $O3 --workers $W --encoder-device $ENC > $LOGS/v3_dcmabl.log 2>&1
stage v3exp9   5400 python bench/v3/kgqa_v3.py --only exp9 --outdir $O3 --workers $W --encoder-device $ENC --n-dev 100 --n-test 200 > $LOGS/v3_exp9.log 2>&1
stage v3cf     4800 python bench/v3/counterfactual_eval.py --outdir $O3 --workers $W --encoder-device $ENC --n 150 > $LOGS/v3_cf.log 2>&1
stage blindhist 1200 python bench/colab_qwen_dcm.py --only-blind-history --outdir $OUT --workers $W --encoder-device $ENC > $LOGS/blindhist.log 2>&1
stage metaqa   3600 env KGQA_FORMAT_RETRY=1 python bench/colab_qwen_kgqa.py --only exp6 --n-sub ${N_META:-100} --outdir $OUT --workers $W --encoder-device $ENC > $LOGS/metaqa.log 2>&1
stage fc       4800 python bench/colab_qwen_dcm.py --only-factconsolidation --outdir $OUT --workers $W --encoder-device $ENC > $LOGS/fc.log 2>&1
stage exp3     3000 python bench/colab_qwen_kgqa.py --only exp3 --n-sub ${N_EXP3:-100} --outdir $OUT --workers $W --encoder-device $ENC > $LOGS/exp3.log 2>&1
stage exp2     3600 python bench/colab_qwen_kgqa.py --only exp2 --n-sub ${N_SUB:-60} --outdir $OUT --workers $W --encoder-device $ENC > $LOGS/exp2.log 2>&1
echo "[$(date +%T)] FINAL DONE" | tee -a $LOGS/suite.log
