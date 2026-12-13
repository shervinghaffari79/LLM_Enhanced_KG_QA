#!/bin/bash
# Sequential audit re-run suite on the Colab L4 VM (Qwen served by llama-server on :8000).
# Order = reviewer-impact priority; every stage saves its JSON on completion so a CU-cap stop loses nothing.
# Usage: bash /content/repo/bench/colab_run_audit_suite.sh [stage ...]   (default: all stages)
set -u
cd /content/repo
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
OUT=/content/results_v2; LOGS=/content/logs; mkdir -p "$OUT" "$LOGS"
ENC=${ENC:-cpu}; W=${WORKERS:-4}
stage() { echo "[$(date +%T)] START $1" | tee -a $LOGS/suite.log; shift; "$@" ; echo "[$(date +%T)] END rc=$?" | tee -a $LOGS/suite.log; }
STAGES=${@:-"blind locomo lme exp1 exp4 exp2 exp3"}
for s in $STAGES; do
  case $s in
    blind)  stage blind  python bench/colab_qwen_dcm.py  --only-blind-consolidation --outdir $OUT --workers $W --encoder-device $ENC > $LOGS/blind.log 2>&1 ;;
    locomo) stage locomo python bench/colab_qwen_dcm.py  --only-locomo --n-locomo-ans 300 --n-locomo-adv 100 --outdir $OUT --workers $W --encoder-device $ENC > $LOGS/locomo.log 2>&1 ;;
    lme)    stage lme    python bench/colab_qwen_dcm.py  --only-longmemeval --n-longmemeval 120 --outdir $OUT --workers $W --encoder-device $ENC > $LOGS/lme.log 2>&1 ;;
    exp1)   stage exp1   python bench/colab_qwen_kgqa.py --only exp1 --n-main ${N_MAIN:-200} --outdir $OUT --workers $W --encoder-device $ENC > $LOGS/exp1.log 2>&1 ;;
    exp4)   stage exp4   python bench/colab_qwen_kgqa.py --only exp4 --kgqagen-anchors predicted --n-kgqagen ${N_KG:-200} --outdir $OUT --workers $W --encoder-device $ENC > $LOGS/exp4.log 2>&1 ;;
    exp2)   stage exp2   python bench/colab_qwen_kgqa.py --only exp2 --n-sub ${N_SUB:-100} --outdir $OUT --workers $W --encoder-device $ENC > $LOGS/exp2.log 2>&1 ;;
    exp3)   stage exp3   python bench/colab_qwen_kgqa.py --only exp3 --n-sub ${N_SUB:-100} --outdir $OUT --workers $W --encoder-device $ENC > $LOGS/exp3.log 2>&1 ;;
  esac
done
echo "[$(date +%T)] SUITE DONE" | tee -a $LOGS/suite.log
