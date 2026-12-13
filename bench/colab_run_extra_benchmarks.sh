#!/bin/bash
# Queue 2 (runs AFTER bench/colab_run_audit_suite.sh finishes): third-party benchmarks added for generalization.
#   fc      : MemoryAgentBench FactConsolidation (sh+mh; 6k/32k/64k contexts), Flat vs DCM vs DCM+LLM-slot
#   metaqa  : MetaQA 2-hop and 3-hop over the movie KB (controlled hop depth)
# Waits for "SUITE DONE" in suite.log, writes "EXTRAS DONE" when finished. Logs/results share the suite's directories.
set -u
cd /content/repo
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
OUT=/content/results_v2; LOGS=/content/logs; mkdir -p "$OUT" "$LOGS"
ENC=${ENC:-cuda}; W=${WORKERS:-4}
if [ "${NOWAIT:-0}" != "1" ]; then
  until grep -q "SUITE DONE" $LOGS/suite.log 2>/dev/null; do sleep 20; done
fi
stage() { echo "[$(date +%T)] START $1" | tee -a $LOGS/suite.log; shift; "$@" ; echo "[$(date +%T)] END rc=$?" | tee -a $LOGS/suite.log; }
STAGES=${@:-"fc metaqa"}
for s in $STAGES; do
  case $s in
    fc)     stage fc     python bench/colab_qwen_dcm.py  --only-factconsolidation --outdir $OUT --workers $W --encoder-device $ENC > $LOGS/fc.log 2>&1 ;;
    metaqa) stage metaqa python bench/colab_qwen_kgqa.py --only exp6 --n-sub ${N_META:-100} --outdir $OUT --workers $W --encoder-device $ENC > $LOGS/metaqa.log 2>&1 ;;
  esac
done
echo "[$(date +%T)] EXTRAS DONE" | tee -a $LOGS/suite.log
