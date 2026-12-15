#!/bin/bash
# Final queue ("winning regimes"): waits for the running exp4 python process, then
#   luna (independent conflict set) -> exp7 (matched-budget decomposition, held-out CWQ) -> blindlearned (guard + learned pair classifier) -> fc (k=5,20) -> metaqa
#   -> blindhist (history-aware retrieval) -> exp2 -> exp3 (lowest priority; cut by the CU cap if needed) -> "FINAL DONE"
set -u
cd /content/repo
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
OUT=/content/results_v2; LOGS=/content/logs; mkdir -p "$OUT" "$LOGS"
ENC=${ENC:-cuda}; W=${WORKERS:-4}
while pgrep -f "colab_qwen_kgqa.py --only exp4" >/dev/null; do sleep 20; done
stage() { echo "[$(date +%T)] START $1" | tee -a $LOGS/suite.log; shift; "$@" ; echo "[$(date +%T)] END rc=$?" | tee -a $LOGS/suite.log; }
stage luna     python bench/colab_qwen_dcm.py  --only-luna-conflict --outdir $OUT --workers $W --encoder-device $ENC > $LOGS/luna.log 2>&1
stage exp7     python bench/colab_qwen_kgqa.py --only exp7 --n-sub ${N_EXP7:-200} --outdir $OUT --workers $W --encoder-device $ENC > $LOGS/exp7.log 2>&1
stage blindlearned python bench/colab_qwen_dcm.py --only-blind-learned --outdir $OUT --workers $W --encoder-device $ENC > $LOGS/blindlearned.log 2>&1
stage fc       python bench/colab_qwen_dcm.py  --only-factconsolidation --outdir $OUT --workers $W --encoder-device $ENC > $LOGS/fc.log 2>&1
stage metaqa   python bench/colab_qwen_kgqa.py --only exp6 --n-sub ${N_META:-100} --outdir $OUT --workers $W --encoder-device $ENC > $LOGS/metaqa.log 2>&1
stage blindhist python bench/colab_qwen_dcm.py --only-blind-history --outdir $OUT --workers $W --encoder-device $ENC > $LOGS/blindhist.log 2>&1
stage exp2     python bench/colab_qwen_kgqa.py --only exp2 --n-sub ${N_SUB:-60} --outdir $OUT --workers $W --encoder-device $ENC > $LOGS/exp2.log 2>&1
stage exp3     python bench/colab_qwen_kgqa.py --only exp3 --n-sub ${N_SUB:-60} --outdir $OUT --workers $W --encoder-device $ENC > $LOGS/exp3.log 2>&1
echo "[$(date +%T)] FINAL DONE" | tee -a $LOGS/suite.log
