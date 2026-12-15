#!/bin/bash
# Queue 9 (single GPU; a second GPU could not be allocated).  Order = value per CU, because the 54 CU cap will cut the tail:
#   blindlearned -> v3 exp8 (PPAP, H5) -> v3 joint (H8) -> v3 counterfactual grounding -> v3 exp9 (H6) -> v3 DCM ablation (H7)
#   -> MetaQA -> FactConsolidation multi-k -> exp3 (entity-linking noise, n=100) -> blindhist -> exp2 -> "FINAL DONE"
# KGQA_FORMAT_RETRY=1 (strict/complementary readers re-asked once when the reply has no ANSWER: line) is enabled only for the
# v3 PPAP and MetaQA stages, where the reader otherwise writes free-form reasoning on 3-hop questions.
set -u
cd /content/repo
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
OUT=/content/results_v2; O3=/content/results_v3; LOGS=/content/logs; mkdir -p "$OUT" "$O3" "$LOGS"
ENC=${ENC:-cuda}; W=${WORKERS:-4}
while pgrep -f "colab_qwen_kgqa.py --only exp7" >/dev/null; do sleep 20; done
stage() { echo "[$(date +%T)] START $1" | tee -a $LOGS/suite.log; shift; "$@" ; echo "[$(date +%T)] END rc=$?" | tee -a $LOGS/suite.log; }
stage blindlearned python bench/colab_qwen_dcm.py --only-blind-learned --outdir $OUT --workers $W --encoder-device $ENC > $LOGS/blindlearned.log 2>&1
stage v3exp8  env KGQA_FORMAT_RETRY=1 python bench/v3/kgqa_v3.py --only exp8 --outdir $O3 --workers $W --encoder-device $ENC --n-cwq 200 --n-meta 100 --n-dev-cwq 120 --n-dev-meta 40 > $LOGS/v3_exp8.log 2>&1
stage v3joint python bench/v3/joint_eval.py --outdir $O3 --workers $W --encoder-device $ENC --ppap-json $O3/v3_exp8_dev_grid.json > $LOGS/v3_joint.log 2>&1
stage v3cf    python bench/v3/counterfactual_eval.py --outdir $O3 --workers $W --encoder-device $ENC --n 150 > $LOGS/v3_cf.log 2>&1
stage v3exp9  python bench/v3/kgqa_v3.py --only exp9 --outdir $O3 --workers $W --encoder-device $ENC --n-dev 100 --n-test 200 > $LOGS/v3_exp9.log 2>&1
stage v3dcmabl python bench/v3/dcm_ablation.py --outdir $O3 --workers $W --encoder-device $ENC > $LOGS/v3_dcmabl.log 2>&1
stage metaqa  env KGQA_FORMAT_RETRY=1 python bench/colab_qwen_kgqa.py --only exp6 --n-sub ${N_META:-100} --outdir $OUT --workers $W --encoder-device $ENC > $LOGS/metaqa.log 2>&1
stage fc      python bench/colab_qwen_dcm.py  --only-factconsolidation --outdir $OUT --workers $W --encoder-device $ENC > $LOGS/fc.log 2>&1
stage exp3    python bench/colab_qwen_kgqa.py --only exp3 --n-sub ${N_EXP3:-100} --outdir $OUT --workers $W --encoder-device $ENC > $LOGS/exp3.log 2>&1
stage blindhist python bench/colab_qwen_dcm.py --only-blind-history --outdir $OUT --workers $W --encoder-device $ENC > $LOGS/blindhist.log 2>&1
stage exp2    python bench/colab_qwen_kgqa.py --only exp2 --n-sub ${N_SUB:-60} --outdir $OUT --workers $W --encoder-device $ENC > $LOGS/exp2.log 2>&1
echo "[$(date +%T)] FINAL DONE" | tee -a $LOGS/suite.log
