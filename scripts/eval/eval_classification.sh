#!/bin/bash
# Usage:
#   bash scripts/eval/run_eval_classification.sh <CKPT_PATH> [BATCH_SIZE]
#
# Example:
#   bash scripts/eval/eval_classification.sh /home/anhld48/Working/my_dskd/dskd_ot_rationale/outputs/tinyllama/tinyllama-1.1b-3T/dual_space_kd_with_cma_ot_rationale/rationale/dolly/criterion=dual_space_kd_with_cma_ot_rationale__forward_kl-lora-rank=256-alpha=8-dropout=0.1-bf16__teacher=mistral__kd^rate=0.9__kd^temp=2.0__tea^temp=__epoch=10__bsz=8x2x8=128__lr=0.001/epoch7_step749_loss2.3452_rougel31.2048 16

set -e

BASE_PATH=/home/anhld48/Working/my_dskd/dskd_ot_rationale
# MODEL_PATH="/home/anhld48/Working/my_dskd/dskd_ot_rationale/outputs/tinyllama/tinyllama-1.1b-3T/dual_space_kd_with_cma_ot_rationale/rationale/dolly/criterion=dual_space_kd_with_cma_ot_rationale__forward_kl-lora-rank=256-alpha=8-dropout=0.1-bf16__teacher=mistral__kd^rate=0.9__kd^temp=2.0__tea^temp=__epoch=10__bsz=8x2x8=128__lr=0.001/epoch7_step749_loss2.3452_rougel31.2048"
MODEL_PATH="/home/anhld48/Working/my_dskd/dskd_ot_rationale/outputs/tinyllama/tinyllama-1.1b-3T/dual_space_kd_with_cma/raw/dolly/criterion=dual_space_kd_with_cma__forward_kl-lora-rank=256-alpha=8-dropout=0.1-bf16__teacher=mistral__kd^rate=0.5__kd^temp=2.0__tea^temp=__epoch=10__bsz=8x2x8=128__lr=0.001/epoch8_step712_loss2.0091_rougel29.3874"
CKPT_PATH=${1}
BATCH_SIZE=${2:-16}

TREC_PATH=${BASE_PATH}/data/classification/test_trec.jsonl
AGNEWS_PATH=${BASE_PATH}/data/classification/test_agnews.jsonl

export PYTHONPATH=${BASE_PATH}
export CUDA_VISIBLE_DEVICES=0

OPTS=""
OPTS+=" --model-path ${MODEL_PATH}"
OPTS+=" --batch-size ${BATCH_SIZE}"
OPTS+=" --dataset all"
OPTS+=" --trec-path ${TREC_PATH}"
OPTS+=" --agnews-path ${AGNEWS_PATH}"

if [ ! -z "${CKPT_PATH}" ]; then
    OUTPUT_DIR=$(dirname ${CKPT_PATH})/classification_results
    OPTS+=" --peft-path ${CKPT_PATH}"
else
    OUTPUT_DIR=${BASE_PATH}/outputs/classification_results
fi

OPTS+=" --output-dir ${OUTPUT_DIR}"

echo "============================================"
echo "Classification Evaluation"
echo "  Model:  ${MODEL_PATH}"
echo "  LoRA:   ${CKPT_PATH:-none}"
echo "  Output: ${OUTPUT_DIR}"
echo "============================================"

python ${BASE_PATH}/scripts/eval/eval_classification.py ${OPTS}