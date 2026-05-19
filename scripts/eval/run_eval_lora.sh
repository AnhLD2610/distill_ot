#!/bin/bash
GPUS=(0 1 2 3 4 5 6 7)
# GPUS=(0 1)
# GPUS=(4 5 6 7)

export DS_BUILD_OPS=0
pkill -f torchrun
pkill -f distillation.py
sleep 2

WORK_DIR=/home/anhld48/Working/my_dskd/dskd_ot_rationale
MASTER_PORT=66$(($RANDOM%90+10))
DEVICE=$(IFS=,; echo "${GPUS[*]}")
# echo ${DEVICE}
DATASET=dolly
MODEL_PATH=/home/anhld48/Working/my_dskd/dskd_ot_rationale/model_hub/tinyllama/tinyllama-1.1b-3T
CKPT_PATH=${1}
BATCH_SIZE=${2-16}

export CUDA_HOME=$CONDA_PREFIX
for seed in 10 20 30 40 50
do
    bash ${WORK_DIR}/scripts/eval/eval_main_lora.sh ${DEVICE} ${MASTER_PORT} ${#GPUS[@]} ${WORK_DIR} ${MODEL_PATH} ${CKPT_PATH} ${DATASET} ${BATCH_SIZE} $seed
done
# for seed in 10 20 30 40 50
# do
#     bash ${WORK_DIR}/scripts/eval/eval_main_lora.sh ${DEVICE} ${MASTER_PORT} ${#GPUS[@]} ${WORK_DIR} ${MODEL_PATH} ${CKPT_PATH} self-inst ${BATCH_SIZE} $seed
# done
# for seed in 10 20 30 40 50
# do
#     bash ${WORK_DIR}/scripts/eval/eval_main_lora.sh ${DEVICE} ${MASTER_PORT} ${#GPUS[@]} ${WORK_DIR} ${MODEL_PATH} ${CKPT_PATH} vicuna ${BATCH_SIZE} $seed
# done
# for seed in 10 20 30 40 50
# do
#     bash ${WORK_DIR}/scripts/eval/eval_main_lora.sh ${DEVICE} ${MASTER_PORT} ${#GPUS[@]} ${WORK_DIR} ${MODEL_PATH} ${CKPT_PATH} sinst/11_ ${BATCH_SIZE} $seed
# done
# for seed in 10 20 30 40 50
# do
#     bash ${WORK_DIR}/scripts/eval/eval_main_lora.sh ${DEVICE} ${MASTER_PORT} ${#GPUS[@]} ${WORK_DIR} ${MODEL_PATH} ${CKPT_PATH} uinst/11_ ${BATCH_SIZE} $seed 10000
# done

# bash scripts/eval/run_eval_lora.sh /home/aac/DSKD/outputs/tinyllama/tinyllama-1.1b-3T/dual_space_kd_with_cma/criterion=dual_space_kd_with_cma__adaptive_kl-lora-rank=256-alpha=8-dropout=0.1-bf16__teacher=mistral__kd^rate=0.5__kd^temp=2.0__tea^temp=__epoch=10__bsz=4x2x4=32__lr=0.001/epoch2_step856_loss2.6540_rougel18.7531 8 >> xxxxxxxxxxxxxxxxxxxxxxx.log 2>&1 &
# bash scripts/eval/run_eval_lora.sh /home/aac/dskd_ot_rationale/outputs/tinyllama/tinyllama-1.1b-3T/various_divergence_ot_rationale/rationale/dolly/criterion=various_divergence_ot_rationale__forward_kl-lora-rank=256-alpha=8-dropout=0.1-bf16__teacher=llama2__kd^rate=0.5__kd^temp=2.0__epoch=10__bsz=4x2x4=32__lr=0.001/epoch10_step4280_loss2.1956_rougel29.5673 8 >> tiny_llama_same_vocab_ot_rationale.log 2>&1 &

# bash scripts/eval/run_eval_lora.sh /home/anhld48/Working/my_dskd/dskd_ot_rationale/outputs/tinyllama/tinyllama-1.1b-3T/dual_space_kd_with_cma_ot_rationale/rationale/dolly/criterion=dual_space_kd_with_cma_ot_rationale__forward_kl-lora-rank=256-alpha=8-dropout=0.1-bf16__teacher=mistral__kd^rate=0.6__kd^temp=2.0__tea^temp=__epoch=10__bsz=8x2x8=128__lr=0.001/epoch10_step1070_loss2.1034_rougel29.7696 8 >> testttttttttttttttt_06.log 

