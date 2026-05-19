#!/bin/bash
#SBATCH --job-name=Distill
#SBATCH --output=/lustre/scratch/client/movian/research/users/anhld48/slurm_out/slurm_%A_%a.out
#SBATCH --error=/lustre/scratch/client/movian/research/users/anhld48/slurm_out/slurm_%A_%a.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=32
#SBATCH --mem-per-gpu=32G
#SBATCH --exclude=sdc2-hpc-dgx-a100-002,sdc2-hpc-dgx-a100-003,sdc2-hpc-dgx-a100-004 
#SBATCH --partition=movianr

#SBATCH --mail-type=ALL
#SBATCH --mail-user=anhld48@vinai.io
GPUS=(0 1 2 3 4 5 6 7)
# GPUS=(0)
# GPUS=(0 1 2 3)

export DS_BUILD_OPS=0
pkill -f torchrun
# hoặc
pkill -f distillation.py

export CUDA_VISIBLE_DEVICES=$(IFS=,; echo "${GPUS[*]}")

export CUDA_HOME=$CONDA_PREFIX
source /lustre/scratch/client/movian/research/users/anhld48/miniconda3/bin/activate

conda activate dskd

# export CUDA_HOME=/usr/local/cuda-12.4
# export PATH="$CUDA_HOME/bin:$PATH"
# export LD_LIBRARY_PATH="$CUDA_HOME/lib64:$LD_LIBRARY_PATH"
nvcc --version
MASTER_ADDR=localhost
MASTER_PORT=66$(($RANDOM%90+10))
NNODES=1
NODE_RANK=0
GPUS_PER_NODE=${#GPUS[@]}

DISTRIBUTED_ARGS="--nproc_per_node $GPUS_PER_NODE \
                  --nnodes $NNODES \
                  --node_rank $NODE_RANK \
                  --master_addr $MASTER_ADDR \
                  --master_port $MASTER_PORT"

# model
BASE_PATH=/home/anhld48/Working/my_dskd/dskd_ot_rationale
CKPT_TYPE="tinyllama"
CKPT_NAME="tinyllama-1.1b-3T"
CKPT_PATH="${BASE_PATH}/model_hub/${CKPT_TYPE}/${CKPT_NAME}"
TEACHER_MODEL_TYPE="mistral"  # gpt2, qwen, mistral, llama2
TEACHER_MODEL_NAME="mistral-7b-v0.1_raw"
TEACHER_MODEL_PATH="${BASE_PATH}/model_hub/${TEACHER_MODEL_TYPE}/${TEACHER_MODEL_NAME}"
TEACHER_PEFT_PATH="/home/anhld48/Working/my_dskd/dskd_ot_rationale/model_hub/mistral/mistral-7b-v0.1/criterion=cross_entropy__lora-rank=256-alpha=8-dropout=0.1-bf16__epoch=10__bsz=8x1x4=32__lr=0.001/epoch9_step3222_loss3.2696_rougel34.9315"
# data
DATASET_NAME="dolly"
DATA_DIR="${BASE_PATH}/data/${DATASET_NAME}/"
DATASET='rationale' # raw , rationale
# task
TASK="dual_space_kd_with_cma_ot_rationale"
# hp
BATCH_SIZE=8
LR=0.001
GRAD_ACC=2
EVAL_BATCH_SIZE=16
EPOCH=10
KD_RATES=(0.5 0.6 0.1 0.9)
KD_TEMP=2.0
LORA_RANK=256
LORA_ALPHA=8
LORA_DROPOUT=0.1
# length
MAX_LENGTH=512
# distiller
PROJECTOR_CONFIG_PATH="${BASE_PATH}/configs/projector_config.json"
PROJECTOR_LR=0.001
# runtime
PRECISION="bf16"
CRITERION="dual_space_kd_with_cma_ot_rationale" # xem list criterion trong code/criterions/__init__.py
KD_OBJ="forward_kl"  # [forward_kl, reverse_kl, js_divergence, skewed_forward_kl, skewed_reverse_kl, adaptive_kl]
CONFIG="${KD_OBJ}-lora-rank=${LORA_RANK}-alpha=${LORA_ALPHA}-dropout=${LORA_DROPOUT}-${PRECISION}"
SAVE_BEST_N_CKPTS=1

# seed
SEED=10

export NCCL_DEBUG=""
export WANDB_DISABLED=True
export TF_CPP_MIN_LOG_LEVEL=3
export PYTHONPATH=${BASE_PATH}

for KD_RATE in "${KD_RATES[@]}"; do
    SETTING=criterion=${CRITERION}__${CONFIG}__teacher=${TEACHER_MODEL_TYPE}__kd^rate=${KD_RATE}__kd^temp=${KD_TEMP}__tea^temp=${TEA_TEMP}__epoch=${EPOCH}__bsz=${BATCH_SIZE}x${GRAD_ACC}x${GPUS_PER_NODE}=$((BATCH_SIZE * GRAD_ACC * GPUS_PER_NODE * NNODES))__lr=${LR}
    SAVE_PATH="${BASE_PATH}/outputs/${CKPT_TYPE}/${CKPT_NAME}/${TASK}/${DATASET}/${DATASET_NAME}/${SETTING}"
    mkdir -p "${SAVE_PATH}"

    OPTS=""
    # param để chọn xem dùng dataset nào để train
    OPTS+=" --dataset ${DATASET}"
    # model
    OPTS+=" --base-path ${BASE_PATH}"
    OPTS+=" --model-path ${CKPT_PATH}"
    OPTS+=" --n-gpu ${GPUS_PER_NODE}"
    OPTS+=" --teacher-model-type ${TEACHER_MODEL_TYPE}"
    OPTS+=" --teacher-model-path ${TEACHER_MODEL_PATH}"
    OPTS+=" --teacher-peft-path ${TEACHER_PEFT_PATH}"
    OPTS+=" --teacher-model-fp16"
    OPTS+=" --gradient-checkpointing"
    # data
    OPTS+=" --data-dir ${DATA_DIR}"
    OPTS+=" --num-workers 0"
    OPTS+=" --dev-num 1000"
    # task
    OPTS+=" --task ${TASK}"
    # hp
    OPTS+=" --lr ${LR}"
    OPTS+=" --batch-size ${BATCH_SIZE}"
    OPTS+=" --eval-batch-size ${EVAL_BATCH_SIZE}"
    OPTS+=" --gradient-accumulation-steps ${GRAD_ACC}"
    OPTS+=" --warmup-iters 0"
    OPTS+=" --lr-decay-style cosine"
    OPTS+=" --weight-decay 1e-2"
    OPTS+=" --clip-grad 1.0"
    OPTS+=" --num-epochs ${EPOCH}"
    OPTS+=" --kd-rate ${KD_RATE}"
    OPTS+=" --kd-temperature ${KD_TEMP}"
    OPTS+=" --kd-objective ${KD_OBJ}"
    OPTS+=" --peft lora"
    OPTS+=" --peft-lora-r ${LORA_RANK}"
    OPTS+=" --peft-lora-alpha ${LORA_ALPHA}"
    OPTS+=" --peft-lora-dropout ${LORA_DROPOUT}"
    # distiller
    OPTS+=" --projector-lr ${PROJECTOR_LR}"
    OPTS+=" --projector-config-path ${PROJECTOR_CONFIG_PATH}"
    # length
    OPTS+=" --max-length ${MAX_LENGTH}"
    OPTS+=" --max-prompt-length 256"
    # runtime
    OPTS+=" --do-train"
    OPTS+=" --do-valid"
    OPTS+=" --eval-gen"
    OPTS+=" --save-interval 1"
    OPTS+=" --eval-interval 1"
    OPTS+=" --log-interval 50"
    OPTS+=" --save-dir ${SAVE_PATH}"
    OPTS+=" --keep-best-n-checkpoints ${SAVE_BEST_N_CKPTS}"
    OPTS+=" --criterion ${CRITERION}"
    # seed
    OPTS+=" --seed ${SEED}"
    # deepspeed
    OPTS+=" --deepspeed"
    if [[ $PRECISION == "bf16" ]]; then
        OPTS+=" --deepspeed_config ${BASE_PATH}/configs/deepspeed/ds_config_bf16.json"
    elif [[ $PRECISION == "fp16" ]]; then
        OPTS+=" --deepspeed_config ${BASE_PATH}/configs/deepspeed/ds_config.json"
    elif [[ $PRECISION == "fp32" ]]; then
        OPTS+=" --deepspeed_config ${BASE_PATH}/configs/deepspeed/ds_config_fp32.json"
    fi
    # gen
    OPTS+=" --do-sample"
    OPTS+=" --top-k 0"
    OPTS+=" --top-p 1.0"
    OPTS+=" --temperature 1.0"

    CMD="${HOME}/Working/miniconda3/envs/dskd/bin/torchrun ${DISTRIBUTED_ARGS} ${BASE_PATH}/code/distillation.py ${OPTS}"
    echo "Running KD_RATE=${KD_RATE}, logs: ${SAVE_PATH}/train.log"
    ${CMD} >> "${SAVE_PATH}/train.log" 2>&1
done
