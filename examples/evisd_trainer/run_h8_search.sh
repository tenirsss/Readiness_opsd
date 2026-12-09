#!/usr/bin/env bash
# Single-node EviSD training on eight H100/H200 GPUs.
set -euo pipefail

repo_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd -P)
cd "$repo_dir"
size=${1:-3b}
case "$size" in
    3b) model=Qwen2.5-3B-Instruct ;;
    7b) model=Qwen2.5-7B-Instruct ;;
    *) echo "Usage: $0 {3b|7b} [--check]" >&2; exit 2 ;;
esac
check_only=false
case "${2:-}" in
    --check) check_only=true ;;
    "") ;;
    *) echo "Usage: $0 {3b|7b} [--check]" >&2; exit 2 ;;
esac
(( $# <= 2 )) || { echo "Usage: $0 {3b|7b} [--check]" >&2; exit 2; }

venv=${EVISD_VENV:-"$repo_dir/.venv/reuse"}
source "$venv/bin/activate"
python="$venv/bin/python"
export PYTHONPATH="$repo_dir${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
export WANDB_MODE=${WANDB_MODE:-offline}
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}
export VLLM_USE_V1=1 VLLM_ENABLE_V1_MULTIPROCESSING=0
if [[ ! -x "${CUDA_HOME:-/usr/local/cuda}/bin/nvcc" && -x "$repo_dir/../envs/cuda_toolkit/bin/nvcc" ]]; then
    export CUDA_HOME="$repo_dir/../envs/cuda_toolkit"
fi
export NO_PROXY="${NO_PROXY:+$NO_PROXY,}127.0.0.1,localhost"
export no_proxy="$NO_PROXY"
export HIGHLIGHT_CONFIGS='<search>:0,0,255;</search>:0,0,255;<documents>:255,0,0;</documents>:255,0,0'

export BASE_MODEL=${EVISD_MODEL_DIR:-"$repo_dir/models/Qwen/$model"}
data_dir=${EVISD_DATA_DIR:-"$repo_dir/data/searchR1_processed_evidence"}
TRAIN_DATA="$data_dir/train.parquet"
VAL_DATA="$data_dir/test.parquet"
search_url=${EVISD_SEARCH_URL:-"http://127.0.0.1:${EVISD_RETRIEVAL_PORT:-8000}/retrieve"}
for file in "$BASE_MODEL/config.json" "$BASE_MODEL/tokenizer_config.json" "$TRAIN_DATA" "$VAL_DATA"; do
    [[ -s "$file" ]] || { echo "Missing input: $file" >&2; exit 1; }
done

evisd_lambda=0.2
evisd_beta=5
experiment_name="evisd_qwen2.5_${size}_lambda${evisd_lambda}_beta${evisd_beta}"
train_data_size=128
val_data_size=512
group_size=8

OUTPUT_ROOT=${EVISD_OUTPUT_ROOT:-"$repo_dir/outputs/h8"}
CASE_STUDY_DIR="$OUTPUT_ROOT/case_study/$experiment_name"
CHECKPOINT_DIR="$OUTPUT_ROOT/checkpoints/$experiment_name"
LOG_FILE="$OUTPUT_ROOT/logs/$experiment_name.log"
export TENSORBOARD_DIR="$OUTPUT_ROOT/tensorboard/$experiment_name"
export WANDB_DIR="$OUTPUT_ROOT/wandb/$experiment_name"

# The 80 GB profile leaves more room for FSDP and the privileged forward pass.
case "${EVISD_H8_PROFILE:-80}" in
    80) rollout_memory=0.60; ppo_micro_batch=4; log_prob_micro_batch=8 ;;
    141) rollout_memory=0.70; ppo_micro_batch=8; log_prob_micro_batch=16 ;;
    *) echo "EVISD_H8_PROFILE must be 80 or 141" >&2; exit 2 ;;
esac

overrides=(
    algorithm.adv_estimator=grpo
    data.train_files="$TRAIN_DATA"
    data.val_files="$VAL_DATA"
    data.train_batch_size=$train_data_size
    data.val_batch_size=$val_data_size
    data.max_prompt_length=4096
    data.max_response_length=512
    data.filter_overlong_prompts=True
    data.truncation='left'
    data.return_raw_chat=True
    actor_rollout_ref.model.path="$BASE_MODEL"
    actor_rollout_ref.actor.optim.lr=1e-6
    actor_rollout_ref.actor.optim.lr_warmup_steps_ratio=0.1
    actor_rollout_ref.model.use_remove_padding=True
    actor_rollout_ref.actor.ppo_mini_batch_size=256
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu="$ppo_micro_batch"
    actor_rollout_ref.actor.use_kl_loss=True
    actor_rollout_ref.actor.kl_loss_coef=0.001
    actor_rollout_ref.actor.kl_loss_type=low_var_kl
    actor_rollout_ref.model.enable_gradient_checkpointing=True
    actor_rollout_ref.actor.fsdp_config.param_offload=True
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=True
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu="$log_prob_micro_batch"
    actor_rollout_ref.rollout.tensor_model_parallel_size=1
    actor_rollout_ref.rollout.name=vllm
    actor_rollout_ref.rollout.gpu_memory_utilization="$rollout_memory"
    actor_rollout_ref.rollout.enable_chunked_prefill=True
    actor_rollout_ref.rollout.max_num_batched_tokens=32768
    actor_rollout_ref.rollout.enforce_eager=False
    actor_rollout_ref.rollout.free_cache_engine=False
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu="$log_prob_micro_batch"
    actor_rollout_ref.ref.fsdp_config.param_offload=True
    actor_rollout_ref.actor.use_invalid_action_penalty=True
    actor_rollout_ref.actor.invalid_action_penalty_coef=0.01
    algorithm.use_kl_in_reward=False
    algorithm.evisd.enable=True
    algorithm.evisd.teacher_context=evisd
    algorithm.evisd.lambda=$evisd_lambda
    algorithm.evisd.beta=$evisd_beta
    algorithm.evisd.action_only=True
    algorithm.evisd.include_search=True
    algorithm.evisd.include_answer=True
    algorithm.evisd.save_case_study=True
    algorithm.evisd.case_study_dir="$CASE_STUDY_DIR"
    env.env_name=search
    env.seed=0
    env.max_steps=4
    env.rollout.n=$group_size
    env.history_length=4
    env.search.search_url="$search_url"
    trainer.critic_warmup=0
    "trainer.logger=[console,tensorboard,wandb]"
    trainer.project_name='verl_agent_search'
    trainer.experiment_name=$experiment_name
    trainer.n_gpus_per_node=8
    trainer.ray_wait_register_center_timeout=600
    trainer.nnodes=1
    trainer.default_local_dir="$CHECKPOINT_DIR"
    trainer.default_hdfs_dir=null
    trainer.save_freq=100
    trainer.max_actor_ckpt_to_keep=1
    trainer.resume_mode=auto
    trainer.test_freq=100
    trainer.total_training_steps=300
    trainer.val_before_train=False
    +ray_init.address=local
)

if "$check_only"; then
    export CUDA_VISIBLE_DEVICES=""
    "$python" -c '
from pathlib import Path
import torch
import flash_attn_2_cuda, hydra, ray, tensorboard, tensordict, transformers, vllm, vllm._C, verl, wandb
from flash_attn import flash_attn_varlen_func
from torch.utils.tensorboard import SummaryWriter
from verl.trainer.main_evisd import EviSDTaskRunner
from verl.trainer.ppo.evisd_ray_trainer import EviSDRayTrainer
from verl.workers.fsdp_workers import ActorRolloutRefWorker
from verl.workers.rollout.vllm_rollout import vLLMRollout
from verl.workers.sharding_manager.fsdp_vllm import FSDPVLLMShardingManager
from agent_system.environments.env_package.search.envs import SearchMultiProcessEnv
from agent_system.environments.env_package.search.third_party.skyrl_gym.envs.search.env import SearchEnv
assert Path(verl.__file__).resolve().parent == Path.cwd() / "verl", verl.__file__
print(f"torch={torch.__version__} cuda={torch.version.cuda} vllm={vllm.__version__} ray={ray.__version__} transformers={transformers.__version__} verl={verl.__version__}", flush=True)
' >&2
    exec "$python" -m verl.trainer.main_evisd --cfg job --resolve "${overrides[@]}"
fi

"$python" - "${EVISD_H8_PROFILE:-80}" <<'GPU'
import sys
import torch

required_gib = 125 if sys.argv[1] == "141" else 75
devices = [torch.cuda.get_device_properties(i) for i in range(torch.cuda.device_count())]
if len(devices) != 8 or any(
    not any(model in device.name for model in ("H100", "H200"))
    or device.total_memory < required_gib * 1024**3
    for device in devices
):
    raise SystemExit(f"Expected eight visible H100/H200 GPUs for profile {sys.argv[1]}. Found: {devices}")
print("CUDA devices:", [device.name for device in devices], flush=True)
GPU
mkdir -p "$CASE_STUDY_DIR" "$CHECKPOINT_DIR" "$(dirname "$LOG_FILE")" "$TENSORBOARD_DIR" "$WANDB_DIR"
"$python" -m verl.trainer.main_evisd "${overrides[@]}" 2>&1 | tee -a "$LOG_FILE"
