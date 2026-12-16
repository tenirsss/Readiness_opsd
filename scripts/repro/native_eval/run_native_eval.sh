#!/usr/bin/env bash
# Portable multi-GPU 7-domain (51,713-question) native evaluation harness for EviSD.
#
# Usage:
#   CUDA_VISIBLE_DEVICES=0,1,2,3 bash scripts/repro/native_eval/run_native_eval.sh [--check] <ckpt_name...>
#
# Where each <ckpt_name> is either:
#   - direct_<variant><step>  (resolved under $EVISD_OUTPUT_ROOT/training/direct_<variant>_<model>/checkpoints/global_step_<step>/actor)
#   - or <label>=<path_to_fsdp_actor_or_hf_dir>
set -euo pipefail

eval_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
repo=$(cd -- "$eval_dir/../../.." && pwd -P)

# Resolve trainer/eval Python environment.
if [[ -n ${EVISD_VENV:-} ]]; then
    python="$EVISD_VENV/bin/python"
elif [[ -x "$repo/.venv/reuse/bin/python" ]]; then
    python="$repo/.venv/reuse/bin/python"
elif [[ -x "$repo/.venv/evisd/bin/python" ]]; then
    python="$repo/.venv/evisd/bin/python"
else
    python=$(command -v python3 || command -v python)
fi

dataset=${EVISD_EVAL_DATASET:-"$repo/data/nq_hotpotqa_train/test.parquet"}
output_root=${EVISD_OUTPUT_ROOT:-"$repo/outputs/direct_3b"}
model_name=${EVISD_MODEL:-Qwen2.5-3B-Instruct}
merged_root=${EVISD_MERGED_MODELS_DIR:-"$output_root/merged_models"}
results=${EVISD_EVAL_OUTPUT_DIR:-"$output_root/evaluation"}
port=${EVISD_EVAL_PORT:-8015}
batch=${EVISD_EVAL_BATCH_PER_GPU:-50}

devices=${CUDA_VISIBLE_DEVICES:-0}
[[ $devices =~ ^[0-9]+(,[0-9]+)*$ ]] || { echo "Set CUDA_VISIBLE_DEVICES to a comma-separated GPU list" >&2; exit 2; }
IFS=, read -r -a gpus <<<"$devices"
declare -A seen_gpus=()
for gpu in "${gpus[@]}"; do
    [[ ! -v "seen_gpus[$gpu]" ]] || { echo "Duplicate GPU ID: $gpu" >&2; exit 2; }
    seen_gpus[$gpu]=1
done
shards=${#gpus[@]}

check_only=false
if [[ ${1:-} == --check ]]; then
    check_only=true
    shift
fi
if (( $# == 0 )); then
    echo "Usage: CUDA_VISIBLE_DEVICES=0,1,2,3 $0 [--check] <direct_<variant><step> | label=/path/to/ckpt>..." >&2
    exit 2
fi

declare -A models=() actors=()
names=()
report_names=()

for variant in orig frontier post frontier_post frontier_v25_post frontier_hcr frontier_poe frontier_cf_poe frontier_cf_traj_poe frontier_cf_k2p_poe frontier_cf_signed_act_k2p cf_signed_act_k2p frontier_cf_pos_act_k2p cf_pos_act_k2p frontier_cf_outcome_act_k2p cf_pos_global frontier_cf_comp cf_comp df_fkl_cf df_fkl df_rkl_cf df_fkl_pos_cf frontier_regime_post frontier_v3_unified_additive grpo_regime_post grpo_base; do
    for step in 100 200 300 400; do
        cname="direct_${variant}${step}"
        report_names+=("$cname")
        models[$cname]="$merged_root/$cname"
        actors[$cname]="$output_root/training/direct_${variant}_${model_name}/checkpoints/global_step_${step}/actor"
    done
done

for spec in "$@"; do
    if [[ $spec == *=* ]]; then
        label=${spec%%=*}
        src=${spec#*=}
        names+=("$label")
        report_names+=("$label")
        if [[ -s "$src/model.safetensors.index.json" || -s "$src/model.safetensors" ]]; then
            models[$label]="$src"
        else
            models[$label]="$merged_root/$label"
            actors[$label]="$src"
        fi
    else
        names+=("$spec")
    fi
done

check_model() {
    [[ -s "$1/config.json" && -s "$1/tokenizer.json" ]] || { echo "Incomplete merged model (missing config/tokenizer): $1" >&2; exit 1; }
    if [[ -s "$1/model.safetensors" ]]; then
        return 0
    fi
    [[ -s "$1/model.safetensors.index.json" ]] || { echo "Incomplete merged model (missing safetensors): $1" >&2; exit 1; }
}

[[ -x $python && -s $dataset ]] || { echo "Missing Python ($python) or 7-domain test parquet ($dataset)" >&2; exit 1; }
for name in "${names[@]}"; do
    if [[ -z $name || ! ${models[$name]+known} ]]; then
        echo "Unknown checkpoint: $name. Use direct_<variant><step> or label=/path/to/ckpt" >&2
        exit 2
    fi
    if [[ -d ${models[$name]} ]]; then
        check_model "${models[$name]}"
        continue
    fi
    actor=${actors[$name]:-}
    [[ -d "$actor" ]] || { echo "Missing actor checkpoint dir: $actor" >&2; exit 1; }
    for rank in {0..7}; do
        [[ -s "$actor/model_world_size_8_rank_$rank.pt" ]] || {
            echo "Missing FSDP shard: $actor/model_world_size_8_rank_$rank.pt" >&2; exit 1;
        }
    done
    [[ -s "$actor/config.json" && -s "$actor/tokenizer.json" ]] || {
        echo "Missing checkpoint config/tokenizer: $actor" >&2; exit 1;
    }
done

printf 'Checkpoints: %s\nGPU shards: %s\nDataset: %s\nResults: %s\n' "${names[*]}" "$devices" "$dataset" "$results"
if "$check_only"; then exit 0; fi

mkdir -p -- "$results" "$merged_root"
lock="$results/.run_all.lock"
exec 9>"$lock"
flock -n 9 || { echo "An evaluation queue is already running for $results" >&2; exit 1; }
exec > >(tee -a "$results/queue.log" 9>&-) 2>&1

declare -A workers=()
retriever_pid=
staging=
cleanup() {
    if (( ${#workers[@]} )); then
        kill -TERM "${workers[@]}" 2>/dev/null || true
        for pid in "${workers[@]}"; do wait "$pid" 2>/dev/null || true; done
    fi
    if [[ -n $retriever_pid ]]; then
        kill -TERM "$retriever_pid" 2>/dev/null || true
        wait "$retriever_pid" 2>/dev/null || true
    fi
    if [[ -n $staging ]]; then rm -rf -- "$staging"; fi
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 VLLM_NO_USAGE_STATS=1 TOKENIZERS_PARALLELISM=false
export VLLM_USE_V1=1 VLLM_ENABLE_V1_MULTIPROCESSING=0 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
export NO_PROXY="${NO_PROXY:+$NO_PROXY,}127.0.0.1,localhost"
export no_proxy="$NO_PROXY"

CUDA_VISIBLE_DEVICES="$devices" "$python" - "$shards" <<'PY'
import sys, torch
gpus = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
if len(gpus) != int(sys.argv[1]):
    raise SystemExit(f"Wrong number of visible CUDA devices: {gpus}")
print(f"CUDA devices: {gpus}", flush=True)
PY

for name in "${names[@]}"; do
    target=${models[$name]}
    [[ ! -d $target ]] || continue
    exec 8>"$merged_root/.$name.merge.lock"
    flock 8
    if [[ -d $target ]]; then
        check_model "$target"
        exec 8>&-
        continue
    fi
    staging=$(mktemp -d "$merged_root/.merge-$name.XXXXXX")
    printf '[%s] Merging %s\n' "$(date -u)" "$name"
    CUDA_VISIBLE_DEVICES= PYTHONPATH="$repo" "$python" "$repo/scripts/model_merger.py" merge \
        --backend fsdp --local_dir "${actors[$name]}" --hf_model_path "${actors[$name]}" --target_dir "$staging" \
        2>&1 | tee -a "$results/merge_$name.log"
    check_model "$staging"
    mv -- "$staging" "$target"
    staging=
    exec 8>&-
done

url="http://127.0.0.1:$port/retrieve"
health="http://127.0.0.1:$port/openapi.json"
if curl --noproxy '*' -fsS --max-time 3 "$health" >/dev/null 2>&1; then
    echo "Port $port already serves HTTP. Set EVISD_EVAL_PORT to a free port." >&2
    exit 1
fi
EVISD_RETRIEVAL_PORT="$port" EVISD_RETRIEVAL_THREADS="${EVISD_EVAL_RETRIEVAL_THREADS:-}" \
    bash "$repo/retrieval_h8.sh" 9>&- >>"$results/retrieval.log" 2>&1 &
retriever_pid=$!
deadline=$((SECONDS + 900))
until curl --noproxy '*' -fsS --max-time 4 "$health" >/dev/null 2>&1; do
    if ! kill -0 "$retriever_pid" 2>/dev/null || (( SECONDS >= deadline )); then
        tail -n 25 "$results/retrieval.log" >&2
        exit 1
    fi
    sleep 4
done
kill -0 "$retriever_pid"
printf '[%s] Shared CPU retriever ready at %s\n' "$(date -u)" "$url"

for name in "${names[@]}"; do
    output="$results/$name"
    [[ ! -s "$output/summary.json" ]] || { echo "Already complete: $name"; continue; }
    printf '[%s] Evaluating %s on %s GPU(s)\n' "$(date -u)" "$name" "$shards"
    for rank in "${!gpus[@]}"; do
        printf -v shard 'shard_%02d' "$rank"
        dir="$output/$shard"
        mkdir -p "$dir"
        CUDA_VISIBLE_DEVICES="${gpus[rank]}" "$python" -u "$eval_dir/evaluate.py" \
            --model "${models[$name]}" --data "$dataset" --mode full --out "$dir" \
            --batch-size "$batch" --search-url "$url" --no-searchr1-comparison \
            --num-shards "$shards" --shard-index "$rank" 9>&- > >(tee -a "$dir/eval.log" 9>&-) 2>&1 &
        workers[$rank]=$!
    done
    while (( ${#workers[@]} )); do
        for rank in "${!workers[@]}"; do
            pid=${workers[$rank]}
            if kill -0 "$pid" 2>/dev/null; then continue; fi
            unset 'workers[$rank]'
            if ! wait "$pid"; then
                printf 'Checkpoint %s failed on shard %d. See %s/shard_%02d/eval.log\n' "$name" "$rank" "$output" "$rank" >&2
                exit 1
            fi
        done
        if (( ${#workers[@]} )); then sleep 2; fi
    done
    "$python" "$eval_dir/summarize_shards.py" --result-dir "$results" --data "$dataset" \
        --shards "$shards" --checkpoint "$name" "${report_names[@]}"
done
printf 'Native evaluation report: %s/summary_report.md\n' "$results"
