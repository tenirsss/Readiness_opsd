#!/usr/bin/env bash
# Launch offline Qwen3-32B (vLLM TP=4) evidence compression for BrowseComp-Plus.
# Usage:
#   BCP_INPUT=/abs/path/to/browsecomp_plus_decrypted.jsonl \
#   BCP_OUTPUT_DIR=/abs/path/to/private/bcp_evisd_prep \
#   BCP_COMPRESS_MODEL=/abs/path/to/Qwen3-32B \
#   bash scripts/bcp/run_compress_bcp_evidence.sh [--dry-run]
set -euo pipefail

scripts_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
repo=$(cd -- "$scripts_dir/../.." && pwd -P)

if [[ -n ${EVISD_VENV:-} ]]; then
    venv="$EVISD_VENV"
elif [[ -x "$repo/.venv/reuse/bin/python" ]]; then
    venv="$repo/.venv/reuse"
elif [[ -x "$repo/.venv/evisd/bin/python" ]]; then
    venv="$repo/.venv/evisd"
else
    venv=""
fi

if [[ -n "$venv" ]]; then
    python="$venv/bin/python"
else
    python=$(command -v python3 || command -v python)
fi

input_path=${BCP_INPUT:?Set BCP_INPUT to the private browsecomp_plus_decrypted.jsonl path}
output_dir=${BCP_OUTPUT_DIR:?Set BCP_OUTPUT_DIR to a private output directory outside Git}
model_path=${BCP_COMPRESS_MODEL:-/inspire/hdd/global_public/public_models/Qwen/Qwen3-32B}
tp_size=${BCP_TP_SIZE:-4}
max_model_len=${BCP_MAX_MODEL_LEN:-8192}
gpu_mem=${BCP_GPU_MEM:-0.90}
chunk_size=${BCP_CHUNK_SIZE:-512}

mkdir -p "$output_dir"

export PYTHONPATH="$repo${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONNOUSERSITE=1
export PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export NO_PROXY="${NO_PROXY:+$NO_PROXY,}127.0.0.1,localhost"
export no_proxy="$NO_PROXY"

exec "$python" "$scripts_dir/compress_bcp_evidence.py" \
    --input "$input_path" \
    --output "$output_dir/bcp_compressed_evidence_830.jsonl" \
    --audit-output "$output_dir/compression_audit.json" \
    --model "$model_path" \
    --tp-size "$tp_size" \
    --max-model-len "$max_model_len" \
    --gpu-memory-utilization "$gpu_mem" \
    --chunk-size "$chunk_size" \
    "$@"
