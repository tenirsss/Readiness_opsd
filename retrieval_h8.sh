#!/usr/bin/env bash
set -euo pipefail

repo_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
cd "$repo_dir"
if [[ -n ${EVISD_RETRIEVER_ENV:-} ]]; then
    retriever_env="$EVISD_RETRIEVER_ENV"
elif [[ -x "$repo_dir/.venv/retriever/bin/python" ]]; then
    retriever_env="$repo_dir/.venv/retriever"
else
    retriever_env="$repo_dir/../search_r1_exp/.venv/retriever"
fi
if [[ -d "$retriever_env/conda-meta" ]]; then
    source "${CONDA_SH:-/opt/conda/etc/profile.d/conda.sh}"
    conda activate "$retriever_env"
else
    source "$retriever_env/bin/activate"
fi

data_dir=${EVISD_RETRIEVAL_DATA_DIR:-"$repo_dir/data"}
index=$(realpath -e -- "$data_dir/e5_Flat.index")
corpus=$(realpath -e -- "$data_dir/wiki-18.jsonl")
encoder=$(realpath -e -- "$data_dir/e5-base-v2")
port=${EVISD_RETRIEVAL_PORT:-8000}
if [[ -n ${EVISD_RETRIEVAL_THREADS:-} ]]; then
    threads=$EVISD_RETRIEVAL_THREADS
else
    cpus=$(nproc 2>/dev/null || echo 8)
    if (( cpus >= 120 )); then threads=48
    elif (( cpus >= 64 )); then threads=32
    elif (( cpus >= 32 )); then threads=16
    else threads=8
    fi
fi

export CUDA_VISIBLE_DEVICES="" PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export HF_DATASETS_CACHE=${EVISD_CORPUS_CACHE:-"$repo_dir/outputs/h8/corpus-cache"}
export OMP_NUM_THREADS="$threads" MKL_NUM_THREADS="$threads" OPENBLAS_NUM_THREADS="$threads"

"$retriever_env/bin/python" - "$port" <<'PORT'
import socket
import sys
with socket.socket() as listener:
    listener.bind(("127.0.0.1", int(sys.argv[1])))
PORT

exec "$retriever_env/bin/python" search_r1/search/retrieval_server.py \
    --cpu --host 127.0.0.1 --port "$port" --topk 3 \
    --index_path "$index" --corpus_path "$corpus" --retriever_model "$encoder"
