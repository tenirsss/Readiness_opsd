# EviSD-Extended: Agent-Ready End-to-End Reproduction Guide

> **Target audience**: A fresh AI coding agent or researcher cloning this repository on the Inspire (启智) cluster (or any 8×H100 / 8×H200 / 4×H100 Linux GPU cluster). Following this document step-by-step reproduces our full **Direct 3B** training runs, ablations, and **51,713-question 7-domain native evaluations** using only this repo, our Docker image, public-space base models, and public HuggingFace datasets.
>
> **Looking for the detailed method formulation, failure lessons, code dataflow, and modification guide?** Read **[METHOD.md](METHOD.md)** first.

---

## 1. Repository Overview & What Changed vs. Upstream EviSD

This repository extends [JiananXie/EviSD](https://github.com/JiananXie/EviSD) with:

1. **Dynamic Frontier Teacher Privilege** (`verl/trainer/ppo/teacher_privilege.py`):
   - `teacher_privilege.enable_remaining_mask=True` & `enable_hop_progressive=True` (`coverage_recall_thresh=0.65`, `empty_gap_mode=penalize`) to dynamically gate privileged supporting evidence by already-retrieved coverage and hop progress.
2. **Post-Readiness Credit Assignment & Counterfactual Attribution Fusion Variants** (`verl/trainer/ppo/post_readiness.py`, `verl/trainer/ppo/evisd_utils.py`, `verl/trainer/ppo/evisd_ray_trainer.py`, `verl/workers/fsdp_workers.py`):
   - `post` (`group_zscore_mult` / `multiplicative`) — standalone post-readiness ablation.
   - `frontier_post` — Dynamic Frontier + multiplicative post-readiness.
   - `frontier_v25_post` (`regime_aware_additive`, `action_only`, `enable_k1=False`, `tau_turn2plus=2.5`, `k2p_neg_deadzone=1.0`, `group_gate_mode=skip_all_correct`).
   - `frontier_hcr` — Hierarchical Credit Redistribution (`pre_injection_mode=hcr_token_reweight`, `post_readiness.mode=hcr_turn_reweight`).
   - `frontier_poe` — PoE Log-Ratio Fusion (`post_readiness.mode=poe_log_ratio`, `beta_post=0.8`).
   - `frontier_cf_poe` — Dual Self-Interventional Ex-Post Counterfactual Tool Attribution (`post_readiness.mode=cf_attr_poe`, `beta_post=0.45`, `clip_post=3.0`).
   - `frontier_cf_traj_poe` — Within-Trajectory Counterfactual Tool Attribution (`post_readiness.mode=cf_attr_traj_poe`, `beta_post=0.45`, `clip_post=3.0`).
   - `frontier_cf_k2p_poe` — Turn >= 2 Counterfactual Attribution with same-doc pooling (`enable_k1=False`, `dedup_doc_u=True`).
   - `frontier_cf_signed_act_k2p` — Direct-Action Advantage-Signed Turn >= 2 Counterfactual Attribution (`enable_k1=False`, `dedup_doc_u=True`, `cf_direct_action=True`, `cf_sign_by_adv=True`, `cf_center_scope=uid_k`, `beta_post=0.45`, `clip_post=3.0`).
   - `frontier_cf_pos_act_k2p` / `cf_pos_act_k2p` / `frontier_cf_outcome_act_k2p` — Zero-Bias Within-Outcome Subgroup-Centered Direct-Action CF Attribution (`cf_center_scope=uid_k_pos_only` or `uid_k_outcome`, eliminating the mixed-group $\operatorname{Cov}(\operatorname{sign}(A), U) > 0$ bias).
   - `frontier_cf_comp` / `cf_pos_global` — **Wave 3 Complementary EviSD** (`cf_center_scope=uid_k_pos_only`, `cf_scale_scope=global`, and for `frontier_cf_comp`, `cf_unannotated_only=True`): eliminates $k=3$ per-step std noise amplification and eliminates mid-training Pre/Post conflict on annotated HotpotQA turns (also cutting CF forward compute by ~55%).
3. **High-Throughput CPU FAISS Retrieval & H100/H200 Profiles**:
   - `retrieval_h8.sh` + `search_r1/search/retrieval_server.py`: auto-scales CPU FAISS OpenMP/MKL threads by container `nproc` (`>=120` → 48 threads; `>=64` → 32 threads; `>=32` → 16 threads; else 8).
   - `scripts/repro/run_direct_3b.sh`: supports `EVISD_H8_PROFILE={80, 80_fast, 141, 141_fast}` and single-command foreground launch (`--with-retrieval`) via `scripts/repro/launch_with_retrieval.py`.
4. **Portable 51,713-Question 7-Domain Native Evaluation Harness**:
   - `scripts/repro/native_eval/{run_native_eval.sh, evaluate.py, summarize_shards.py}`: auto-merges 8-rank FSDP actor checkpoints via `scripts/model_merger.py`, starts a local CPU FAISS retriever, runs multi-GPU sharded greedy vLLM rollout through the exact native `SearchEnvironmentManager` + `TrajectoryCollector`, and writes per-checkpoint `summary.json` and combined `summary_report.md`.
5. **Offline Counterfactual Diagnostics & Unit/Regression Test Suite**:
   - `scripts/diagnose_counterfactual_tool_attr.py` and `scripts/diagnose_counterfactual_tool_attr_v2.py` (offline direct-action / full-response counterfactual attribution vs. stop-odds diagnostics).
   - 10 standalone unit/regression test scripts under `tests/test_*.py` covering all modes (`dyn_frontier`, `post_readiness`, `additive_readiness`, `regime_aware`, `v25`, `unified_additive_v3`, `hcr_redistribution`, `poe_log_ratio`, `cf_attr_poe`, `direct_dataset_compat`).

### Key Files Added / Modified
| Path | Role |
|---|---|
| `verl/trainer/ppo/teacher_privilege.py` | Dynamic frontier remaining-evidence masking & hop-progressive privilege |
| `verl/trainer/ppo/post_readiness.py` | Post-readiness & actor self-interventional counterfactual attribution modes (`multiplicative`, `regime_aware_additive`, `hcr_turn_reweight`, `poe_log_ratio`, `cf_attr_poe`, `cf_attr_traj_poe`) |
| `verl/trainer/ppo/evisd_ray_trainer.py` | Training loop integration, counterfactual pair scoring, `save_before_validation`, action credit & diagnostics logging |
| `verl/trainer/ppo/evisd_teacher.py` | Privileged context extraction (`_extract_supporting_evidence`, `_extract_answer_aliases`) |
| `verl/trainer/ppo/evisd_utils.py` | Pre-injection modes, advantage-signed post log-odds modulation (`sign_post_by_adv`), & config validation |
| `verl/workers/fsdp_workers.py` | `ActorRolloutRefWorker.compute_post_readiness` FSDP forward worker |
| `verl/trainer/config/ppo_trainer.yaml` | Default Hydra config sections for `algorithm.evisd`, `teacher_privilege`, `post_readiness` (incl. `dedup_doc_u`, `cf_direct_action`, `cf_sign_by_adv`, `cf_center_scope`, `cf_scale_scope`, `cf_unannotated_only`) |
| `agent_system/environments/env_package/search/projection.py` | Search action parsing & formatting |
| `search_r1/search/retrieval_server.py` | Local HTTP FAISS retrieval server (`/retrieve`, `/openapi.json`) |
| `retrieval_h8.sh` | Portable CPU FAISS server launcher with `nproc`-based thread auto-scaling |
| `scripts/check_evisd_evidence.py` | Dataset schema/answer audit & evidence-complete subset builder |
| `scripts/diagnose_counterfactual_tool_attr*.py` | Offline counterfactual tool attribution diagnostics (v1 & v2 direct-action/full-response) |
| `scripts/repro/run_direct_3b.sh` | Unified portable 8-GPU training launcher for all Direct 3B/7B variants |
| `scripts/repro/launch_with_retrieval.py` | Co-launches CPU FAISS retriever + trainer in one foreground job with clean shutdown |
| `scripts/repro/native_eval/` | Portable multi-GPU 51,713-question 7-domain native evaluation harness |
| `requirements-retriever.txt` | Isolated CPU FAISS retrieval server Python dependencies |
| `tests/test_*.py` | 10 unit & numerical regression test suites (including `tests/test_cf_attr_poe.py`) |

---

## 2. Docker Image & Python Environments

### 2.1 Docker Image (Inspire Cluster)
- **Public Image (Recommended for `qzcli` submissions)**: Look up **`browse:1.0`** in Inspire's **Public Images (公开镜像)** list and submit with `--image-type SOURCE_PUBLIC` (using `SOURCE_PRIVATE` on a public image will fail registry authentication).
  - *(Legacy note: internal baseline runs used private image `docker.sii.shaipower.online/inspire-studio/csy-browse:2.0` with `SOURCE_PRIVATE`; for `qzcli` / cross-account runs, use the public **`browse:1.0`** image instead.)*
- **Host Driver / Compute Groups**:
  - Training (8×H100 80GB, 160 CPU, 1800 GiB RAM/SHM): `训练区-H100-cuda13.2版本-183核` (or `开发区-H100-cuda13.2版本-183核`)
  - Evaluation (4×H100 80GB, 80 CPU, 900 GiB RAM/SHM): `开发区-H100-cuda13.2版本-183核` (note: on Inspire, `训练区` restricts 4-GPU jobs to `low` priority, whereas `开发区` allows normal/high priority)

> **Important Environment Note**: If the container's base `/opt/conda` does **not** pre-bundle `torch`, `vllm`, `ray`, `flash-attn`, or `faiss`, create (or mount) the two isolated Python environments below on persistent storage so the trainer/vLLM stack and the CPU FAISS retriever never conflict on `numpy` / `torch` / `transformers` versions.

### 2.2 Environment A — Trainer & Evaluator (`.venv/evisd` or conda env)

Two verified working stacks:
- **Verified Production Stack (Python 3.12, CUDA 12.6/12.8/13.2 host driver — used in all runs below)**:
  - `torch==2.7.1` (`+cu126` or `+cu128`), `vllm==0.10.0`, `flash-attn==2.8.3`, `ray==2.59.0`, `transformers==4.57.6`, `tensordict==0.10.0`, `hydra-core==1.3.8`, `omegaconf==2.3.1`, `datasets==3.6.0`, `pyarrow==19.0.1`, `gym==0.26.2`, `gymnasium==1.0.0`, `wandb==0.31.0`, `accelerate==1.15.0`, `peft==0.21.2`, `codetiming==1.4.0`, `torchdata==0.11.0`, `pylatexenc==2.11`, `dill==0.3.8`, `tensorboard`
- **Upstream Pinned Stack (Python 3.10, CUDA 12.8 — see `requirements.txt`)**:
  - `torch==2.8.0` (`+cu128`), `vllm==0.11.0`, `flash-attn==2.7.4.post1`, `ray[default]==2.50.0`, `transformers==4.55.2`, `numpy==1.26.4`, etc.

Example setup using `conda` / `pip` (store on persistent disk, e.g. `<REPO>/.venv/evisd`):
```bash
cd /path/to/EviSD
conda create -p "$PWD/.venv/evisd" python=3.10.15 -y
conda activate "$PWD/.venv/evisd"
conda install numpy=1.26.4 -y

pip install torch==2.8.0 torchvision==0.23.0 torchaudio==2.8.0 \
  --index-url https://download.pytorch.org/whl/cu128
pip install flash-attn==2.7.4.post1 --no-build-isolation --no-cache-dir
pip install -r requirements.txt
pip install tensorboard
```
*(Set `export EVISD_VENV=/path/to/your/env` if your env lives outside `.venv/evisd` or `.venv/reuse`. All scripts automatically inject `PYTHONPATH=$REPO_ROOT`, so `verl` and `agent_system` are imported directly from the repo.)*

### 2.3 Environment B — Isolated CPU FAISS Retriever (`.venv/retriever`)

Keep the CPU retrieval server in its own lightweight Python 3.10 environment (tested with `faiss-cpu 1.8.0`, `torch 2.4.0`, `transformers 4.46.3`, `datasets 2.21.0`, `fastapi 0.115.6`, `uvicorn 0.54.0`, `numpy 1.26.4`):

```bash
cd /path/to/EviSD
conda create -p "$PWD/.venv/retriever" python=3.10 -y
"$PWD/.venv/retriever/bin/pip" install -r requirements-retriever.txt
```
`retrieval_h8.sh` automatically discovers `$REPO/.venv/retriever` (or override via `export EVISD_RETRIEVER_ENV=/path/to/retriever`).

---

## 3. Complete External Assets & Datasets Manifest

Besides the Docker image and this GitHub repo, reproducing training + 7-domain evaluation requires **only the 5 external assets below** (base LLM from Inspire public space or HuggingFace, plus 4 public HuggingFace repos):

| # | Asset | Size | Inspire Public Path / HuggingFace Source | Required Local Path in `EviSD/` | Purpose |
|---|---|---:|---|---|---|
| 1 | **Base LLM (3B)** | 5.8 GB | **Inspire Public**: `/inspire/hdd/global_public/public_models/Qwen/Qwen2.5-3B-Instruct`<br>**HF**: `Qwen/Qwen2.5-3B-Instruct` | `models/Qwen/Qwen2.5-3B-Instruct` | Actor / Ref / Teacher base model (all Direct 3B runs) |
| 1b | *(Optional)* Base LLM (7B) | 15 GB | **Inspire Public**: `/inspire/hdd/global_public/public_models/Qwen/Qwen2.5-7B-Instruct`<br>**HF**: `Qwen/Qwen2.5-7B-Instruct` | `models/Qwen/Qwen2.5-7B-Instruct` | Optional 7B scaling (`EVISD_MODEL=Qwen2.5-7B-Instruct`) |
| 2 | **Dense Retriever Encoder** | 509 MB | **HF**: `intfloat/e5-base-v2` | `data/e5-base-v2` | Query encoder for CPU FAISS retrieval server |
| 3 | **Wiki-18 FAISS Index** | 61 GB | **HF**: `PeterJinGo/wiki-18-e5-index` (`part_aa`, `part_ab`) | `data/e5_Flat.index` | Flat E5 dense index over 21M Wikipedia-18 passages |
| 4 | **Wiki-18 Corpus** | 14 GB | **HF**: `PeterJinGo/wiki-18-corpus` (`wiki-18.jsonl.gz`) | `data/wiki-18.jsonl` | Passage text lookup for retrieval server |
| 5 | **NQ+HotpotQA Train & 7-Domain Test** | 407 MB | **HF**: `PeterJinGo/nq_hotpotqa_train` (`train.parquet`, `test.parquet`) | `data/nq_hotpotqa_train/{train,test}.parquet` | Raw source for training (`169,615` rows) **and** exact 7-domain native eval (`51,713` rows) |

> **Disk & Memory Budget**: ~85 GB disk for retrieval assets + datasets + base 3B model (plus ~36 GB per saved 8-rank FSDP checkpoint, up to 3 kept = ~108 GB per run). The CPU FAISS server loads the 61 GB index + 14 GB corpus into host RAM (~120–150 GB RAM footprint); 4-GPU (900 GiB RAM) and 8-GPU (1800 GiB RAM) H100/H200 containers have ample headroom.

### 3.1 Step-by-Step Asset Preparation Commands

#### Step A: Link Base Models (Inspire Public Space)
```bash
cd /path/to/EviSD
mkdir -p models/Qwen data

# On Inspire cluster (zero download, instant symlink):
ln -s /inspire/hdd/global_public/public_models/Qwen/Qwen2.5-3B-Instruct models/Qwen/Qwen2.5-3B-Instruct
ln -s /inspire/hdd/global_public/public_models/Qwen/Qwen2.5-7B-Instruct models/Qwen/Qwen2.5-7B-Instruct

# If outside Inspire, download from HuggingFace instead:
# huggingface-cli download Qwen/Qwen2.5-3B-Instruct --local-dir models/Qwen/Qwen2.5-3B-Instruct
```

#### Step B: Download Retrieval Assets & Raw Dataset (HuggingFace)
```bash
cd /path/to/EviSD

# 1. E5 encoder (509 MB)
huggingface-cli download intfloat/e5-base-v2 --local-dir data/e5-base-v2

# 2. Wiki-18 FAISS index (61 GB, split into part_aa + part_ab)
huggingface-cli download --repo-type dataset PeterJinGo/wiki-18-e5-index --local-dir data/wiki18_index_raw
cat data/wiki18_index_raw/part_aa data/wiki18_index_raw/part_ab > data/e5_Flat.index

# 3. Wiki-18 corpus (14 GB uncompressed)
huggingface-cli download --repo-type dataset PeterJinGo/wiki-18-corpus --local-dir data/wiki18_corpus_raw
gzip -dc data/wiki18_corpus_raw/wiki-18.jsonl.gz > data/wiki-18.jsonl

# 4. NQ + HotpotQA training & 7-domain test dataset (407 MB)
huggingface-cli download --repo-type dataset PeterJinGo/nq_hotpotqa_train --local-dir data/nq_hotpotqa_train
```

#### Step C: Run Deterministic Two-Step Data Preprocessing
```bash
cd /path/to/EviSD
source .venv/evisd/bin/activate   # or your trainer python env
export PYTHONPATH="$PWD"

# 1. Build Direct processed dataset (169,615 NQ+HotpotQA train; 51,713 7-domain test)
python examples/data_preprocess/preprocess_search_r1_dataset.py \
  --local_data_dir data/nq_hotpotqa_train \
  --local_dir data/searchR1_processed_direct

# 2. Build Evidence-complete subset (90,425 HotpotQA train; 2,088 HotpotQA fast val)
python scripts/check_evisd_evidence.py \
  data/searchR1_processed_direct \
  --write-evidence-subset data/searchR1_processed_evidence
```

Expected dataset row counts after preprocessing:
| File | Rows | Domain Composition | Used By |
|---|---:|---|---|
| `data/nq_hotpotqa_train/test.parquet` | `51,713` | `nq` 3,610 · `triviaqa` 11,313 · `popqa` 14,267 · `hotpotqa` 7,405 · `2wikimultihopqa` 12,576 · `musique` 2,417 · `bamboogle` 125 | **7-Domain Native Evaluation** (`evaluate.py`) |
| `data/searchR1_processed_direct/train.parquet` | `169,615` | `nq` 79,168 · `hotpotqa` 90,447 | **Direct 3B Training** (`EVISD_TRAIN_FILE`) |
| `data/searchR1_processed_direct/test.parquet` | `51,713` | All 7 domains | Optional full in-train val (`orig`, `frontier`) |
| `data/searchR1_processed_evidence/test.parquet` | `2,088` | `hotpotqa` 2,088 (all evidence-complete) | Lightweight in-train val at step 100/200/300 |

---

## 4. Preflight & Regression Verification (CPU-Only, <30 Seconds)

Before burning GPU hours, run the unit/regression suite and zero-GPU Hydra preflight:

```bash
cd /path/to/EviSD
source .venv/evisd/bin/activate   # or .venv/reuse/bin/activate
export PYTHONPATH="$PWD"

# 1. Run all algorithmic & dataset-compatibility regression test scripts (CPU-only, no pytest required)
CUDA_VISIBLE_DEVICES="" python tests/test_post_readiness_sanity.py --cpu-only
for t in \
  tests/test_additive_readiness.py \
  tests/test_regime_aware_readiness.py \
  tests/test_v25_regime_post.py \
  tests/test_unified_additive_v3.py \
  tests/test_hcr_redistribution.py \
  tests/test_poe_log_ratio.py \
  tests/test_cf_attr_poe.py \
  tests/test_direct_dataset_compat.py; do
  CUDA_VISIBLE_DEVICES="" python "$t"
done

# 2. Zero-GPU Hydra + import + dataset + tokenizer preflight for any variant
bash scripts/repro/run_direct_3b.sh frontier --check
bash scripts/repro/run_direct_3b.sh post --check
bash scripts/repro/run_direct_3b.sh frontier_post --check
bash scripts/repro/run_direct_3b.sh frontier_v25_post --check
bash scripts/repro/run_direct_3b.sh frontier_hcr --check
bash scripts/repro/run_direct_3b.sh frontier_poe --check
bash scripts/repro/run_direct_3b.sh frontier_cf_poe --check
bash scripts/repro/run_direct_3b.sh frontier_cf_traj_poe --check
bash scripts/repro/run_direct_3b.sh frontier_cf_k2p_poe --check
bash scripts/repro/run_direct_3b.sh frontier_cf_signed_act_k2p --check
```

---

## 5. Reproducing Training (Single-Node 8×H100 / 8×H200)

### 5.1 Hardware & Speed Profiles (`EVISD_H8_PROFILE`)
| Profile | Target GPU | `rollout.gpu_mem` | `ppo_micro_batch` | `logprob_micro_batch` | `post_micro_batch` | `actor_offload` | `ref_offload` | Typical 300-step Wall Time |
|---|---|---:|---:|---:|---:|---|---|---|
| `80_fast` *(default)* | **8× H100 80GB (160 CPU)** | `0.45` | `8` | `16` | `16` | `True` | `False` | **~14.5–15 h** (w/ 48 FAISS threads) |
| `80` | 8× H100 80GB (conservative) | `0.60` | `4` | `8` | `4` | `True` | `True` | ~19–22 h |
| `141_fast` | **8× H200 141GB (160 CPU)** | `0.60` | `16` | `32` | `16` | `False` | `False` | Fastest on H200 |
| `141` | 8× H200 141GB (conservative) | `0.70` | `8` | `16` | `8` | `True` | `True` | — |

### 5.2 Supported Variants (`scripts/repro/run_direct_3b.sh <variant>`)
| Variant | Description | Key Overrides |
|---|---|---|
| `orig` | Vanilla EviSD baseline | `frontier=False, post=False` |
| `frontier` | Dynamic Frontier Teacher Privilege | `enable_remaining_mask=True, enable_hop_progressive=True, post=False` |
| `post` | Post-Readiness standalone ablation | `frontier=False, post=True, mode=group_zscore_mult, injection_mode=multiplicative` |
| `frontier_post` | Dynamic Frontier + Post-Readiness (mult) | `frontier=True, post=True` |
| `frontier_v25_post` | Dynamic Frontier + Regime-Aware Additive v2.5 | `mode=regime_aware_additive, alpha=0.15, action_only, enable_k1=False, tau_turn2plus=2.5, k2p_neg_deadzone=1.0, skip_all_correct` |
| `frontier_hcr` | Dynamic Frontier + HCR Credit Redistribution | `pre_injection_mode=hcr_token_reweight (eta=0.25, clip=2.0), post=hcr_turn_reweight (eta=0.5, clip=3.0)` |
| `frontier_poe` | Dynamic Frontier + PoE Log-Ratio Fusion | `post_readiness.mode=poe_log_ratio, beta_post=0.8` |
| `frontier_cf_poe` | Dynamic Frontier + Counterfactual Tool Attribution PoE | `post_readiness.mode=cf_attr_poe, beta_post=0.45, clip_post=3.0` |
| `frontier_cf_traj_poe` | Dynamic Frontier + Within-Trajectory CF Attribution | `post_readiness.mode=cf_attr_traj_poe, beta_post=0.45, clip_post=3.0` |
| `frontier_cf_k2p_poe` | Dynamic Frontier + Turn>=2 Dedup-Doc CF Attribution | `post_readiness.mode=cf_attr_poe, enable_k1=False, dedup_doc_u=True, beta_post=0.45, clip_post=3.0` |
| `frontier_cf_signed_act_k2p` | Dynamic Frontier + Direct-Action Adv-Signed Turn>=2 CF Attribution (mixed `uid_k`) | `post_readiness.mode=cf_attr_poe, enable_k1=False, dedup_doc_u=True, cf_direct_action=True, cf_sign_by_adv=True, cf_center_scope=uid_k, beta_post=0.45, clip_post=3.0` |
| `frontier_cf_pos_act_k2p` | Zero-Bias Winner-Only Direct-Action CF Attribution (`A>0` subgroup centering) | `post_readiness.mode=cf_attr_poe, enable_k1=False, dedup_doc_u=True, cf_direct_action=True, cf_sign_by_adv=True, cf_center_scope=uid_k_pos_only, beta_post=0.45, clip_post=3.0` |
| `cf_pos_act_k2p` | Standalone Zero-Bias Winner-Only CF Ablation (no Frontier) | `frontier=False, post_readiness.mode=cf_attr_poe, enable_k1=False, dedup_doc_u=True, cf_direct_action=True, cf_sign_by_adv=True, cf_center_scope=uid_k_pos_only, beta_post=0.45, clip_post=3.0` |
| `frontier_cf_outcome_act_k2p` | Zero-Bias Both-Outcome Direct-Action CF Attribution (`(uid, k, sign(A))` subgroup centering) | `post_readiness.mode=cf_attr_poe, enable_k1=False, dedup_doc_u=True, cf_direct_action=True, cf_sign_by_adv=True, cf_center_scope=uid_k_outcome, beta_post=0.45, clip_post=3.0` |
| `cf_pos_global` | Standalone Zero-Bias Winner-Only CF + Global $\sigma$ | `frontier=False, ..., cf_center_scope=uid_k_pos_only, cf_scale_scope=global` |
| **`cf_comp`** | **Wave 3 Strict 2×2 Ex-Post Ablation** (static EviSD + Global-$\sigma$ Zero-Bias CF on unannotated; exact counterpart of `frontier_cf_comp` with `frontier=False`) | `frontier=False, post_readiness.mode=cf_attr_poe, enable_k1=False, dedup_doc_u=True, cf_direct_action=True, cf_sign_by_adv=True, cf_center_scope=uid_k_pos_only, cf_scale_scope=global, cf_unannotated_only=True, beta_post=0.45, clip_post=3.0` |
| **`frontier_cf_comp`** | **Wave 3 Main Complementary EviSD** (Frontier on annotated + Global-$\sigma$ Zero-Bias CF on unannotated) | `frontier=True, post_readiness.mode=cf_attr_poe, enable_k1=False, dedup_doc_u=True, cf_direct_action=True, cf_sign_by_adv=True, cf_center_scope=uid_k_pos_only, cf_scale_scope=global, cf_unannotated_only=True, beta_post=0.45, clip_post=3.0` |
| `grpo_base` | Pure GRPO baseline (`verl.trainer.main_ppo`, no EviSD pre or post) | `pre=False, frontier=False, post=False` |
| `df_fkl_cf` / `df_fkl` | Wave 4 v1 Dynamic Frontier Top-K Forward-KL (`coef=0.25`, entropy-explosion ablation) | `pre_injection_mode=df_fkl, use_df_fkl_loss=True, df_fkl_mode=fkl` |
| `df_fkl_pos_cf` | Wave 4 v2 Winner-Gated Forward-KL + CF (`coef=0.05`) | `pre_injection_mode=df_fkl, df_fkl_positive_only=True, df_fkl_mode=fkl, df_fkl_coef=0.05` |
| `df_rkl_cf` | Wave 4 v2 Mode-Seeking Reverse-KL + CF (`coef=0.05`; set `post_readiness.enable=False` for pure `df_rkl`) | `pre_injection_mode=df_fkl, df_fkl_mode=rkl, df_fkl_coef=0.05, df_fkl_max_kl=5.0` |
| `cf_signed_act_k2p` | Standalone New Post Ablation (mixed `uid_k`, legacy Wave 1) | `frontier=False, post_readiness.mode=cf_attr_poe, enable_k1=False, dedup_doc_u=True, cf_direct_action=True, cf_sign_by_adv=True, beta_post=0.45, clip_post=3.0` |

### 5.3 Launch Command (Foreground Single-Job with Built-In CPU Retriever)

```bash
# On an 8x H100 80GB (160 CPU, 1800 GiB RAM) node:
cd /path/to/EviSD
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
EVISD_H8_PROFILE=80_fast \
EVISD_RETRIEVAL_THREADS=48 \
EVISD_RETRIEVAL_PORT=8014 \
bash scripts/repro/run_direct_3b.sh frontier --with-retrieval \
  2>&1 | tee outputs/direct_3b/run_direct_frontier.log

# On an 8x H200 141GB node, simply switch to EVISD_H8_PROFILE=141_fast.
```

Checkpoints are saved every 100 steps (`global_step_100`, `global_step_200`, `global_step_300`) before validation (`save_before_validation=True`) under:
```text
$EVISD_OUTPUT_ROOT/training/direct_<variant>_Qwen2.5-3B-Instruct/checkpoints/global_step_{100,200,300}/actor/
```

### 5.4 Inspire Cluster `qzcli` Submission Template (8×H100)
> **Image Selection Tip**: When submitting via `qzcli`, look up the public image **`browse:1.0`** (公开镜像 `browse:1.0`) on Inspire to get its full registry URL, and pass `--image-type SOURCE_PUBLIC`.

```bash
export NO_PROXY="${NO_PROXY:+$NO_PROXY,}.sii.edu.cn"
export no_proxy="$NO_PROXY"

# Replace <PUBLIC_BROWSE_1_0_IMAGE> with the full registry URL of Inspire public image `browse:1.0`
qzcli create \
  --name "evisd-direct-frontier" \
  --workspace "分布式训练空间" \
  --project "<YOUR_PROJECT_ID>" \
  --compute-group "训练区-H100-cuda13.2版本-183核" \
  --spec "7166bd2e-6cbe-4bd9-be38-762d11003e7f" \
  --image "<PUBLIC_BROWSE_1_0_IMAGE>" \
  --image-type "SOURCE_PUBLIC" \
  --instances 1 \
  --shm 1800 \
  --priority 4 \
  --command "bash -o pipefail -c 'cd /path/to/EviSD && mkdir -p outputs/direct_3b && CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 EVISD_H8_PROFILE=80_fast EVISD_RETRIEVAL_THREADS=48 bash scripts/repro/run_direct_3b.sh frontier --with-retrieval 2>&1 | tee -a outputs/direct_3b/run_direct_frontier.log'"
```

---

## 6. Reproducing 51,713-Question 7-Domain Native Evaluation (4×H100)

Recommended hardware: **4× H100 80GB (`4卡80核`, 900 GiB RAM/SHM)** with **`EVISD_EVAL_RETRIEVAL_THREADS=32`** (~2–2.5 hours per checkpoint; 8 GPUs are bottlenecked by single-process CPU FAISS concurrency).

```bash
cd /path/to/EviSD

# 1. Zero-GPU preflight check (verifies all 8 FSDP shards + test.parquet)
CUDA_VISIBLE_DEVICES=0,1,2,3 \
bash scripts/repro/native_eval/run_native_eval.sh --check \
  direct_frontier300 direct_post300

# 2. Full 4-GPU sharded evaluation (auto-merges FSDP->HF, starts CPU FAISS on port 8015, writes summary_report.md)
CUDA_VISIBLE_DEVICES=0,1,2,3 \
EVISD_EVAL_RETRIEVAL_THREADS=32 \
bash scripts/repro/native_eval/run_native_eval.sh \
  direct_frontier300 direct_frontier200 direct_frontier100 \
  2>&1 | tee outputs/direct_3b/evaluation/run_eval_frontier.log

# You can also evaluate any arbitrary FSDP actor dir or merged HF model via label=path:
# CUDA_VISIBLE_DEVICES=0,1,2,3 EVISD_EVAL_RETRIEVAL_THREADS=32 \
#   bash scripts/repro/native_eval/run_native_eval.sh my_ckpt=/abs/path/to/global_step_300/actor
```

Outputs are written to `$EVISD_EVAL_OUTPUT_DIR` (default `outputs/direct_3b/evaluation/`):
- `<ckpt>/shard_0{0..3}/predictions.jsonl` — full per-question trajectories & EM scores (resumable on restart)
- `<ckpt>/summary.json` — verified 51,713-row per-domain EM, valid answer rate, mean searches, mean turns
- `summary_report.md` — combined 7-domain Markdown comparison table

> **Parallel Evaluations**: `run_native_eval.sh` acquires a per-output-directory `flock` (`.run_all.lock`). To run two 4-GPU evaluation jobs in parallel on separate nodes, simply set distinct `EVISD_EVAL_OUTPUT_DIR` paths (e.g., `outputs/direct_3b/evaluation_runA` vs `evaluation_runB`).

---

## 7. Reference Benchmark Results (Direct 3B, 7B & BrowseComp-Plus)

All Wiki-18 numbers below are from our verified **51,713-question** greedy native rollout (`temperature=0`, `topk=3`, `max_steps=4`, `max_prompt_length=4096`, `max_response_length=512`, Wiki-18 E5-Flat CPU retriever).

### 7.1 Legacy Direct 3B Progression (Wave 0–1)

| Domain (Rows) | `orig300` | `frontier300` | `post300` | `frontier_post300` | `v25_post300` | `hcr300` | `poe300` | `cf_poe300` | `cf_k2p_poe300` | `cf_signed_act_k2p300` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| NQ (3,610) | 47.09% | 46.34% | 47.09% | 47.15% | 46.32% | 46.76% | 47.20% | 47.15% | 45.18% | 45.60% |
| TriviaQA (11,313) | 62.19% | 62.34% | 63.18% | 62.51% | 61.76% | 61.71% | 62.02% | **63.32%** | 62.13% | 60.63% |
| PopQA (14,267) | 44.50% | 47.30% | 46.64% | 47.27% | 43.80% | 47.00% | 45.77% | 46.13% | 44.11% | **47.43%** |
| HotpotQA (7,405) | 42.21% | 42.26% | **42.75%** | 42.07% | 41.36% | 41.27% | 42.16% | 42.47% | 42.70% | 41.22% |
| 2WikiMultiHopQA (12,576) | 42.47% | **44.77%** | 42.17% | 40.06% | 41.42% | 41.32% | 41.28% | 43.21% | 42.29% | 42.83% |
| MuSiQue (2,417) | 16.34% | 17.17% | **18.58%** | 17.34% | 17.75% | 15.68% | 16.05% | 16.55% | 17.67% | 14.44% |
| Bamboogle (125) | 32.80% | **40.00%** | 36.80% | 36.80% | 32.00% | 33.60% | 30.40% | 30.40% | 35.20% | 32.80% |
| **7-Domain Macro EM** | **41.09%** | **42.88%** | **42.46%** | **41.88%** | **40.63%** | **41.05%** | **40.70%** | **41.32%** | **41.33%** | **40.71%** |

### 7.2 Wave 3 & Wave 4 Closing Checkpoint Progressions (Direct 3B & 7B, `step 100 → 200 → 300 [→ 400]`, 7-Domain Macro EM)

**Qwen2.5-3B-Instruct**:
- `3B grpo_base` (W4-T8, pure GRPO): `38.58% → 40.75% → 41.09%` (M6 `42.07%`, avg `2.15` turns, Valid `88.5–99.1%`)
- `3B grpo_cf_comp` (W4-T9, zero-annot GRPO + CF): `36.78% → 39.62% → 41.71%` (M6 `43.07%`, `+1.00 pp` vs GRPO, avg `2.31` turns, Valid `85.1–99.8%`)
- `3B cf_comp` (W3-T5, static pre + CF): `36.40% → 40.82% → 41.85%` (M6 `43.50%`, avg `2.08` turns, Valid `88.8–99.3%`)
- **`3B frontier_cf_comp` (W3-T1, Main SOTA)**: `37.14% → 40.71% → 43.01%` (M6 **`44.04%`**, 7/7 domains > `grpo_base`, avg `2.09` turns, Valid **`99.6–100%`**; `@400 = 42.23%` confirms `@300` peak)
- `3B frontier_cf_outcome_comp` (W4-T10, `uid_k_outcome`): `36.86% → 39.54% → 41.38%` (M6 `42.41%`, `@200` Valid dropped to `73.89%`, `-1.63 pp` vs `uid_k_pos_only`)
- `3B df_fkl_pos_cf` (W4-T4, FKL-Pos + CF): `37.13% → 39.84% → 41.92%` (M6 `42.77%`, Valid `81.2–99.6%`)
- `3B df_rkl` (W4-T7, pure RKL, no CF): `— → 39.16% → 40.85%` (M6 `42.46%`, avg `2.06` turns)
- `3B df_rkl_cf` (W4-T3, RKL + CF): `38.15% → 40.32% → 40.22%` (M6 `41.33%`, avg `1.69` turns, entropy collapsed to `0.069`)
- Legacy Wave 2: `cf_pos_act_k2p` (`36.68% → 40.55% → 41.66%`), `frontier_cf_pos_act_k2p` (`36.77% → 40.45% → 42.10%`)

**Qwen2.5-7B-Instruct**:
- `7B grpo_base` (W4-T5, pure GRPO): `42.60% → 45.72% → 44.55%` (M6 `45.07%` at `@200`, avg `2.02` turns, Valid `92.3–99.3%`)
- `7B orig` (W1/W3 static EviSD): `41.22% → 44.53% → 45.06% → 44.00%` (collapsed to `3.00` turns on all 7 domains at `@400`)
- `7B frontier` (W3 dynamic pre only): `42.56% → 44.19% → 45.76% → 46.79%` (M6 `46.85%` at `@400`, turns `2.25 → 2.95`)
- **`7B cf_comp` (W3-T6, static pre + CF — 7B Peak EM SOTA)**: `42.00% → 45.53% → 47.10% → 46.75%` (`@300` M6 **`47.08%`**, NQ `50.58%`, TriviaQA `67.06%`, 2Wiki `49.71%`, Valid `99.9–100%`, turns `2.46 → 3.00`)
- **`7B frontier_cf_comp` (W3 Full — Best Efficiency & Anti-Collapse)**: `42.80% → 44.63% → 46.77% → 46.05%` (`@300` HotpotQA `47.39%`, MuSiQue **`22.71%`**, Bamboogle **`48.80%`**, avg **`2.22` turns**, ONLY 7B 2×2 variant not collapsing to `3.00` turns at `@400`: **`2.40` turns**)
- `7B df_rkl_cf` (W4-T6, RKL + CF): `41.82% → 44.16% → 45.24% → 44.80%` (avg `1.83 → 2.00` turns, but Valid Ans dropped to `77.4–96.5%` and entropy collapsed to `0.089`)
- Legacy Wave 1/2: `cf_signed_act_k2p` (`43.00% → 44.79% → 44.30%`), `frontier_cf_signed_act_k2p` (`42.19% → 44.56% → 45.70%`), `cf_pos_act_k2p` (`— → 45.05% → 45.44%`), `frontier_cf_pos_act_k2p` (`— → 45.02% → 45.91%`)

### 7.3 BrowseComp-Plus (`seed42_680_150`, 150 Test Questions, Official Qwen3-Embedding-8B + Qwen3-32B Judge)

| Model | Method | `@0` (Bare) | `@30` | `@60` | `@90` | `@120` | Verdict |
| :---: | --- | ---: | ---: | ---: | ---: | ---: | --- |
| Qwen3.5-4B | Dense GRPO | 16.00% | 20.67% | 22.00% | 10.00% | 15.33% | Baseline |
| Qwen3.5-4B | **`frontier_opsd` (Bounded Main)** | 16.00% | **23.33%** | **22.67%** | **22.67%** | **16.00%** | **4/4 Win vs GRPO** |
| Qwen3.5-4B | `frontier_rkl` (DF-RKL, 0.05) | 16.00% | 20.67% | 20.00% | 16.67% | — | Exp collapsed (`24% / 21%`) |
| Qwen3.5-9B | Dense GRPO | 18.00% | 36.00% | 22.00% | 18.67% | — | Baseline |
| Qwen3.5-9B | **`frontier_opsd` (Bounded Main)** | 18.00% | **36.67%** | **28.00%** | **20.00%** | — | **3/3 Win vs GRPO** |
| Qwen3.5-9B | `frontier_rkl` (DF-RKL, 0.05) | 18.00% | 29.33% | 16.67% | 16.67% | — | Exp collapsed (`14.7% / 16.7%`) |

---

## 8. Completed Waves & Remaining Track Status (2026-12-18)

### 8.1 Completed Waves 1–4 Milestones
- [x] **Wave 1 + Wave 2 (3B & 7B)**: Zero-bias `uid_k_pos_only` achieved **4/4 positive gains** over mixed `uid_k` (`+1.10`, `+1.39`, `+1.14`, `+0.21 pp`); global-$\sigma$ + non-overlapping complementary routing (`cf_unannotated_only=True`) eliminated late-turn amplification and annotated-turn conflict.
- [x] **Wave 3 (Strict 2×2 on 3B & 7B, 20/20 checkpoints)**:
  - `3B frontier_cf_comp @300` = **`43.01%`** (M6 **`44.04%`**, 7/7 domains > `grpo_base`, Valid `99.6–100%`).
  - `7B cf_comp @300` = **`47.10%`** (M6 **`47.08%`**, 7B Peak EM SOTA, Valid `99.9–100%`); `7B frontier_cf_comp @300` = **`46.77%`** (MuSiQue `22.71%`, Bamboogle `48.80%`, `2.22` turns, only 7B variant avoiding `3.00`-turn collapse at `@400`).
- [x] **Wave 4 Closing Ablations & Direct-KL Comparison**:
  - Pure GRPO baselines (`3B grpo_base 41.09%`, `7B grpo_base 45.72%@200 / 44.55%@300`) confirm static `orig` yields ~0 net gain over GRPO.
  - Zero-annotation `3B grpo_cf_comp` = **`41.71%`** (`+1.00 pp` M6 over GRPO).
  - Positive-subgroup asymmetry confirmed: `uid_k_pos_only` (`43.01%`) beats `uid_k_outcome` (`41.38%`) by **`+1.63 pp`**.
  - Bounded modulation beats direct KL (`DF-FKL` / `DF-RKL`) **4/4** across Wiki-18 3B/7B and BrowseComp-Plus 4B/9B.
- [x] **BrowseComp-Plus 4B & 9B**: Bounded `frontier_opsd` sweeps **7/7** checkpoints over Dense GRPO and beats `frontier_rkl` at every checkpoint.
- [ ] **In Progress (`W4-T11`)**: `3B frontier_cf_comp` under Search-R1 official budget (`BS=512, n=5, ppo_mini_batch=256, 350 steps`) — currently at `162/350` (`val/hotpotqa @50=0.400 → @100=0.466 → @150=0.474`).

### 8.3 BrowseComp-Plus (`verl 0.10.0` + `Qwen3.5`) Evidence Transfer & Credit Core
- **Encrypted Train-Only Evidence (`680` queries, zero test-set rows, zero plaintext in Git)**:
  - Split IDs: `scripts/bcp/splits/seed42_680_150_train_qids.txt` (`SHA256=988830b178d7e41a25453b55426a0013eefd675c00749d7cda2def8b0851fdf5`)
  - Canary-obfuscated archive (`0.85 MB`, gzip + SHA-256 CTR + HMAC-SHA256): `scripts/bcp/artifacts/bcp_compressed_evidence_train680.jsonl.gz.enc`
  - Unpack on the remote training cluster (outside the git repo, with bit-for-bit split verification):
    ```bash
    python scripts/bcp/pack_encrypted_evidence.py unpack \
      --input scripts/bcp/artifacts/bcp_compressed_evidence_train680.jsonl.gz.enc \
      --verify-qids /path/to/BrowseComp-Plus/data/bcp_splits/seed42_680_150/train_qids.txt \
      --output /path/to/local_cache/bcp_compressed_evidence_train680.jsonl
    ```
- **Standalone Credit Core**: `scripts/bcp/bcp_credit_core.py` (tested by `tests/test_bcp_credit_core.py`, 5/5 CPU tests passing, preserving `[Budget: ...]` countdown lines during CF tool-response ablation).

---

## 9. Operational Notes & Troubleshooting

1. **Localhost Proxy Bypass**: Compute nodes with Clash/HTTP proxies MUST export `NO_PROXY=127.0.0.1,localhost` (already set inside our launch scripts) so trainer/vLLM calls to `http://127.0.0.1:8014/retrieve` or `:8015/retrieve` never route through a proxy. On Inspire, `qzcli` also requires `.sii.edu.cn` in `NO_PROXY`.
2. **Offline Compute Nodes**: Compute nodes typically have no outbound internet; all launch scripts enforce `HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 WANDB_MODE=offline`. Ensure all 5 assets in Section 3 are downloaded on a login/internet-enabled node first.
3. **Never Edit Running `.sh` Scripts In-Place**: Bash reads scripts lazily by byte offset; editing a shell script while a long job is executing it can cause syntax errors on trailing lines after the job finishes.
4. **FAISS Thread Tuning**: `retrieval_h8.sh` auto-selects 48 threads on 160-core 8-GPU pods and 32 threads on 80-core 4-GPU pods. Override via `EVISD_RETRIEVAL_THREADS` / `EVISD_EVAL_RETRIEVAL_THREADS` if needed.
5. **Inspire `qzcli` Shared Quota-ID Caution**: When submitting to H200 groups via `qzcli`, verify with `--dry-run` that `resource_spec_price.gpu_type` is `NVIDIA_H200_SXM_141G` (not a stale cached `NVIDIA_H100_SXM_80G` from the same shared `quota_id`).
