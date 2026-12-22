#!/usr/bin/env bash
# Portable single-node 8-GPU (H100 80GB / H200 141GB) launcher for all Direct EviSD variants.
# Usage:
#   bash scripts/repro/run_direct_3b.sh <variant> [--with-retrieval] [--check] [extra hydra overrides...]
#
# Variants:
#   orig | frontier | post | frontier_post | frontier_v25_post |
#   frontier_hcr | frontier_poe | frontier_cf_poe | frontier_cf_traj_poe |
#   frontier_cf_k2p_poe | frontier_cf_signed_act_k2p | cf_signed_act_k2p |
#   frontier_cf_pos_act_k2p | cf_pos_act_k2p | frontier_cf_outcome_act_k2p |
#   frontier_cf_comp | cf_comp | cf_pos_global |
#   frontier_regime_post | frontier_v3_unified_additive | grpo_regime_post | grpo_base
set -euo pipefail

scripts_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
repo=$(cd -- "$scripts_dir/../.." && pwd -P)

variant=${1:?Usage: $0 <variant> [--with-retrieval] [--check] [extra overrides...]}
shift

with_retrieval=false
check_only=false
while (( $# )); do
    case "$1" in
        --with-retrieval) with_retrieval=true; shift ;;
        --check)          check_only=true; shift ;;
        *)                break ;;
    esac
done

if "$with_retrieval" && ! "$check_only"; then
    exec python3 "$scripts_dir/launch_with_retrieval.py" \
        --retrieval-script "$repo/retrieval_h8.sh" \
        --training-script "$scripts_dir/run_direct_3b.sh" \
        -- "$variant" "$@"
fi

# Resolve trainer Python environment (prefer explicit EVISD_VENV, then repo venvs, then current PATH).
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
    if [[ -d "$venv/conda-meta" ]]; then
        source "${CONDA_SH:-/opt/conda/etc/profile.d/conda.sh}"
        conda activate "$venv"
    else
        source "$venv/bin/activate"
    fi
    python="$venv/bin/python"
else
    python=$(command -v python3 || command -v python)
fi

cd "$repo"
export PYTHONPATH="$repo${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
export WANDB_MODE=${WANDB_MODE:-offline}
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}
export HF_DATASETS_OFFLINE=${HF_DATASETS_OFFLINE:-1}
export VLLM_USE_V1=1 VLLM_ENABLE_V1_MULTIPROCESSING=0
export NO_PROXY="${NO_PROXY:+$NO_PROXY,}127.0.0.1,localhost"
export no_proxy="$NO_PROXY"
export HIGHLIGHT_CONFIGS='<search>:0,0,255;</search>:0,0,255;<documents>:255,0,0;</documents>:255,0,0'

model_name=${EVISD_MODEL:-Qwen2.5-3B-Instruct}
case "$model_name" in
    Qwen2.5-3B-Instruct|Qwen2.5-7B-Instruct) ;;
    *) echo "EVISD_MODEL must be Qwen2.5-3B-Instruct or Qwen2.5-7B-Instruct" >&2; exit 2 ;;
esac
model=${EVISD_MODEL_DIR:-"$repo/models/Qwen/$model_name"}
output_root=${EVISD_OUTPUT_ROOT:-"$repo/outputs/direct_3b"}
train=${EVISD_TRAIN_FILE:-"$repo/data/searchR1_processed_direct/train.parquet"}
validation=${EVISD_VAL_FILE:-"$repo/data/searchR1_processed_evidence/test.parquet"}

entrypoint=verl.trainer.main_evisd
pre=True
pre_weight=0.2
frontier=False
post=False
save_before_validation=True
extra_overrides=()

case "$variant" in
    orig)
        frontier=False; post=False
        validation=${EVISD_VAL_FILE:-"$repo/data/searchR1_processed_direct/test.parquet"}
        ;;
    frontier)
        frontier=True; post=False
        validation=${EVISD_VAL_FILE:-"$repo/data/searchR1_processed_direct/test.parquet"}
        ;;
    frontier_post)
        frontier=True; post=True
        ;;
    post)
        frontier=False; post=True
        extra_overrides+=(post_readiness.mode=group_zscore_mult
                          post_readiness.injection_mode=multiplicative)
        ;;
    frontier_v25_post)
        frontier=True; post=True
        extra_overrides+=(post_readiness.mode=regime_aware_additive
                          post_readiness.alpha=0.15
                          post_readiness.token_scope=action_only
                          post_readiness.enable_k1=False
                          post_readiness.tau_turn2plus=2.5
                          post_readiness.k2p_neg_deadzone=1.0
                          post_readiness.group_gate_mode=skip_all_correct)
        ;;
    frontier_hcr)
        frontier=True; post=True
        extra_overrides+=(algorithm.evisd.pre_injection_mode=hcr_token_reweight
                          algorithm.evisd.hcr_eta_pre=0.25
                          algorithm.evisd.hcr_clip_pre=2.0
                          post_readiness.mode=hcr_turn_reweight
                          post_readiness.eta_post=0.5
                          post_readiness.clip_post=3.0)
        ;;
    frontier_poe)
        frontier=True; post=True
        extra_overrides+=(post_readiness.mode=poe_log_ratio
                          post_readiness.beta_post=0.8)
        ;;
    frontier_cf_poe)
        frontier=True; post=True
        extra_overrides+=(post_readiness.mode=cf_attr_poe
                          post_readiness.beta_post=0.45
                          post_readiness.clip_post=3.0)
        ;;
    frontier_cf_traj_poe)
        frontier=True; post=True
        extra_overrides+=(post_readiness.mode=cf_attr_traj_poe
                          post_readiness.beta_post=0.45
                          post_readiness.clip_post=3.0)
        ;;
    frontier_cf_k2p_poe)
        frontier=True; post=True
        extra_overrides+=(post_readiness.mode=cf_attr_poe
                          post_readiness.enable_k1=False
                          post_readiness.dedup_doc_u=True
                          post_readiness.beta_post=0.45
                          post_readiness.clip_post=3.0)
        ;;
    frontier_cf_signed_act_k2p)
        frontier=True; post=True
        extra_overrides+=(post_readiness.mode=cf_attr_poe
                          post_readiness.enable_k1=False
                          post_readiness.dedup_doc_u=True
                          post_readiness.cf_direct_action=True
                          post_readiness.cf_sign_by_adv=True
                          post_readiness.beta_post=0.45
                          post_readiness.clip_post=3.0)
        ;;
    cf_signed_act_k2p)
        frontier=False; post=True
        extra_overrides+=(post_readiness.mode=cf_attr_poe
                          post_readiness.enable_k1=False
                          post_readiness.dedup_doc_u=True
                          post_readiness.cf_direct_action=True
                          post_readiness.cf_sign_by_adv=True
                          post_readiness.beta_post=0.45
                          post_readiness.clip_post=3.0)
        ;;
    frontier_cf_pos_act_k2p)
        frontier=True; post=True
        extra_overrides+=(post_readiness.mode=cf_attr_poe
                          post_readiness.enable_k1=False
                          post_readiness.dedup_doc_u=True
                          post_readiness.cf_direct_action=True
                          post_readiness.cf_sign_by_adv=True
                          post_readiness.cf_center_scope=uid_k_pos_only
                          post_readiness.beta_post=0.45
                          post_readiness.clip_post=3.0)
        ;;
    frontier_cf_outcome_act_k2p)
        frontier=True; post=True
        extra_overrides+=(post_readiness.mode=cf_attr_poe
                          post_readiness.enable_k1=False
                          post_readiness.dedup_doc_u=True
                          post_readiness.cf_direct_action=True
                          post_readiness.cf_sign_by_adv=True
                          post_readiness.cf_center_scope=uid_k_outcome
                          post_readiness.beta_post=0.45
                          post_readiness.clip_post=3.0)
        ;;
    cf_pos_act_k2p)
        frontier=False; post=True
        extra_overrides+=(post_readiness.mode=cf_attr_poe
                          post_readiness.enable_k1=False
                          post_readiness.dedup_doc_u=True
                          post_readiness.cf_direct_action=True
                          post_readiness.cf_sign_by_adv=True
                          post_readiness.cf_center_scope=uid_k_pos_only
                          post_readiness.beta_post=0.45
                          post_readiness.clip_post=3.0)
        ;;
    cf_pos_global)
        frontier=False; post=True
        extra_overrides+=(post_readiness.mode=cf_attr_poe
                          post_readiness.enable_k1=False
                          post_readiness.dedup_doc_u=True
                          post_readiness.cf_direct_action=True
                          post_readiness.cf_sign_by_adv=True
                          post_readiness.cf_center_scope=uid_k_pos_only
                          post_readiness.cf_scale_scope=global
                          post_readiness.beta_post=0.45
                          post_readiness.clip_post=3.0)
        ;;
    frontier_cf_comp)
        frontier=True; post=True
        extra_overrides+=(post_readiness.mode=cf_attr_poe
                          post_readiness.enable_k1=False
                          post_readiness.dedup_doc_u=True
                          post_readiness.cf_direct_action=True
                          post_readiness.cf_sign_by_adv=True
                          post_readiness.cf_center_scope=uid_k_pos_only
                          post_readiness.cf_scale_scope=global
                          post_readiness.cf_unannotated_only=True
                          post_readiness.beta_post=0.45
                          post_readiness.clip_post=3.0)
        ;;
    frontier_cf_soft_comp)
        frontier=True; post=True
        extra_overrides+=(post_readiness.mode=cf_attr_poe
                          post_readiness.enable_k1=False
                          post_readiness.dedup_doc_u=True
                          post_readiness.cf_direct_action=True
                          post_readiness.cf_sign_by_adv=True
                          post_readiness.cf_center_scope=uid_k_pos_only
                          post_readiness.cf_scale_scope=global
                          post_readiness.cf_unannotated_only=False
                          post_readiness.cf_silence_gate_tau="${EVISD_SILENCE_GATE_TAU:-1.0}"
                          post_readiness.beta_post=0.45
                          post_readiness.clip_post=3.0)
        ;;
    frontier_cf_tr_is)
        frontier=True; post=True
        extra_overrides+=(algorithm.evisd.pre_injection_mode=tr_is
                          post_readiness.mode=cf_attr_poe
                          post_readiness.enable_k1=False
                          post_readiness.dedup_doc_u=True
                          post_readiness.cf_direct_action=True
                          post_readiness.cf_sign_by_adv=True
                          post_readiness.cf_center_scope=uid_k_pos_only
                          post_readiness.cf_scale_scope=global
                          post_readiness.cf_unannotated_only=False
                          post_readiness.cf_silence_gate_tau="${EVISD_SILENCE_GATE_TAU:-0.2}"
                          post_readiness.beta_post=0.45
                          post_readiness.clip_post=3.0)
        ;;
    hindsight_nec)
        pre=False; pre_weight=0.0; frontier=False; post=True
        extra_overrides+=(algorithm.evisd.enable_teacher=False
                          post_readiness.mode=hindsight_ns
                          post_readiness.hindsight_nec_mode="${EVISD_HINDSIGHT_NEC_MODE:-dual_max}"
                          post_readiness.hindsight_enable_sufficiency=False
                          post_readiness.dedup_doc_u=True
                          post_readiness.cf_scale_scope=global
                          post_readiness.lambda_post=0.2
                          post_readiness.beta_post=0.45
                          post_readiness.clip_post=3.0)
        ;;
    hindsight_nec_suf)
        pre=False; pre_weight=0.0; frontier=False; post=True
        extra_overrides+=(algorithm.evisd.enable_teacher=False
                          post_readiness.mode=hindsight_ns
                          post_readiness.hindsight_nec_mode="${EVISD_HINDSIGHT_NEC_MODE:-dual_max}"
                          post_readiness.hindsight_enable_k1=True
                          post_readiness.hindsight_enable_necessity=True
                          post_readiness.hindsight_enable_sufficiency=True
                          post_readiness.hindsight_suf_thresh="${EVISD_HINDSIGHT_SUF_THRESH:-0.15}"
                          post_readiness.hindsight_od_free="${EVISD_HINDSIGHT_OD_FREE:-False}"
                          post_readiness.dedup_doc_u=True
                          post_readiness.cf_scale_scope=global
                          post_readiness.lambda_post=0.2
                          post_readiness.beta_post=0.45
                          post_readiness.clip_post=3.0)
        ;;
    hindsight_od_free)
        pre=False; pre_weight=0.0; frontier=False; post=True
        extra_overrides+=(algorithm.evisd.enable_teacher=False
                          post_readiness.mode=hindsight_ns
                          post_readiness.hindsight_nec_mode="${EVISD_HINDSIGHT_NEC_MODE:-dual_max}"
                          post_readiness.hindsight_enable_k1=True
                          post_readiness.hindsight_enable_necessity=True
                          post_readiness.hindsight_enable_sufficiency=True
                          post_readiness.hindsight_suf_thresh="${EVISD_HINDSIGHT_SUF_THRESH:-0.15}"
                          post_readiness.hindsight_od_free=True
                          post_readiness.dedup_doc_u=True
                          post_readiness.cf_scale_scope=global
                          post_readiness.lambda_post=0.2
                          post_readiness.beta_post=0.45
                          post_readiness.clip_post=3.0)
        ;;
    unified_y_star_ns)
        pre=False; pre_weight=0.0; frontier=False; post=True
        extra_overrides+=(algorithm.evisd.enable_teacher=False
                          post_readiness.mode=hindsight_ns
                          post_readiness.hindsight_nec_mode="${EVISD_HINDSIGHT_NEC_MODE:-dual_max}"
                          post_readiness.hindsight_enable_k1=True
                          post_readiness.hindsight_enable_necessity=True
                          post_readiness.hindsight_enable_sufficiency=True
                          post_readiness.hindsight_suf_thresh="${EVISD_HINDSIGHT_SUF_THRESH:-0.15}"
                          post_readiness.hindsight_od_free="${EVISD_HINDSIGHT_OD_FREE:-True}"
                          post_readiness.hindsight_use_gold_answer=True
                          post_readiness.hindsight_include_losing="${EVISD_HINDSIGHT_INCLUDE_LOSING:-True}"
                          post_readiness.hindsight_include_k1_trajs="${EVISD_HINDSIGHT_INCLUDE_K1_TRAJS:-True}"
                          post_readiness.hindsight_all_wrong_rescue="${EVISD_HINDSIGHT_ALL_WRONG_RESCUE:-True}"
                          post_readiness.hindsight_aw_lambda="${EVISD_HINDSIGHT_AW_LAMBDA:-0.15}"
                          post_readiness.hindsight_aw_min_u="${EVISD_HINDSIGHT_AW_MIN_U:-0.50}"
                          post_readiness.dedup_doc_u=True
                          post_readiness.cf_scale_scope=global
                          post_readiness.lambda_post=0.2
                          post_readiness.beta_post=0.45
                          post_readiness.clip_post=3.0)
        ;;
    hindsight_k2p_nec_suf)
        pre=False; pre_weight=0.0; frontier=False; post=True
        extra_overrides+=(algorithm.evisd.enable_teacher=False
                          post_readiness.mode=hindsight_ns
                          post_readiness.hindsight_nec_mode="${EVISD_HINDSIGHT_NEC_MODE:-dual_max}"
                          post_readiness.hindsight_enable_k1=False
                          post_readiness.hindsight_enable_necessity=True
                          post_readiness.hindsight_enable_sufficiency=True
                          post_readiness.hindsight_suf_thresh="${EVISD_HINDSIGHT_SUF_THRESH:-0.15}"
                          post_readiness.dedup_doc_u=True
                          post_readiness.cf_scale_scope=global
                          post_readiness.lambda_post=0.2
                          post_readiness.beta_post=0.45
                          post_readiness.clip_post=3.0)
        ;;
    hindsight_suf_only)
        pre=False; pre_weight=0.0; frontier=False; post=True
        extra_overrides+=(algorithm.evisd.enable_teacher=False
                          post_readiness.mode=hindsight_ns
                          post_readiness.hindsight_nec_mode="${EVISD_HINDSIGHT_NEC_MODE:-dual_max}"
                          post_readiness.hindsight_enable_k1=False
                          post_readiness.hindsight_enable_necessity=False
                          post_readiness.hindsight_enable_sufficiency=True
                          post_readiness.hindsight_suf_thresh="${EVISD_HINDSIGHT_SUF_THRESH:-0.15}"
                          post_readiness.dedup_doc_u=True
                          post_readiness.cf_scale_scope=global
                          post_readiness.lambda_post=0.2
                          post_readiness.beta_post=0.45
                          post_readiness.clip_post=3.0)
        ;;
    cf_comp)
        frontier=False; post=True
        extra_overrides+=(post_readiness.mode=cf_attr_poe
                          post_readiness.enable_k1=False
                          post_readiness.dedup_doc_u=True
                          post_readiness.cf_direct_action=True
                          post_readiness.cf_sign_by_adv=True
                          post_readiness.cf_center_scope=uid_k_pos_only
                          post_readiness.cf_scale_scope=global
                          post_readiness.cf_unannotated_only=True
                          post_readiness.beta_post=0.45
                          post_readiness.clip_post=3.0)
        ;;
    df_fkl_cf)
        pre=True; pre_weight=0.0; frontier=True; post=True
        extra_overrides+=(algorithm.evisd.pre_injection_mode=df_fkl
                          algorithm.evisd.df_fkl_topk="${EVISD_DF_FKL_TOPK:-32}"
                          algorithm.evisd.df_fkl_empty_gap_cue=True
                          algorithm.evisd.df_fkl_empty_gap_decision_only=True
                          actor_rollout_ref.actor.use_df_fkl_loss=True
                          actor_rollout_ref.actor.df_fkl_coef="${EVISD_DF_FKL_COEF:-0.25}"
                          actor_rollout_ref.actor.df_fkl_topk="${EVISD_DF_FKL_TOPK:-32}"
                          actor_rollout_ref.actor.df_fkl_max_kl=10.0
                          post_readiness.mode=cf_attr_poe
                          post_readiness.enable_k1=False
                          post_readiness.dedup_doc_u=True
                          post_readiness.cf_direct_action=True
                          post_readiness.cf_sign_by_adv=True
                          post_readiness.cf_center_scope=uid_k_pos_only
                          post_readiness.cf_scale_scope=global
                          post_readiness.cf_unannotated_only=True
                          post_readiness.beta_post=0.45
                          post_readiness.clip_post=3.0)
        ;;
    df_fkl)
        pre=True; pre_weight=0.0; frontier=True; post=False
        extra_overrides+=(algorithm.evisd.pre_injection_mode=df_fkl
                          algorithm.evisd.df_fkl_topk="${EVISD_DF_FKL_TOPK:-32}"
                          algorithm.evisd.df_fkl_empty_gap_cue=True
                          algorithm.evisd.df_fkl_empty_gap_decision_only=True
                          actor_rollout_ref.actor.use_df_fkl_loss=True
                          actor_rollout_ref.actor.df_fkl_mode=fkl
                          actor_rollout_ref.actor.df_fkl_coef="${EVISD_DF_FKL_COEF:-0.25}"
                          actor_rollout_ref.actor.df_fkl_topk="${EVISD_DF_FKL_TOPK:-32}"
                          actor_rollout_ref.actor.df_fkl_max_kl=10.0)
        ;;
    df_rkl_cf)
        pre=True; pre_weight=0.0; frontier=True; post=True
        extra_overrides+=(algorithm.evisd.pre_injection_mode=df_fkl
                          algorithm.evisd.df_fkl_empty_gap_cue=True
                          algorithm.evisd.df_fkl_empty_gap_decision_only=True
                          algorithm.evisd.df_fkl_positive_only=False
                          actor_rollout_ref.actor.use_df_fkl_loss=True
                          actor_rollout_ref.actor.df_fkl_mode=rkl
                          actor_rollout_ref.actor.df_fkl_coef="${EVISD_DF_FKL_COEF:-0.05}"
                          actor_rollout_ref.actor.df_fkl_max_kl=5.0
                          post_readiness.mode=cf_attr_poe
                          post_readiness.enable_k1=False
                          post_readiness.dedup_doc_u=True
                          post_readiness.cf_direct_action=True
                          post_readiness.cf_sign_by_adv=True
                          post_readiness.cf_center_scope=uid_k_pos_only
                          post_readiness.cf_scale_scope=global
                          post_readiness.cf_unannotated_only=True
                          post_readiness.beta_post=0.45
                          post_readiness.clip_post=3.0)
        ;;
    df_fkl_pos_cf)
        pre=True; pre_weight=0.0; frontier=True; post=True
        extra_overrides+=(algorithm.evisd.pre_injection_mode=df_fkl
                          algorithm.evisd.df_fkl_topk="${EVISD_DF_FKL_TOPK:-32}"
                          algorithm.evisd.df_fkl_empty_gap_cue=True
                          algorithm.evisd.df_fkl_empty_gap_decision_only=True
                          algorithm.evisd.df_fkl_positive_only=True
                          actor_rollout_ref.actor.use_df_fkl_loss=True
                          actor_rollout_ref.actor.df_fkl_mode=fkl
                          actor_rollout_ref.actor.df_fkl_coef="${EVISD_DF_FKL_COEF:-0.05}"
                          actor_rollout_ref.actor.df_fkl_topk="${EVISD_DF_FKL_TOPK:-32}"
                          actor_rollout_ref.actor.df_fkl_max_kl=10.0
                          post_readiness.mode=cf_attr_poe
                          post_readiness.enable_k1=False
                          post_readiness.dedup_doc_u=True
                          post_readiness.cf_direct_action=True
                          post_readiness.cf_sign_by_adv=True
                          post_readiness.cf_center_scope=uid_k_pos_only
                          post_readiness.cf_scale_scope=global
                          post_readiness.cf_unannotated_only=True
                          post_readiness.beta_post=0.45
                          post_readiness.clip_post=3.0)
        ;;
    frontier_regime_post)
        frontier=True; post=True
        extra_overrides+=(post_readiness.mode=regime_aware_additive
                          post_readiness.alpha=0.15
                          post_readiness.token_scope=turn_full)
        ;;
    frontier_v3_unified_additive)
        frontier=True; post=True
        extra_overrides+=(algorithm.evisd.pre_injection_mode=centered_clipped_additive
                          algorithm.evisd.pre_alpha=0.15 algorithm.evisd.pre_tau=0.6
                          algorithm.evisd.pre_center_scope=uid_role
                          post_readiness.mode=regime_aware_additive
                          post_readiness.alpha=0.15
                          post_readiness.token_scope=turn_full
                          post_readiness.tau_turn1=1.5 post_readiness.tau_turn2plus=3.125)
        ;;
    grpo_regime_post)
        frontier=False; post=True
        extra_overrides+=(algorithm.evisd.enable=False algorithm.evisd.enable_teacher=False
                          algorithm.evisd.save_case_study=False
                          post_readiness.mode=regime_aware_additive
                          post_readiness.alpha=0.15
                          post_readiness.token_scope=turn_full)
        ;;
    grpo_base)
        pre=False; pre_weight=0.0; frontier=False; post=False
        entrypoint=verl.trainer.main_ppo
        ;;
    *)
        echo "Unknown variant: $variant" >&2
        exit 2
        ;;
esac

for path in "$model/config.json" "$model/tokenizer_config.json" "$train" "$validation"; do
    [[ -s "$path" ]] || { echo "Missing required input: $path" >&2; exit 1; }
done

profile=${EVISD_H8_PROFILE:-80_fast}
case "$profile" in
    80)       rollout_memory=0.60; ppo_micro_batch=4;  logprob_size=8;  post_micro_batch=4;  actor_offload=True;  ref_offload=True ;;
    80_fast)  rollout_memory=0.45; ppo_micro_batch=8;  logprob_size=16; post_micro_batch=16; actor_offload=True;  ref_offload=False ;;
    141)      rollout_memory=0.70; ppo_micro_batch=8;  logprob_size=16; post_micro_batch=8;  actor_offload=True;  ref_offload=True ;;
    141_fast) rollout_memory=0.60; ppo_micro_batch=16; logprob_size=32; post_micro_batch=16; actor_offload=False; ref_offload=False ;;
    *) echo "EVISD_H8_PROFILE must be 80, 80_fast, 141, or 141_fast" >&2; exit 2 ;;
esac

search_url=${EVISD_SEARCH_URL:-"http://127.0.0.1:${EVISD_RETRIEVAL_PORT:-8014}/retrieve"}
experiment=${EVISD_EXPERIMENT_NAME:-"direct_${variant}_${model_name}"}
run_dir="$output_root/training/$experiment"
export TENSORBOARD_DIR="$run_dir/tensorboard" WANDB_DIR="$run_dir/wandb"

overrides=(
    algorithm.adv_estimator=grpo
    data.train_files="$train"
    data.val_files="$validation"
    data.train_batch_size=128
    data.val_batch_size=512
    data.max_prompt_length=4096
    data.max_response_length=512
    data.filter_overlong_prompts=True
    data.truncation=left
    data.return_raw_chat=True
    actor_rollout_ref.model.path="$model"
    actor_rollout_ref.model.use_remove_padding=True
    actor_rollout_ref.model.enable_gradient_checkpointing=True
    actor_rollout_ref.actor.optim.lr=1e-6
    actor_rollout_ref.actor.optim.lr_warmup_steps_ratio=0.1
    actor_rollout_ref.actor.ppo_mini_batch_size=256
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu="$ppo_micro_batch"
    actor_rollout_ref.actor.use_kl_loss=True
    actor_rollout_ref.actor.kl_loss_coef=0.001
    actor_rollout_ref.actor.kl_loss_type=low_var_kl
    actor_rollout_ref.actor.fsdp_config.param_offload="$actor_offload"
    actor_rollout_ref.actor.fsdp_config.optimizer_offload="$actor_offload"
    actor_rollout_ref.actor.use_invalid_action_penalty=True
    actor_rollout_ref.actor.invalid_action_penalty_coef=0.01
    actor_rollout_ref.rollout.tensor_model_parallel_size=1
    actor_rollout_ref.rollout.name=vllm
    actor_rollout_ref.rollout.gpu_memory_utilization="$rollout_memory"
    actor_rollout_ref.rollout.enable_chunked_prefill=True
    actor_rollout_ref.rollout.max_num_batched_tokens=32768
    actor_rollout_ref.rollout.enforce_eager=False
    actor_rollout_ref.rollout.free_cache_engine=False
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu="$logprob_size"
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu="$logprob_size"
    actor_rollout_ref.ref.fsdp_config.param_offload="$ref_offload"
    algorithm.use_kl_in_reward=False
    algorithm.evisd.enable="$pre"
    algorithm.evisd.teacher_context=evisd
    algorithm.evisd.lambda="$pre_weight"
    algorithm.evisd.beta=5
    algorithm.evisd.action_only=True
    algorithm.evisd.include_search=True
    algorithm.evisd.include_answer=True
    algorithm.evisd.save_case_study="$pre"
    algorithm.evisd.case_study_dir="$run_dir/case_study"
    teacher_privilege.enable_remaining_mask="$frontier"
    teacher_privilege.enable_hop_progressive="$frontier"
    teacher_privilege.coverage_recall_thresh=0.65
    teacher_privilege.empty_gap_mode=penalize
    post_readiness.enable="$post"
    post_readiness.lambda_post=0.2
    post_readiness.beta_post=1.0
    post_readiness.micro_batch_size_per_gpu="$post_micro_batch"
    env.env_name=search
    env.seed=0
    env.max_steps=4
    env.rollout.n=8
    env.history_length=4
    env.search.search_url="$search_url"
    trainer.critic_warmup=0
    'trainer.logger=[console,tensorboard,wandb]'
    trainer.project_name=verl_agent_search
    trainer.experiment_name="$experiment"
    trainer.n_gpus_per_node=8
    trainer.ray_wait_register_center_timeout=600
    trainer.nnodes=1
    trainer.default_local_dir="$run_dir/checkpoints"
    trainer.default_hdfs_dir=null
    trainer.save_freq="${EVISD_SAVE_FREQ:-100}"
    trainer.test_freq="${EVISD_TEST_FREQ:-100}"
    trainer.max_actor_ckpt_to_keep="${EVISD_MAX_CKPTS:-3}"
    trainer.save_before_validation="$save_before_validation"
    trainer.resume_mode=auto
    trainer.total_training_steps="${EVISD_TOTAL_STEPS:-300}"
    trainer.val_before_train=False
    +ray_init.address=local
    "${extra_overrides[@]}"
)

if "$check_only"; then
    export CUDA_VISIBLE_DEVICES=""
    exec "$python" - "$entrypoint" "${overrides[@]}" "$@" <<'PY'
import importlib
from pathlib import Path
import sys

import torch
import ray
import tensorboard
import transformers
import verl
import wandb
for _ext in ("flash_attn_2_cuda", "vllm._C"):
    try:
        importlib.import_module(_ext)
    except (ImportError, OSError) as _exc:
        if "libcuda.so" in str(_exc):
            print(f"[check] Skipping GPU-only extension {_ext} on CPU-only host ({_exc})", flush=True)
        else:
            raise
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
from verl.trainer.ppo.evisd_utils import validate_pre_config
from verl.trainer.ppo.post_readiness import action_boundary, readiness_mode, teacher_enabled, validate_post_config
from verl.trainer.ppo.teacher_privilege import validate_config as validate_dynamic_privilege
from verl.utils import hf_tokenizer
from verl.workers.fsdp_workers import ActorRolloutRefWorker

importlib.import_module(sys.argv[1])
assert Path(verl.__file__).resolve().parent == Path.cwd() / "verl"
with initialize_config_dir(config_dir=str(Path.cwd() / "verl/trainer/config"), version_base=None):
    config = compose(config_name="ppo_trainer", overrides=sys.argv[2:])
OmegaConf.resolve(config)
validate_pre_config(config)
validate_post_config(config)
validate_dynamic_privilege(config)
tok = hf_tokenizer(config.actor_rollout_ref.model.path)
_, s, a = action_boundary(tok, config.post_readiness.empty_think_shell)
assert hasattr(ActorRolloutRefWorker, "compute_post_readiness")
print(
    f"Preflight OK | {config.trainer.experiment_name} | "
    f"pre={config.algorithm.evisd.enable} ({config.algorithm.evisd.pre_injection_mode}) | "
    f"frontier={config.teacher_privilege.enable_remaining_mask}/{config.teacher_privilege.enable_hop_progressive} | "
    f"post={config.post_readiness.enable} ({readiness_mode(config.post_readiness)}) | "
    f"teacher_forward={teacher_enabled(config)} | search_id={s} answer_id={a} | "
    f"torch={torch.__version__} ray={ray.__version__} transformers={transformers.__version__}",
    flush=True,
)
PY
fi

"$python" - "$profile" "$search_url" <<'PY'
import json
import sys
import urllib.request
import torch

required = (125 if sys.argv[1].startswith("141") else 75) * 1024**3
devices = [torch.cuda.get_device_properties(i) for i in range(torch.cuda.device_count())]
if len(devices) != 8 or any(not any(n in d.name for n in ("H100", "H200")) or d.total_memory < required for d in devices):
    raise SystemExit(f"Expected 8 visible H100/H200 GPUs for profile {sys.argv[1]}. Found {devices}")
print("CUDA devices:", [d.name for d in devices], flush=True)
endpoint = sys.argv[2]
opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
try:
    with opener.open(endpoint.rsplit("/", 1)[0] + "/openapi.json", timeout=5) as r:
        spec = json.load(r)
    if "post" not in spec.get("paths", {}).get("/retrieve", {}):
        raise ValueError("OpenAPI does not expose POST /retrieve")
except Exception as err:
    raise SystemExit(f"Retriever at {endpoint} is not ready: {err}")
print(f"Retriever ready: {endpoint}", flush=True)
PY

mkdir -p "$run_dir/checkpoints" "$run_dir/case_study" "$TENSORBOARD_DIR" "$WANDB_DIR"
exec "$python" -m "$entrypoint" "${overrides[@]}" "$@"
