"""Outcome-anchored credit modulation for EviSD."""

from collections import defaultdict
import math

import torch

LEGACY_PRE_MODE = "evisd_mult_tanh"
CENTERED_PRE_MODE = "centered_clipped_additive"
HCR_PRE_MODE = "hcr_token_reweight"
DF_FKL_PRE_MODE = "df_fkl"
TR_IS_PRE_MODE = "tr_is"


def validate_pre_config(config):
    evisd = config.algorithm.get("evisd", {})
    mode = evisd.get("pre_injection_mode", LEGACY_PRE_MODE)
    if mode == LEGACY_PRE_MODE:
        return
    if mode == TR_IS_PRE_MODE:
        lam = float(evisd.get("lambda", 0.2))
        if not (math.isfinite(lam) and 0.0 <= lam < 1.0):
            raise ValueError(f"tr_is requires finite 0 <= lambda < 1, got {lam!r}")
        return
    if mode == DF_FKL_PRE_MODE:
        actor = config.actor_rollout_ref.actor
        if evisd.get("enable") and not actor.get("use_df_fkl_loss", False):
            raise ValueError("pre_injection_mode=df_fkl requires actor_rollout_ref.actor.use_df_fkl_loss=True")
        df_mode = str(actor.get("df_fkl_mode", "fkl"))
        if df_mode not in {"fkl", "rkl"}:
            raise ValueError(f"Unknown actor.df_fkl_mode: {df_mode!r}; expected 'fkl' or 'rkl'")
        coef = float(actor.get("df_fkl_coef", 0.25))
        topk = int(evisd.get("df_fkl_topk", actor.get("df_fkl_topk", 32)))
        max_kl = float(actor.get("df_fkl_max_kl", 10.0))
        if not (math.isfinite(coef) and coef >= 0.0 and topk >= 1 and math.isfinite(max_kl) and max_kl > 0.0):
            raise ValueError("df_fkl requires finite df_fkl_coef >= 0, df_fkl_topk >= 1, and df_fkl_max_kl > 0")
        return
    if mode == HCR_PRE_MODE:
        eta = float(evisd.get("hcr_eta_pre", 0.25))
        clip = float(evisd.get("hcr_clip_pre", 2.0))
        if not (math.isfinite(eta) and eta >= 0.0 and math.isfinite(clip) and clip > 0.0):
            raise ValueError("hcr_token_reweight requires finite hcr_eta_pre >= 0 and hcr_clip_pre > 0")
        return
    if mode != CENTERED_PRE_MODE:
        raise ValueError(f"Unknown EviSD pre_injection_mode: {mode}")
    if not (math.isfinite(evisd.pre_alpha) and evisd.pre_alpha >= 0 and
            math.isfinite(evisd.pre_tau) and evisd.pre_tau > 0):
        raise ValueError("Centered additive EviSD requires finite alpha >= 0 and finite tau > 0")
    if evisd.pre_center_scope not in {"uid_role", "uid_role_turn"}:
        raise ValueError(f"Unknown EviSD pre_center_scope: {evisd.pre_center_scope}")
    privilege = config.get("teacher_privilege", {})
    if (evisd.get("enable") and evisd.get("enable_teacher", True) and evisd.pre_alpha > 0 and
            not (evisd.action_only and evisd.teacher_context == "evisd" and
                 privilege.get("enable_remaining_mask") and privilege.get("empty_gap_mode") == "penalize")):
        raise ValueError("Centered additive EviSD requires action-only remaining-evidence masking with penalize")

def evisd_scores(delta, beta, search_score_policy=None, post_log_odds=None, silence_gate_tau: float = 0.0):
    a = beta * delta
    if post_log_odds is not None:
        post = post_log_odds.to(device=a.device, dtype=a.dtype)
        if silence_gate_tau > 0.0:
            gate = torch.exp(-a.abs().float() / float(silence_gate_tau)).to(dtype=a.dtype)
            joint = a + gate * post
        else:
            joint = a + post
    else:
        joint = a
    scores = torch.tanh(joint)
    if search_score_policy is None:
        return scores
    # Keep annotated, nonempty search scores strictly above the saturated penalty.
    # Apply the guard in at least float32 without changing native tanh inputs.
    if scores.dtype in (torch.float16, torch.bfloat16):
        scores = scores.float()
    scores = torch.where(search_score_policy > 0, scores.clamp_min(-1.0 + 1e-6), scores)
    return torch.where(search_score_policy < 0, -1.0, scores)


def apply_evisd_advantage_modulation(
    advantages: torch.Tensor,
    student_log_probs: torch.Tensor,
    teacher_log_probs: torch.Tensor,
    response_mask: torch.Tensor,
    modulation_mask: torch.Tensor | None = None,
    beta: float = 1.5,
    evisd_lambda: float = 0.2,
    return_intermediates: bool = False,
    search_score_policy: torch.Tensor | None = None,
    post_log_odds: torch.Tensor | None = None,
    sign_post_by_adv: bool = False,
    silence_gate_tau: float = 0.0,
) -> tuple[torch.Tensor, dict] | tuple[torch.Tensor, dict, dict]:
    """
    Apply EviSD's bounded correction to outcome-derived GRPO credit.

    delta_t = stop_grad(log p_teacher - log p_student)
    When post_log_odds is provided (PoE Log-Ratio Fusion), both log-ratios are
    summed in log-space before the single bounded tanh:
        A_hat_t = A_t + lambda * |A_t| * tanh(beta * delta_t + g_t * post_log_odds_t) * mask_t
    where g_t = exp(-|beta * delta_t| / silence_gate_tau) when silence_gate_tau > 0 (Oracle
    Silence Gating: unannotated tokens with delta_t = 0 get g_t = 1, strong oracle tokens get
    g_t -> 0, and uncertain tokens smoothly tie-break), else g_t = 1.
    """
    student_log_probs = student_log_probs.detach()
    teacher_log_probs = teacher_log_probs.detach()

    delta = teacher_log_probs - student_log_probs
    delta = torch.nan_to_num(delta, nan=0.0, posinf=0.0, neginf=0.0)
    advantages_before = advantages.clone()
    advantages = torch.nan_to_num(advantages, nan=0.0, posinf=0.0, neginf=0.0)
    effective_post_log_odds = post_log_odds
    if sign_post_by_adv and post_log_odds is not None:
        effective_post_log_odds = torch.sign(advantages) * post_log_odds.to(
            device=advantages.device, dtype=advantages.dtype
        )

    effective_mask = response_mask
    if modulation_mask is not None:
        mod_mask = modulation_mask.to(device=response_mask.device, dtype=response_mask.dtype)
        if effective_post_log_odds is not None:
            post_mask = (effective_post_log_odds.to(device=response_mask.device) != 0).to(dtype=response_mask.dtype)
            mod_mask = torch.maximum(mod_mask, post_mask)
        effective_mask = response_mask * mod_mask

    evisd_score = evisd_scores(
        delta,
        beta,
        search_score_policy,
        post_log_odds=effective_post_log_odds,
        silence_gate_tau=silence_gate_tau,
    )
    evisd_bonus = evisd_lambda * advantages.abs() * evisd_score * effective_mask
    new_advantages = torch.nan_to_num(
        (advantages + evisd_bonus) * response_mask,
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )

    with torch.no_grad():
        mask_sum = response_mask.sum().clamp(min=1)
        effective_mask_sum = effective_mask.sum().clamp(min=1)
        metrics = {
            "evisd/delta_mean": ((delta * response_mask).sum() / mask_sum).item(),
            "evisd/score_mean": ((evisd_score * effective_mask).sum() / effective_mask_sum).item(),
            "evisd/bonus_abs_mean": (
                (evisd_bonus.abs() * effective_mask).sum() / effective_mask_sum
            ).item(),
            "evisd/modulation_token_ratio": (effective_mask.sum() / mask_sum).item(),
            "evisd/lambda": evisd_lambda,
            "evisd/beta": beta,
        }
        if silence_gate_tau > 0.0 and effective_post_log_odds is not None:
            post_active = (effective_post_log_odds.to(device=response_mask.device) != 0) & response_mask.bool()
            a_abs = (beta * delta).abs().float()
            gate = torch.exp(-a_abs / float(silence_gate_tau))
            metrics["evisd/silence_gate_tau"] = float(silence_gate_tau)
            metrics["evisd/silence_gate_mean"] = (
                gate[post_active].mean().item() if post_active.any() else 0.0
            )
            overlap_active = post_active & (a_abs > 1e-4)
            metrics["evisd/silence_gate_overlap_mean"] = (
                gate[overlap_active].mean().item() if overlap_active.any() else 0.0
            )

    if return_intermediates:
        intermediates = {
            "delta": delta.detach(),
            "evisd_score": evisd_score.detach(),
            "evisd_bonus": evisd_bonus.detach(),
            "advantages_before": advantages_before.detach(),
        }
        return new_advantages, metrics, intermediates

    return new_advantages, metrics


@torch.no_grad()
def apply_centered_pre_modulation(batch, student_log_probs, teacher_log_probs,
                                  search_mask, answer_mask, selections, config):
    """Bound each eligible log-probability gap, then center by question and role."""
    base = batch.batch["advantages"]
    response = batch.batch["response_mask"].bool()
    meta = batch.non_tensor_batch
    uids = meta["uid"]
    if len(selections) != len(uids):
        raise ValueError("Teacher selections must align with the action rows")
    device = base.device
    valid = torch.tensor([bool(v) for v in meta.get("is_action_valid", [True] * len(uids))],
                         dtype=torch.bool, device=device)
    original_search_mask = search_mask.bool() & response
    answer_mask = answer_mask.bool() & response
    search_row = original_search_mask.any(dim=-1)
    # An ambiguous row cannot supply an answer-conditioned teacher score.
    valid = valid & ~(search_row & answer_mask.any(dim=-1))
    annotated = torch.tensor([
        source == "hotpotqa" and selection is not None and selection.has_evidence
        for source, selection in zip(meta["data_source"], selections, strict=True)
    ], dtype=torch.bool, device=device)
    covered = torch.tensor([s is not None and s.empty_gap for s in selections], dtype=torch.bool, device=device)
    search_mask = original_search_mask & (valid & annotated & ~covered)[:, None]
    answer_mask &= (valid & ~search_row)[:, None]
    redundant_mask = original_search_mask & (valid & annotated & covered)[:, None]

    raw = (teacher_log_probs - student_log_probs).float()
    finite = torch.isfinite(raw)
    search_mask &= finite
    answer_mask &= finite
    delta = torch.where(finite, raw, 0.0)
    eligible = search_mask | answer_mask

    search_rows = (search_row & valid).tolist()
    traces = meta["traj_uid"]
    steps = meta["turn_step"]
    ordinals = {}
    if config.pre_center_scope == "uid_role_turn":
        search_steps = defaultdict(set)
        for trace, step, is_search in zip(traces, steps, search_rows, strict=True):
            if is_search:
                search_steps[trace].add(step)
        ordinals = {(trace, step): k for trace, ts in search_steps.items()
                    for k, step in enumerate(sorted(ts), 1)}
    group_ids, keys, unique_rows = [], {}, []
    seen = set()
    for uid, trace, step, is_search in zip(uids, traces, steps, search_rows, strict=True):
        key = (uid, "search", ordinals.get((trace, step))) if is_search else (uid, "answer")
        group_ids.append(keys.setdefault(key, len(keys)))
        unique_rows.append((trace, step) not in seen)
        seen.add((trace, step))

    groups = torch.tensor(group_ids, device=device, dtype=torch.long)
    unique = torch.tensor(unique_rows, device=device, dtype=torch.bool)[:, None]
    reference = eligible & unique
    counts = torch.zeros(len(keys), device=device, dtype=torch.long)
    counts.index_add_(0, groups, reference.sum(-1))
    alpha = config.pre_alpha
    bounded = alpha * (delta / config.pre_tau).clamp(-1.0, 1.0)
    sums = torch.zeros(len(keys), device=device, dtype=delta.dtype)
    sums.index_add_(0, groups, bounded.masked_fill(~reference, 0).sum(-1))
    centered = bounded - (sums / counts.clamp_min(1))[groups, None]
    bonus = torch.where(eligible & (counts[groups] > 1)[:, None], centered, 0.0)
    bonus.masked_fill_(redundant_mask, -alpha)
    updated = torch.where(bonus != 0, base + bonus.to(base.dtype), base)

    def average(values, mask):
        return (values.masked_fill(~mask, 0).sum() / mask.sum().clamp_min(1)).item()

    metrics = {}
    saturated = (delta.abs() >= config.pre_tau).float()
    for name, mask in (("src", search_mask), ("ans", answer_mask)):
        mask = mask & unique
        metrics[f"pre_additive/{name}_raw_mean"] = average(delta, mask)
        metrics[f"pre_additive/{name}_u_mean"] = average(bonus, mask)
        metrics[f"pre_additive/{name}_u_abs_mean"] = average(bonus.abs(), mask)
        metrics[f"pre_additive/{name}_clip_sat_ratio"] = average(saturated, mask)
    metrics["pre_additive/src_empty_gap_token_ratio"] = (
        (redundant_mask & unique).sum() / ((redundant_mask | search_mask) & unique).sum().clamp_min(1)
    ).item()
    nonzero = {uid for uid, has_adv in zip(uids, (base != 0).any(dim=-1).tolist(), strict=True) if has_adv}
    zero = torch.tensor([uid not in nonzero for uid in uids], device=device)[:, None]
    metrics["pre_additive/zero_adv_group_u_abs_mean"] = average(
        bonus.abs(), (eligible | redundant_mask) & zero & unique,
    )
    return updated, metrics, {
        "delta": delta, "evisd_score": bonus, "evisd_bonus": bonus, "advantages_before": base,
        "search_mask": search_mask, "answer_mask": answer_mask, "redundant_mask": redundant_mask,
    }


@torch.no_grad()
def apply_hcr_pre_modulation(
    advantages: torch.Tensor,
    student_log_probs: torch.Tensor,
    teacher_log_probs: torch.Tensor,
    response_mask: torch.Tensor,
    modulation_mask: torch.Tensor | None = None,
    eta_pre: float = 0.25,
    clip_pre: float = 2.0,
    return_intermediates: bool = False,
) -> tuple[torch.Tensor, dict] | tuple[torch.Tensor, dict, dict]:
    """
    Hierarchical Credit Redistribution (micro / intra-turn token level).

    Redistributes turn credit across action tokens via sign-aligned self-normalized
    importance weights over the ex-ante frontier log-likelihood ratio:
        w_tok[t] = exp(sign(A) * eta_pre * clip(delta_t, -clip_pre, clip_pre)) / mean_{t' in M}(...)
        A_hat[t] = A[t] * w_tok[t]
    Strictly conserves mean action credit per turn (mean_{t in M} w_tok[t] == 1) and
    preserves advantage sign everywhere.
    """
    student_log_probs = student_log_probs.detach()
    teacher_log_probs = teacher_log_probs.detach()

    delta = torch.nan_to_num(
        (teacher_log_probs - student_log_probs).float(), nan=0.0, posinf=0.0, neginf=0.0
    )
    advantages_before = advantages.clone()
    adv = torch.nan_to_num(advantages.float(), nan=0.0, posinf=0.0, neginf=0.0)
    resp_bool = response_mask.bool()
    if modulation_mask is not None:
        eff_bool = resp_bool & modulation_mask.to(device=response_mask.device).bool()
    else:
        eff_bool = resp_bool

    counts = eff_bool.sum(dim=-1, keepdim=True)
    active_rows = (counts >= 2) & (adv != 0).any(dim=-1, keepdim=True)

    bounded = delta.clamp(-float(clip_pre), float(clip_pre))
    logits = adv.sign() * float(eta_pre) * bounded
    neg_inf = torch.tensor(float("-inf"), device=logits.device, dtype=logits.dtype)
    masked_logits = torch.where(eff_bool, logits, neg_inf)
    row_max = masked_logits.max(dim=-1, keepdim=True).values
    row_max = torch.where(torch.isfinite(row_max), row_max, torch.zeros_like(row_max))

    exps = torch.where(eff_bool, (masked_logits - row_max).exp(), torch.zeros_like(masked_logits))
    mean_exp = exps.sum(dim=-1, keepdim=True) / counts.clamp_min(1).float()
    raw_w = torch.where(eff_bool, exps / mean_exp.clamp_min(1e-12), torch.ones_like(exps))
    w_tok = torch.where(active_rows & eff_bool, raw_w, torch.ones_like(raw_w))

    new_advantages = torch.nan_to_num(
        (adv * w_tok).to(advantages.dtype) * response_mask, nan=0.0, posinf=0.0, neginf=0.0
    )
    evisd_bonus = new_advantages - advantages_before
    evisd_score = (w_tok - 1.0) * eff_bool.float()

    eff_float = eff_bool.float()
    mask_sum = response_mask.float().sum().clamp(min=1)
    eff_sum = eff_float.sum().clamp(min=1)
    active_row_mask = active_rows.squeeze(-1)
    if active_row_mask.any():
        act_w = w_tok[active_row_mask]
        act_m = eff_bool[active_row_mask]
        row_max_w = act_w.masked_fill(~act_m, 0.0).max(dim=-1).values
        row_var_w = (((act_w - 1.0) ** 2) * act_m.float()).sum(dim=-1) / act_m.sum(dim=-1).clamp_min(1).float()
        w_max_mean = row_max_w.mean().item()
        w_std_mean = row_var_w.sqrt().mean().item()
    else:
        w_max_mean = 1.0
        w_std_mean = 0.0

    metrics = {
        "evisd/delta_mean": ((delta * response_mask.float()).sum() / mask_sum).item(),
        "evisd/score_mean": ((evisd_score * eff_float).sum() / eff_sum).item(),
        "evisd/bonus_abs_mean": ((evisd_bonus.float().abs() * eff_float).sum() / eff_sum).item(),
        "evisd/modulation_token_ratio": (eff_float.sum() / mask_sum).item(),
        "hcr_pre/w_tok_max_mean": w_max_mean,
        "hcr_pre/w_tok_std_mean": w_std_mean,
        "hcr_pre/eta_pre": float(eta_pre),
    }

    if return_intermediates:
        intermediates = {
            "delta": delta.detach(),
            "evisd_score": evisd_score.detach(),
            "evisd_bonus": evisd_bonus.detach(),
            "advantages_before": advantages_before.detach(),
        }
        return new_advantages, metrics, intermediates

    return new_advantages, metrics


def apply_tr_is_advantage_modulation(
    advantages: torch.Tensor,
    student_log_probs: torch.Tensor,
    teacher_log_probs: torch.Tensor,
    response_mask: torch.Tensor,
    modulation_mask: torch.Tensor | None = None,
    evisd_lambda: float = 0.2,
    return_intermediates: bool = False,
    search_score_policy: torch.Tensor | None = None,
    post_log_odds: torch.Tensor | None = None,
    sign_post_by_adv: bool = True,
    silence_gate_tau: float = 0.2,
    eta_post: float | None = None,
) -> tuple[torch.Tensor, dict] | tuple[torch.Tensor, dict, dict]:
    """Trust-Region Self-Interventional Importance Weighting (tanh-free, beta-free).

    Replaces EviSD's `A + lambda * |A| * tanh(beta * delta)` shell with a native
    PPO-clipped importance ratio directly in probability space:
        w_{i,k,t} = clip( (pi_T / pi_S)^{sign(A_i)} * exp(g_{i,k,t} * eta_post * I^post_{i,k}),
                          1 - lambda, 1 + lambda )
        A_hat_{i,k,t} = w_{i,k,t} * A_i
    where:
      - log(pi_T / pi_S) = delta_t = stop_grad(teacher_log_probs - student_log_probs)
      - g_{i,k,t} = exp(-|delta_t| / silence_gate_tau) when silence_gate_tau > 0 else 1.0
      - eta_post defaults to evisd_lambda (matching first-order scale with zero extra tuning)
      - On empty_gap (search_score_policy < 0), w is set to the punitive boundary
        (1 - lambda for A >= 0, 1 + lambda for A < 0).
    """
    lam = float(evisd_lambda)
    post_scale = lam if eta_post is None else float(eta_post)
    lo, hi = 1.0 - lam, 1.0 + lam

    student_log_probs = student_log_probs.detach()
    teacher_log_probs = teacher_log_probs.detach()

    delta = torch.nan_to_num(
        (teacher_log_probs - student_log_probs).float(),
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )
    advantages_before = advantages.clone()
    adv_f = torch.nan_to_num(advantages.float(), nan=0.0, posinf=0.0, neginf=0.0)
    resp_f = response_mask.to(device=adv_f.device, dtype=torch.float32)

    post_f = None
    if post_log_odds is not None:
        post_f = torch.nan_to_num(
            post_log_odds.to(device=adv_f.device, dtype=torch.float32),
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )

    effective_mask = resp_f
    if modulation_mask is not None:
        mod_mask = modulation_mask.to(device=adv_f.device, dtype=torch.float32)
        if post_f is not None:
            post_mask = (post_f != 0).to(dtype=torch.float32)
            mod_mask = torch.maximum(mod_mask, post_mask)
        effective_mask = resp_f * mod_mask

    sign_a = torch.sign(adv_f)
    log_w = sign_a * delta
    gate = None
    if post_f is not None:
        if silence_gate_tau > 0.0:
            gate = torch.exp(-delta.abs() / float(silence_gate_tau))
            post_contrib = post_scale * gate * post_f
        else:
            post_contrib = post_scale * post_f
        log_w = log_w + (post_contrib if sign_post_by_adv else sign_a * post_contrib)

    # Bound exponent before exp() strictly wider than [log(lo), log(hi)] to prevent overflow.
    log_lo = math.log(max(lo, 1e-6)) - 1.0
    log_hi = math.log(hi) + 1.0
    raw_w = torch.exp(log_w.clamp(min=log_lo, max=log_hi))
    w = raw_w.clamp(min=lo, max=hi)

    if search_score_policy is not None:
        pol = search_score_policy.to(device=w.device)
        # Keep annotated non-empty search weights strictly better than the saturated penalty.
        w_pos_guard = torch.where(adv_f >= 0.0, w.clamp_min(lo + 1e-6), w.clamp_max(hi - 1e-6))
        w = torch.where(pol > 0, w_pos_guard, w)
        w_punish = torch.where(adv_f >= 0.0, torch.full_like(w, lo), torch.full_like(w, hi))
        w = torch.where(pol < 0, w_punish, w)

    w_eff = torch.where(effective_mask > 0.0, w, torch.ones_like(w))
    new_adv_f = torch.nan_to_num(adv_f * w_eff * resp_f, nan=0.0, posinf=0.0, neginf=0.0)
    evisd_bonus_f = (new_adv_f - adv_f * resp_f) * effective_mask
    # Normalized score proxy in [-1, 1] for unified case_study logging compatibility
    norm_score = torch.where(
        adv_f.abs() > 1e-12,
        ((w_eff - 1.0) * sign_a / max(lam, 1e-6)).clamp(-1.0, 1.0),
        torch.zeros_like(w_eff),
    )

    with torch.no_grad():
        mask_sum = resp_f.sum().clamp(min=1.0)
        eff_sum = effective_mask.sum().clamp(min=1.0)
        clipped = ((raw_w <= lo) | (raw_w >= hi)).to(dtype=torch.float32) * effective_mask
        metrics = {
            "evisd/delta_mean": ((delta * resp_f).sum() / mask_sum).item(),
            "evisd/score_mean": ((norm_score * effective_mask).sum() / eff_sum).item(),
            "evisd/bonus_abs_mean": ((evisd_bonus_f.abs() * effective_mask).sum() / eff_sum).item(),
            "evisd/modulation_token_ratio": (effective_mask.sum() / mask_sum).item(),
            "evisd/lambda": lam,
            "evisd/tr_is_weight_mean": ((w_eff * effective_mask).sum() / eff_sum).item(),
            "evisd/tr_is_clip_frac": (clipped.sum() / eff_sum).item(),
        }
        if silence_gate_tau > 0.0 and post_f is not None and gate is not None:
            post_active = (post_f != 0) & response_mask.bool()
            metrics["evisd/silence_gate_tau"] = float(silence_gate_tau)
            metrics["evisd/silence_gate_mean"] = (
                gate[post_active].mean().item() if post_active.any() else 0.0
            )
            overlap_active = post_active & (delta.abs() > 1e-4)
            metrics["evisd/silence_gate_overlap_mean"] = (
                gate[overlap_active].mean().item() if overlap_active.any() else 0.0
            )

    new_advantages = new_adv_f.to(dtype=advantages.dtype)
    if return_intermediates:
        intermediates = {
            "delta": delta.detach(),
            "evisd_score": norm_score.detach(),
            "evisd_bonus": evisd_bonus_f.detach(),
            "advantages_before": advantages_before.detach(),
        }
        return new_advantages, metrics, intermediates

    return new_advantages, metrics
