"""Dynamic Frontier Top-K Forward-KL Self-Distillation (DF-FKL) utilities.

Replaces EviSD's scalar advantage modulation (`A + lambda * |A| * tanh(beta * delta)`)
with direct token-level Top-K Forward KL distillation against the Dynamic Frontier
Privileged Teacher on generated action tokens:

    L_DF-FKL(theta) = (1 / |M_resp|) * sum_{(b,t) in M_fkl} KL(p_T^{top-K}(. | h, F) || pi_theta(. | h))

Key properties:
  1. Active even on all-wrong groups (A_i == 0), supplying constructive token-level
     next-hop guidance where GRPO outcome gradient vanishes.
  2. On `empty_gap` search turns (all gold supporting evidence already retrieved),
     masks FKL strictly to the action decision boundary (`<search` opening token)
     while conditioning the teacher on the stop-and-answer cue so probability mass
     is directly shifted from `<search>` onto `<answer>`.
  3. Unannotated search turns (where teacher == student) are masked out (`fkl_mask=0`)
     so they are cleanly handled by complementary Ex-Post CF (`cf_comp`) without overlap.
  4. Normalizes by total valid response tokens (`response_mask.sum()`) for
     microbatch-composition invariance.
"""

from __future__ import annotations

import re
from typing import Any

import torch

from verl.trainer.ppo.evisd_teacher import build_evisd_action_mask

DF_FKL_PRE_MODE = "df_fkl"

_SEARCH_OPEN_RE = re.compile(r"<search>", re.IGNORECASE)


def _first_search_open_token_mask(
    response_ids: torch.Tensor,
    valid_mask: torch.Tensor,
    tokenizer: Any,
) -> torch.Tensor:
    """Return a 1D mask selecting ONLY the decision-opening token(s) of `<search>`."""
    seq_len = response_ids.size(0)
    out = torch.zeros(seq_len, dtype=valid_mask.dtype, device=valid_mask.device)
    valid_len = int(valid_mask.sum().item())
    if valid_len <= 0:
        return out

    valid_ids = response_ids[:valid_len].tolist()
    # Decode incrementally to find the exact token index where `<search>` starts.
    pieces = [tokenizer.decode([tid], skip_special_tokens=False) for tid in valid_ids]
    full_text = "".join(pieces)
    match = _SEARCH_OPEN_RE.search(full_text)
    if match is None:
        return out

    target_lo = match.start()
    target_hi = match.end()
    char_pos = 0
    for idx, piece in enumerate(pieces):
        nxt_pos = char_pos + len(piece)
        if nxt_pos > target_lo and char_pos < target_hi:
            out[idx] = 1
        char_pos = nxt_pos
        if char_pos >= target_hi:
            break
    return out * valid_mask


def build_df_fkl_mask(
    batch: Any,
    tokenizer: Any,
    response_mask: torch.Tensor,
    privilege_stats: list | None,
    *,
    include_search: bool = True,
    include_answer: bool = True,
    empty_gap_decision_only: bool = True,
    positive_only: bool = False,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Build `(B, T_resp)` token mask for Dynamic Frontier self-distillation (DF-FKL / DF-RKL).

    Routing per row:
      - When `positive_only=True` (outcome-consistent Forward KL):
        * Normal annotated search & answer spans are masked ONLY on winning trajectories
          (`episode_reward > 0`), eliminating `<think>`-vs-teacher prefix contradiction
          that otherwise causes mode-covering Forward KL entropy explosion.
        * `empty_gap` decision tokens (`<search>` opening) remain active on ALL trajectories
          since all gold evidence is already present in the prompt regardless of outcome.
      - Answer turn (`include_answer=True`): `<answer>...</answer>` span (all domains).
      - Annotated search turn with remaining frontier (`selection.has_evidence and not selection.empty_gap`):
        `<search>...</search>` span.
      - Annotated search turn with `empty_gap`:
        ONLY the `<search>` opening tag tokens (decision boundary `<search>` vs `<answer>`).
      - Unannotated search turn (`selection is None or not selection.has_evidence`):
        all zeros (no privileged search evidence; handled by `cf_comp`).
    """
    search_mask = build_evisd_action_mask(
        batch=batch,
        tokenizer=tokenizer,
        response_mask=response_mask,
        include_search=include_search,
        include_answer=False,
    )
    answer_mask = build_evisd_action_mask(
        batch=batch,
        tokenizer=tokenizer,
        response_mask=response_mask,
        include_search=False,
        include_answer=include_answer,
    )

    fkl_mask = torch.zeros_like(response_mask)
    bs = response_mask.size(0)
    responses = batch.batch["responses"]

    # Determine per-row outcome success for `positive_only=True` gating.
    ep_rewards = None
    if hasattr(batch, "non_tensor_batch") and batch.non_tensor_batch is not None:
        ep_rewards = batch.non_tensor_batch.get("episode_rewards", None)
    token_scores = batch.batch.get("token_level_scores", None) if hasattr(batch, "batch") else None

    def _is_positive_row(idx: int) -> bool:
        if not positive_only:
            return True
        if ep_rewards is not None and idx < len(ep_rewards):
            try:
                return float(ep_rewards[idx]) > 0.0
            except Exception:
                pass
        if token_scores is not None:
            return float(token_scores[idx].sum().item()) > 0.0
        return True

    annotated_search_rows = 0
    empty_gap_rows = 0
    unannotated_search_rows = 0
    answer_rows = 0
    empty_gap_tokens = 0
    skipped_neg_rows = 0

    for i in range(bs):
        has_ans = bool(answer_mask[i].any().item())
        has_search = bool(search_mask[i].any().item())
        row_pos = _is_positive_row(i)

        if has_ans and include_answer:
            if row_pos:
                fkl_mask[i] = torch.maximum(fkl_mask[i], answer_mask[i])
                answer_rows += 1
            else:
                skipped_neg_rows += 1

        if has_search and include_search and not has_ans:
            sel = privilege_stats[i] if (privilege_stats is not None and i < len(privilege_stats)) else None
            if sel is not None and getattr(sel, "has_evidence", False):
                if getattr(sel, "empty_gap", False):
                    # Always supervise empty_gap decision boundary (<search> -> <answer>)
                    empty_gap_rows += 1
                    if empty_gap_decision_only:
                        dec_mask = _first_search_open_token_mask(responses[i], response_mask[i], tokenizer)
                        if dec_mask.any().item():
                            fkl_mask[i] = torch.maximum(fkl_mask[i], dec_mask)
                            empty_gap_tokens += int(dec_mask.sum().item())
                        else:
                            nz = search_mask[i].nonzero(as_tuple=True)[0]
                            if len(nz) > 0:
                                fkl_mask[i, nz[0]] = 1
                                empty_gap_tokens += 1
                    else:
                        fkl_mask[i] = torch.maximum(fkl_mask[i], search_mask[i])
                        empty_gap_tokens += int(search_mask[i].sum().item())
                elif row_pos:
                    annotated_search_rows += 1
                    fkl_mask[i] = torch.maximum(fkl_mask[i], search_mask[i])
                else:
                    skipped_neg_rows += 1
            else:
                unannotated_search_rows += 1

    fkl_mask = (fkl_mask * response_mask).to(dtype=response_mask.dtype)
    resp_total = float(response_mask.sum().clamp_min(1.0).item())
    fkl_total = float(fkl_mask.sum().item())

    metrics = {
        "df_fkl/annotated_search_rows": float(annotated_search_rows),
        "df_fkl/empty_gap_rows": float(empty_gap_rows),
        "df_fkl/unannotated_search_rows": float(unannotated_search_rows),
        "df_fkl/answer_rows": float(answer_rows),
        "df_fkl/skipped_neg_rows": float(skipped_neg_rows),
        "df_fkl/empty_gap_tokens": float(empty_gap_tokens),
        "df_fkl/mask_token_ratio": fkl_total / resp_total,
    }
    return fkl_mask, metrics


def extract_topk_teacher_dist(
    logits: torch.Tensor,
    topk: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Extract renormalized Top-K teacher `(token_ids[int32], probs[bfloat16])` from logits.

    Algebraic identity: `softmax(topk_logits)` equals the exact full-vocabulary top-K
    probabilities renormalized to sum to 1, without needing a full-vocab `logsumexp`.
    """
    k = min(int(topk), logits.size(-1))
    topk_vals, topk_ids = torch.topk(logits, k=k, dim=-1)
    topk_probs = torch.softmax(topk_vals.float(), dim=-1).to(dtype=torch.bfloat16)
    return topk_ids.to(dtype=torch.int32), topk_probs


def compute_topk_forward_kl_loss(
    logits: torch.Tensor,
    teacher_topk_ids: torch.Tensor,
    teacher_topk_probs: torch.Tensor,
    fkl_mask: torch.Tensor,
    response_mask: torch.Tensor,
    *,
    indices: torch.Tensor | None = None,
    batch_size: int | None = None,
    seqlen: int | None = None,
    max_kl_per_token: float = 10.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute exact Gibbs-non-negative Top-K Forward KL loss over active action tokens.

    Supports both:
      - Dense path (`indices is None`): `logits` has shape `(B, T_resp, V)`.
      - Packed FlashAttn rmpad path (`indices is not None`): `logits` has shape `(total_nnz, V)`
        where `indices` maps each packed token to its flat `(b * seqlen + s)` index in `(B, seqlen)`.
        Position `s` predicts token `s + 1`, so `s in [seqlen - T_resp - 1, seqlen - 2]`
        aligns 1-to-1 with `responses[:, 0 : T_resp]`.
    """
    eff_mask = (fkl_mask.to(device=logits.device) * response_mask.to(device=logits.device)) > 0
    resp_denom = response_mask.to(device=logits.device, dtype=torch.float32).sum().clamp_min(1.0)
    response_length = response_mask.size(1)

    if indices is not None:
        assert batch_size is not None and seqlen is not None
        resp_start_s = seqlen - response_length - 1
        full_mask = torch.zeros((batch_size, seqlen), dtype=torch.bool, device=logits.device)
        full_mask[:, resp_start_s : seqlen - 1] = eff_mask
        active_rmpad_idx = full_mask.reshape(-1)[indices].nonzero(as_tuple=True)[0]

        if active_rmpad_idx.numel() == 0:
            zero = logits[:1, :1].sum() * 0.0
            return zero, {
                "df_fkl/loss": 0.0,
                "df_fkl/token_kl_mean": 0.0,
                "df_fkl/active_token_ratio": 0.0,
            }

        flat_pos = indices[active_rmpad_idx]
        b_idx = torch.div(flat_pos, seqlen, rounding_mode="floor")
        r_idx = (flat_pos % seqlen) - resp_start_s
        active_logits = logits[active_rmpad_idx]  # (N_act, V)
        active_topk_ids = teacher_topk_ids[b_idx, r_idx].to(device=logits.device, dtype=torch.long)
        active_topk_probs = teacher_topk_probs[b_idx, r_idx].to(device=logits.device, dtype=torch.float32)
    else:
        b_idx, r_idx = eff_mask.nonzero(as_tuple=True)
        if b_idx.numel() == 0:
            zero = logits[:1, :1, :1].sum() * 0.0
            return zero, {
                "df_fkl/loss": 0.0,
                "df_fkl/token_kl_mean": 0.0,
                "df_fkl/active_token_ratio": 0.0,
            }
        active_logits = logits[b_idx, r_idx]  # (N_act, V)
        active_topk_ids = teacher_topk_ids[b_idx, r_idx].to(device=logits.device, dtype=torch.long)
        active_topk_probs = teacher_topk_probs[b_idx, r_idx].to(device=logits.device, dtype=torch.float32)

    # Renormalize p_T defensively (bfloat16 rounding) so sum_k p_T == 1 strictly.
    p_t = active_topk_probs.clamp_min(0.0)
    p_t = p_t / p_t.sum(dim=-1, keepdim=True).clamp_min(1e-8)

    # Exact full-vocabulary student log-probabilities at the teacher's Top-K token IDs.
    active_logits_f32 = active_logits.float()
    log_z = torch.logsumexp(active_logits_f32, dim=-1, keepdim=True)  # (N_act, 1)
    student_topk_logp = torch.gather(active_logits_f32, dim=-1, index=active_topk_ids) - log_z

    # KL(p_T || pi_S) = sum_k p_T(k) * (log p_T(k) - log pi_S(k)) >= 0 by Gibbs' inequality.
    log_p_t = torch.log(p_t.clamp_min(1e-12))
    kl_per_token = (p_t * (log_p_t - student_topk_logp)).sum(dim=-1).clamp_min(0.0)

    if max_kl_per_token is not None and max_kl_per_token > 0:
        kl_per_token = kl_per_token.clamp_max(float(max_kl_per_token))

    # Normalize by total valid response tokens so per-token gradient is invariant to microbatch mix.
    loss = kl_per_token.sum() / resp_denom
    metrics = {
        "df_fkl/loss": float(loss.detach().item()),
        "df_fkl/token_kl_mean": float(kl_per_token.detach().mean().item()),
        "df_fkl/active_token_ratio": float(kl_per_token.numel()) / float(resp_denom.item()),
    }
    return loss, metrics


def compute_onpolicy_reverse_kl_loss(
    student_log_probs: torch.Tensor,
    teacher_log_probs: torch.Tensor,
    fkl_mask: torch.Tensor,
    response_mask: torch.Tensor,
    *,
    max_gap: float = 5.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute exact symmetric on-policy Reverse-KL policy-gradient surrogate (DF-RKL).

    For on-policy samples y ~ pi_theta:
        grad_theta KL(pi_theta || pi_T) = E[ (log pi_theta(y_t) - log pi_T(y_t))_sg * grad_theta log pi_theta(y_t) ]

    Properties:
      - Mode-seeking: never inflates student entropy on inconsistent/failed prefixes.
      - Zero `<think>`-vs-teacher hallucination: only pushes down student-sampled tokens
        disfavored by the privileged teacher (e.g. wrong queries, `empty_gap` `<search>`),
        and pushes up student-sampled tokens favored by the teacher.
      - Active on ALL trajectories including `A_i == 0` all-wrong groups.
      - Symmetric linear clip `[-max_gap, +max_gap]` prevents `exp(r)` gradient spikes.
    """
    eff_mask = (fkl_mask.to(device=student_log_probs.device, dtype=torch.float32)
                * response_mask.to(device=student_log_probs.device, dtype=torch.float32))
    resp_denom = response_mask.to(device=student_log_probs.device, dtype=torch.float32).sum().clamp_min(1.0)
    active_count = eff_mask.sum()

    if float(active_count.item()) <= 0.0:
        zero = student_log_probs[:1, :1].sum() * 0.0
        return zero, {
            "df_fkl/loss": 0.0,
            "df_fkl/token_kl_mean": 0.0,
            "df_fkl/token_gap_abs_mean": 0.0,
            "df_fkl/active_token_ratio": 0.0,
        }

    s_lp = student_log_probs.float()
    t_lp = teacher_log_probs.detach().to(device=s_lp.device, dtype=torch.float32)
    # Reverse-KL score coefficient: (log pi_S - log pi_T).detach()
    # Positive when student > teacher -> minimizing (coef * log pi_S) pushes log pi_S DOWN.
    # Negative when teacher > student -> minimizing (coef * log pi_S) pushes log pi_S UP.
    rev_gap = (s_lp.detach() - t_lp).clamp(min=-float(max_gap), max=float(max_gap))
    surrogate_per_token = rev_gap * s_lp * eff_mask
    loss = surrogate_per_token.sum() / resp_denom

    with torch.no_grad():
        raw_gap = (s_lp - t_lp)
        mean_kl = float(((raw_gap * eff_mask).sum() / active_count.clamp_min(1.0)).item())
        abs_gap = float(((raw_gap.abs() * eff_mask).sum() / active_count.clamp_min(1.0)).item())

    metrics = {
        "df_fkl/loss": float(loss.detach().item()),
        "df_fkl/token_kl_mean": mean_kl,
        "df_fkl/token_gap_abs_mean": abs_gap,
        "df_fkl/active_token_ratio": float(active_count.item()) / float(resp_denom.item()),
    }
    return loss, metrics
