r"""Zero-annotation Hindsight Causal Necessity & Sufficiency (`hindsight_ns`) attribution.

Operates purely ex-post on verified winning multi-search trajectories (A_i > 0, K >= 2)
with zero gold supporting-fact annotations and zero privileged teacher forwards:
  1. Causal Necessity (k = 1..K, unlocking k = 1 without the 0-document cliff):
       - Leave-One-Out Terminal Attribution:
           U_term[i, k] = l(a_ans* | h_T) - l(a_ans* | h_T \ o_k)
         (since K >= 2, ablating any single o_k always retains K - 1 >= 1 documents).
       - Optional 1-Step Bridge Attribution (for intermediate 2 <= k < K; at k = K,
         U_step == U_term identically):
           U_step[i, k] = l(a_{k+1} | h_{k+1}) - l(a_{k+1} | h_{k+1} \ o_k)
       - Necessity Utility:
           U_nec[i, k] = U_term[i, 1]                   if k == 1 (or nec_mode == "loo_only")
                       = max(U_step[i, k], U_term[i, k]) if k >= 2 and nec_mode == "dual_max"
       - Denoised via Rao-Blackwell same-doc pooling, centered strictly within winning
         subgroups (uid, k, A_i > 0) for exact zero covariance bias, and scaled by global std.
  2. Causal Sufficiency (k >= 2, unsupervised early-stop / empty_gap detector):
       - Suffix-Ablation Sufficiency Gap:
           Gap[i, k] = l(a_ans* | h_T) - l(a_ans* | h_k)
         where h_k is the exact prompt prior to issuing search k.
       - When Gap[i, k] <= suf_thresh, context h_k already entails the verified answer a_ans*;
         search k is penalized to s = -1.0 (mod = -lambda_post), trimming positive advantage
         from +A_i down to +(1 - lambda_post) * A_i without any positive search-inflation bias.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
import math
import re

import numpy as np
import torch

from verl.trainer.ppo.post_readiness import (
    ACTION_SPAN,
    DIRECT_ACT_SHELL,
    GROUP_EPS,
    OBSERVATION,
    SEARCH,
    SEARCH_MARKER,
    STRUCTURE,
    THINK,
    _ablate_last_observation,
    _decode,
    _query_span,
    apply_post_readiness,
)

HINDSIGHT_NS_MODE = "hindsight_ns"
HINDSIGHT_NEC_MODES = frozenset({"dual_max", "loo_only"})
ANSWER_SPAN = re.compile(r"<answer>.*?</answer>", re.I | re.S)


def _extract_canonical_gold_answer(batch, row_idx: int) -> str | None:
    """Extract canonical RLVR ground-truth answer string y* (zero document annotation)."""
    rows = batch.non_tensor_batch
    for field_name in ("env_kwargs", "reward_model"):
        col = rows.get(field_name, None)
        if col is None or row_idx >= len(col):
            continue
        item = col[row_idx]
        if not isinstance(item, dict):
            continue
        gt = item.get("ground_truth", {})
        target = gt.get("target", gt) if isinstance(gt, dict) else gt
        if isinstance(target, np.ndarray):
            target = target.tolist()
        if isinstance(target, str) and target.strip():
            return target.strip()
        if isinstance(target, (list, tuple)):
            for cand in target:
                s = str(cand).strip()
                if s:
                    return s
    return None


def _reconstruct_terminal_prompt(
    tokenizer,
    question: str,
    search_pairs: list[tuple[str, str]],
) -> str | None:
    """Reconstruct terminal prompt h_T for timeout trajectories that never emitted <answer>."""
    if not question or not search_pairs:
        return None
    from agent_system.environments.prompts.search import SEARCH_TEMPLATE

    lines = [f"Step {i + 1}:{act} {obs}\n" for i, (act, obs) in enumerate(search_pairs)]
    user_text = SEARCH_TEMPLATE.format(
        task_description=question,
        memory_context="\n".join(lines),
        step_count=len(lines),
    )
    apply_tpl = getattr(tokenizer, "apply_chat_template", None)
    if callable(apply_tpl):
        try:
            return apply_tpl(
                [{"role": "user", "content": user_text}],
                tokenize=False,
                add_generation_prompt=True,
            )
        except Exception:
            pass
    return user_text


def apply_hindsight_ns_advantages(
    base_advantages: torch.Tensor,
    cur_advantages: torch.Tensor,
    modulation: torch.Tensor | None,
    aw_adv: torch.Tensor | None = None,
) -> torch.Tensor:
    """Apply bounded Hindsight NS modulation on A != 0 and gated zero-mean rescue on all-wrong A == 0."""
    out = apply_post_readiness(base_advantages, cur_advantages, modulation)
    if aw_adv is None:
        return out
    base = torch.nan_to_num(base_advantages, nan=0.0, posinf=0.0, neginf=0.0)
    aw = torch.nan_to_num(aw_adv.to(device=out.device, dtype=out.dtype), nan=0.0, posinf=0.0, neginf=0.0)
    zero_base = base.abs() <= GROUP_EPS
    return torch.where(zero_base & (aw != 0), aw, out)


@dataclass
class HindsightSearchTurn:
    search_k: int  # 1-based ordinal in 1..K
    step: int
    search_rows: list[int]  # all duplicate rows from adjust_batch for this (traj_uid, step)
    search_columns: list[int]  # interior <search> query token columns
    obs_key: str
    # Suffix-ablation prompt h_k + shell (populated for k >= 2 when enable_sufficiency=True)
    suffix_prompt_ids: list[int] | None = None
    # LOO terminal prompt (h_T \ o_k) + shell
    loo_prompt_ids: list[int] = field(default_factory=list)
    # 1-step bridge prompts/action (populated only for intermediate 2 <= k < K when nec_mode == "dual_max")
    bridge_factual_ids: list[int] | None = None
    bridge_ablated_ids: list[int] | None = None
    bridge_action_ids: list[int] | None = None


@dataclass
class HindsightTrajectory:
    uid: str
    traj_uid: str
    source: str
    num_searches: int
    terminal_factual_ids: list[int]
    terminal_answer_ids: list[int]
    turns: list[HindsightSearchTurn]
    # Zero-document baseline prompt h_1 + shell (populated when od_free=True on winning multi-search trajs)
    base_prompt_ids: list[int] | None = None
    # Outcome regime: +1 (winning A>0), -1 (losing A<0), 0 (all-wrong A==0 & R<=0)
    regime: int = 1


def _nonempty_observation_matches(prompt_text: str) -> list[re.Match]:
    """Return non-empty <documents>...</documents> (or <information>) blocks, skipping
    empty instructional placeholders such as `<documents> </documents>` in SEARCH_TEMPLATE."""
    return [m for m in OBSERVATION.finditer(prompt_text) if m.group(2).strip()]


def _ablate_ith_observation(prompt_text: str, obs_idx: int) -> str | None:
    """Replace the `obs_idx`-th (0-based) non-empty <documents>...</documents> block with empty tags."""
    matches = _nonempty_observation_matches(prompt_text)
    if obs_idx < 0 or obs_idx >= len(matches):
        return None
    target = matches[obs_idx]
    tag = target.group(1)
    return prompt_text[:target.start()] + f"<{tag}></{tag}>" + prompt_text[target.end():]


def _encode_prompt_with_shell(tokenizer, prompt_text: str, prompt_width: int) -> list[int] | None:
    ids = tokenizer.encode(prompt_text + DIRECT_ACT_SHELL, add_special_tokens=False)
    if not ids:
        return None
    if len(ids) > prompt_width:
        ids = ids[-prompt_width:]
    return ids


def prepare_hindsight_ns_trajectories(
    batch,
    tokenizer,
    advantages: torch.Tensor,
    *,
    nec_mode: str = "dual_max",
    enable_k1: bool = True,
    enable_necessity: bool = True,
    enable_sufficiency: bool = True,
    od_free: bool = False,
    use_gold_answer: bool = False,
    include_losing: bool = False,
    include_k1_trajs: bool = False,
    all_wrong_rescue: bool = False,
) -> tuple[list[HindsightTrajectory], dict[str, list[int]], int]:
    """Extract eligible trajectories for Hindsight Causal Necessity & Sufficiency.

    Legacy mode (`use_gold_answer=False`): strictly winning (A_i > 0) multi-search (K >= 2)
    trajectories using the trajectory's own verified `<answer>...</answer>`.
    Unified mode (`use_gold_answer=True`): anchors counterfactuals on canonical RLVR ground-truth
    final answer `<answer>{y*}</answer>` (zero document annotation), seamlessly covering winning
    (A_i > 0), losing (A_i < 0), single-search (K = 1), and all-wrong (A_i == 0, R <= 0) groups.
    """
    if nec_mode not in HINDSIGHT_NEC_MODES:
        raise ValueError(f"Unknown hindsight_nec_mode: {nec_mode!r}")

    rows = batch.non_tensor_batch
    tensors = batch.batch
    responses = tensors["responses"].detach().cpu()
    masks = tensors["response_mask"].detach().cpu().bool()
    input_ids = tensors["input_ids"].detach().cpu()
    prompt_width = input_ids.shape[1] - responses.shape[1]
    prompt_mask = tensors["attention_mask"][:, :prompt_width].detach().cpu().bool()
    adv_cpu = advantages.detach().cpu().float()
    ep_rewards = rows.get("episode_rewards", None)
    token_scores = tensors.get("token_level_scores", None)
    row_scores = token_scores.detach().cpu().float().sum(dim=-1) if token_scores is not None else None
    env_kwargs_col = rows.get("env_kwargs", None)

    groups = defaultdict(lambda: defaultdict(list))
    for i, (tuid, step) in enumerate(zip(rows["traj_uid"], rows["turn_step"], strict=True)):
        groups[tuid][int(step)].append(i)

    capacity = len(responses)
    flags = rows.get("is_action_valid", [True] * capacity)
    feedback = rows.get("search_feedback", [""] * capacity)
    sources = rows.get("data_source", ["unknown"] * capacity)

    trajs: list[HindsightTrajectory] = []
    source_attempts: dict[str, list[int]] = defaultdict(list)
    winning_multi_attempted = 0
    min_k = 1 if (use_gold_answer and include_k1_trajs) else 2

    for tuid, history in groups.items():
        sorted_steps = sorted(history.items())
        first_row = sorted_steps[0][1][0]
        uid = str(rows["uid"][first_row])
        traj_uid = str(tuid)
        source = str(sources[first_row])

        # Count search attempts for telemetry across all rollouts
        search_entries = []
        ans_row = None
        all_searches_valid = True
        traj_attempts = 0
        for step, copies in sorted_steps:
            i = copies[0]
            col = masks[i].nonzero(as_tuple=True)[0].tolist()
            if not col:
                continue
            raw = responses[i, col].tolist()
            text = _decode(tokenizer, raw)
            if SEARCH_MARKER.search(text):
                traj_attempts += 1
                match = SEARCH.search(text)
                obs = feedback[i]
                obs_match = OBSERVATION.fullmatch(obs.strip()) if isinstance(obs, str) else None
                if (not flags[i] or not match or len(SEARCH_MARKER.findall(text)) != 2
                        or not obs_match or not obs_match[2].strip()):
                    all_searches_valid = False
                    continue
                query = match[1]
                before = THINK.sub("", text[:match.start()])
                if (not query.strip() or STRUCTURE.search(query) or STRUCTURE.search(before)
                        or STRUCTURE.search(text[match.end():])):
                    all_searches_valid = False
                    continue
                lo = match.start(1) + len(query) - len(query.lstrip())
                hi = match.start(1) + len(query.rstrip())
                columns = _query_span(tokenizer, raw, col, text, lo, hi)
                if not columns:
                    all_searches_valid = False
                    continue
                obs_key = " ".join(obs_match[2].split())
                search_entries.append((step, list(copies), columns, obs_key, match.group(0), obs.strip()))
            elif ANSWER_SPAN.search(text):
                ans_row = i

        source_attempts[source].append(traj_attempts)

        if not all_searches_valid or len(search_entries) < min_k:
            continue
        if (not use_gold_answer) and ans_row is None:
            continue

        first_search_row = search_entries[0][1][0]
        first_search_col = search_entries[0][2][0]
        adv_val = float(adv_cpu[first_search_row, first_search_col].item())
        if not math.isfinite(adv_val):
            continue

        if adv_val > GROUP_EPS:
            regime = 1
        elif adv_val < -GROUP_EPS:
            if not (use_gold_answer and include_losing):
                continue
            regime = -1
        else:
            if not (use_gold_answer and all_wrong_rescue):
                continue
            # Strictly rescue ALL-WRONG groups (reward <= 0), never all-correct groups!
            ep_r = None
            if ep_rewards is not None:
                ep_r = float(ep_rewards[first_search_row])
            elif row_scores is not None:
                # Sum rewards across all steps of this trajectory
                ep_r = float(sum(row_scores[cs[0]].item() for _, cs in sorted_steps))
            if ep_r is None or not math.isfinite(ep_r) or ep_r > 0.0:
                continue
            regime = 0

        if regime == 1 and len(search_entries) >= 2:
            winning_multi_attempted += 1

        # Determine target answer token IDs: canonical y* (unified mode) or trajectory's own verified <answer>
        if use_gold_answer:
            gold_ans = _extract_canonical_gold_answer(batch, first_row)
            if not gold_ans:
                continue
            pure_ans_text = f"<answer>{gold_ans}</answer>"
        else:
            if ans_row is None:
                continue
            ans_cols = masks[ans_row].nonzero(as_tuple=True)[0].tolist()
            if not ans_cols:
                continue
            ans_text = _decode(tokenizer, responses[ans_row, ans_cols].tolist())
            ans_matches = list(ANSWER_SPAN.finditer(ans_text))
            if len(ans_matches) != 1:
                continue
            pure_ans_text = ans_matches[0].group(0)

        terminal_answer_ids = tokenizer.encode(pure_ans_text, add_special_tokens=False)
        if not terminal_answer_ids or len(terminal_answer_ids) > responses.shape[1]:
            continue

        # Obtain terminal prompt h_T containing all K observations
        num_k = len(search_entries)
        term_prompt_text = None
        if ans_row is not None:
            term_p_ids = input_ids[ans_row, :prompt_width][prompt_mask[ans_row]]
            if len(term_p_ids) > 0:
                term_prompt_text = tokenizer.decode(term_p_ids.tolist(), skip_special_tokens=False)
        elif use_gold_answer:
            q_text = ""
            if env_kwargs_col is not None and isinstance(env_kwargs_col[first_row], dict):
                q_text = str(env_kwargs_col[first_row].get("question", "") or "")
            term_prompt_text = _reconstruct_terminal_prompt(
                tokenizer,
                q_text,
                [(e[4], e[5]) for e in search_entries],
            )
        if not term_prompt_text:
            continue

        obs_matches = _nonempty_observation_matches(term_prompt_text)
        if len(obs_matches) != num_k:
            continue

        terminal_factual_ids = _encode_prompt_with_shell(tokenizer, term_prompt_text, prompt_width)
        if terminal_factual_ids is None:
            continue

        # Zero-doc baseline prompt h_1 is ONLY needed for winning multi-search OD-Free de-masking
        base_prompt_ids = None
        if regime == 1 and num_k >= 2 and od_free and enable_necessity and enable_k1 and enable_sufficiency:
            p1_row = search_entries[0][1][0]
            p1_ids = input_ids[p1_row, :prompt_width][prompt_mask[p1_row]]
            if len(p1_ids) > 0:
                p1_text = tokenizer.decode(p1_ids.tolist(), skip_special_tokens=False)
                base_prompt_ids = _encode_prompt_with_shell(tokenizer, p1_text, prompt_width)

        turns: list[HindsightSearchTurn] = []
        traj_ok = True
        for idx_k, (step, copies, columns, obs_key, _, _) in enumerate(search_entries):
            search_k = idx_k + 1
            need_nec = enable_necessity and (enable_k1 or search_k >= 2)
            loo_ids: list[int] = []
            if need_nec:
                loo_text = _ablate_ith_observation(term_prompt_text, idx_k)
                if loo_text is None:
                    traj_ok = False
                    break
                enc_loo = _encode_prompt_with_shell(tokenizer, loo_text, prompt_width)
                if enc_loo is None:
                    traj_ok = False
                    break
                loo_ids = enc_loo

            # Sufficiency early-stop is empirically well-defined strictly on verified-sufficient winning trajs (regime == 1)
            suffix_ids = None
            if regime == 1 and enable_sufficiency and search_k >= 2:
                row_k = copies[0]
                pk_ids = input_ids[row_k, :prompt_width][prompt_mask[row_k]]
                if len(pk_ids) > 0:
                    pk_text = tokenizer.decode(pk_ids.tolist(), skip_special_tokens=False)
                    suffix_ids = _encode_prompt_with_shell(tokenizer, pk_text, prompt_width)

            bridge_f_ids = None
            bridge_a_ids = None
            bridge_act_ids = None
            # 1-step action bridge strictly on winning multi-search trajs (on losing trajs, next action leads to error!)
            if regime == 1 and need_nec and nec_mode == "dual_max" and 2 <= search_k < num_k:
                next_copies = history.get(step + 1)
                if next_copies:
                    next_row = next_copies[0]
                    next_cols = masks[next_row].nonzero(as_tuple=True)[0].tolist()
                    if next_cols:
                        next_text = _decode(tokenizer, responses[next_row, next_cols].tolist())
                        act_matches = list(ACTION_SPAN.finditer(next_text))
                        if len(act_matches) == 1:
                            b_act_ids = tokenizer.encode(act_matches[0].group(0), add_special_tokens=False)
                            if b_act_ids and len(b_act_ids) <= responses.shape[1]:
                                nxt_p = input_ids[next_row, :prompt_width][prompt_mask[next_row]]
                                if len(nxt_p) > 0:
                                    nxt_p_text = tokenizer.decode(nxt_p.tolist(), skip_special_tokens=False)
                                    nxt_abl_text = _ablate_last_observation(nxt_p_text)
                                    if nxt_abl_text is not None:
                                        bf = _encode_prompt_with_shell(tokenizer, nxt_p_text, prompt_width)
                                        ba = _encode_prompt_with_shell(tokenizer, nxt_abl_text, prompt_width)
                                        if bf is not None and ba is not None:
                                            bridge_f_ids = bf
                                            bridge_a_ids = ba
                                            bridge_act_ids = b_act_ids

            turns.append(
                HindsightSearchTurn(
                    search_k=search_k,
                    step=step,
                    search_rows=copies,
                    search_columns=columns,
                    obs_key=obs_key,
                    suffix_prompt_ids=suffix_ids,
                    loo_prompt_ids=loo_ids,
                    bridge_factual_ids=bridge_f_ids,
                    bridge_ablated_ids=bridge_a_ids,
                    bridge_action_ids=bridge_act_ids,
                )
            )

        if traj_ok and len(turns) == num_k:
            trajs.append(
                HindsightTrajectory(
                    uid=uid,
                    traj_uid=traj_uid,
                    source=source,
                    num_searches=num_k,
                    terminal_factual_ids=terminal_factual_ids,
                    terminal_answer_ids=terminal_answer_ids,
                    turns=turns,
                    base_prompt_ids=base_prompt_ids,
                    regime=regime,
                )
            )

    return trajs, source_attempts, winning_multi_attempted


def build_hindsight_ns_batch(batch, trajs: list[HindsightTrajectory], tokenizer):
    """Pack only the minimal forward rows needed for winning multi-search trajectories."""
    from verl import DataProto
    from verl.utils.model import compute_position_id_with_mask

    if not trajs:
        return None, {}

    tensors = batch.batch
    responses = tensors["responses"]
    response_length = responses.size(1)
    prompt_width = tensors["input_ids"].size(1) - response_length
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

    out_input_ids = []
    out_attention_mask = []
    out_position_ids = []
    out_responses = []

    def _append_row(prompt_token_ids: list[int], action_token_ids: list[int]) -> tuple[int, int]:
        row_idx = len(out_input_ids)
        p_ids = torch.tensor(prompt_token_ids, dtype=torch.long)
        actual_len = p_ids.numel()
        pad_len = prompt_width - actual_len
        if pad_len > 0:
            p_ids = torch.cat([torch.full((pad_len,), pad_id, dtype=torch.long), p_ids])
            p_mask = torch.cat([torch.zeros(pad_len, dtype=torch.long), torch.ones(actual_len, dtype=torch.long)])
        else:
            p_mask = torch.ones(actual_len, dtype=torch.long)

        act_ids = torch.tensor(action_token_ids[:response_length], dtype=torch.long)
        act_len = act_ids.numel()
        r_pad = response_length - act_len
        if r_pad > 0:
            r_ids = torch.cat([act_ids, torch.full((r_pad,), pad_id, dtype=torch.long)])
            r_mask = torch.cat([torch.ones(act_len, dtype=torch.long), torch.zeros(r_pad, dtype=torch.long)])
        else:
            r_ids = act_ids
            r_mask = torch.ones(response_length, dtype=torch.long)

        full_ids = torch.cat([p_ids, r_ids])
        full_mask = torch.cat([p_mask, r_mask])
        pos_ids = compute_position_id_with_mask(full_mask.unsqueeze(0))[0]
        out_input_ids.append(full_ids)
        out_attention_mask.append(full_mask)
        out_position_ids.append(pos_ids)
        out_responses.append(r_ids)
        return row_idx, act_len

    # Map: (traj_idx, kind, search_k) -> (row_idx, act_len)
    row_map: dict[tuple[int, str, int], tuple[int, int]] = {}
    for t_idx, traj in enumerate(trajs):
        row_map[(t_idx, "term_f", 0)] = _append_row(traj.terminal_factual_ids, traj.terminal_answer_ids)
        if traj.base_prompt_ids is not None:
            row_map[(t_idx, "base", 0)] = _append_row(traj.base_prompt_ids, traj.terminal_answer_ids)
        for turn in traj.turns:
            if turn.loo_prompt_ids:
                row_map[(t_idx, "loo", turn.search_k)] = _append_row(turn.loo_prompt_ids, traj.terminal_answer_ids)
            if turn.suffix_prompt_ids is not None:
                row_map[(t_idx, "suf", turn.search_k)] = _append_row(turn.suffix_prompt_ids, traj.terminal_answer_ids)
            if (turn.bridge_factual_ids is not None
                    and turn.bridge_ablated_ids is not None
                    and turn.bridge_action_ids is not None):
                row_map[(t_idx, "br_f", turn.search_k)] = _append_row(turn.bridge_factual_ids, turn.bridge_action_ids)
                row_map[(t_idx, "br_a", turn.search_k)] = _append_row(turn.bridge_ablated_ids, turn.bridge_action_ids)

    proto = DataProto.from_dict(
        tensors={
            "input_ids": torch.stack(out_input_ids),
            "attention_mask": torch.stack(out_attention_mask),
            "position_ids": torch.stack(out_position_ids),
            "responses": torch.stack(out_responses),
        }
    )
    return proto, row_map


def compute_hindsight_ns_modulation(
    batch,
    trajs: list[HindsightTrajectory],
    row_map: dict[tuple[int, str, int], tuple[int, int]],
    lp_tensor: torch.Tensor | None,
    source_attempts: dict[str, list[int]],
    winning_multi_attempted: int,
    *,
    lambda_post: float = 0.2,
    beta_post: float = 0.45,
    clip_post: float = 3.0,
    enable_k1: bool = True,
    enable_necessity: bool = True,
    enable_sufficiency: bool = True,
    suf_thresh: float = 0.15,
    od_free: bool = False,
    dedup_doc_u: bool = True,
    scale_scope: str = "global",
    all_wrong_rescue: bool = False,
    aw_lambda: float = 0.15,
    aw_min_u: float = 0.50,
    return_aw_adv: bool = False,
):
    """Compute bounded hindsight modulation tensor in [-lambda_post, +lambda_post].

    Supports both legacy winning-only mode and unified y*-anchored all-trajectory mode:
      - Grouping by `(uid, search_k, regime)` where `regime in {+1 (winning), -1 (losing), 0 (all-wrong)}`
        guarantees exact zero expected covariance bias inside EVERY regime separately.
      - For A != 0 (both winning +1 and losing -1), `mod` is applied uniformly as
        `A_hat = A + |A| * mod`, which boosts helpful evidence turns on winners AND softens
        penalty on evidence-finding turns on losers (while concentrating penalty on junk turns).
      - Sufficiency early-stop (`Gap <= suf_thresh => mod = -lambda_post`) and OD-Free de-masking
        apply strictly on verified-sufficient winning trajectories (`regime == +1`).
      - When `all_wrong_rescue=True` and `return_aw_adv=True`, all-wrong groups (`regime == 0`)
        whose max pooled `U_nec >= aw_min_u` receive zero-mean bounded rescue advantages
        `aw_adv = aw_lambda * tanh(I_nec)` strictly on `<search>` query tokens.
    """
    shape = batch.batch["response_mask"].shape
    mod = torch.zeros(shape, dtype=torch.float32)
    aw_adv = torch.zeros(shape, dtype=torch.float32) if (all_wrong_rescue or return_aw_adv) else None

    lp_cpu = lp_tensor.detach().cpu().float() if lp_tensor is not None else None

    def _mean_lp(key: tuple[int, str, int]) -> float | None:
        if lp_cpu is None or key not in row_map:
            return None
        r_idx, act_len = row_map[key]
        if act_len <= 0 or r_idx >= lp_cpu.shape[0]:
            return None
        vals = lp_cpu[r_idx, :act_len]
        if not torch.isfinite(vals).all():
            return None
        return float(vals.mean().item())

    # Group turns strictly by (uid, search_k, regime) for exact zero-bias subgroup centering
    raw_grouped: dict[tuple[str, int, int], list[tuple[HindsightSearchTurn, float, float | None]]] = defaultdict(list)
    u_term_by_k: dict[int, list[float]] = defaultdict(list)
    u_nec_by_k: dict[int, list[float]] = defaultdict(list)
    u_nec_by_regime: dict[int, list[float]] = defaultdict(list)
    gap_by_k: dict[int, list[float]] = defaultdict(list)
    redundant_turns: list[HindsightSearchTurn] = []
    suf_eligible = 0
    od_demasked_count = 0
    od_u_lifts: list[float] = []
    win_trajs = 0
    lose_trajs = 0
    aw_trajs = 0

    for t_idx, traj in enumerate(trajs):
        lp_term_f = _mean_lp((t_idx, "term_f", 0))
        if lp_term_f is None:
            continue
        if traj.regime == 1:
            win_trajs += 1
        elif traj.regime == -1:
            lose_trajs += 1
        else:
            aw_trajs += 1
        lp_base = _mean_lp((t_idx, "base", 0))

        # 1) Evaluate Sufficiency gaps strictly on verified-sufficient winning multi-search trajs
        lp_suf_by_k: dict[int, float] = {}
        gap_by_turn_k: dict[int, float] = {}
        k_star = traj.num_searches
        if traj.regime == 1 and enable_sufficiency and traj.num_searches >= 2:
            for turn in traj.turns:
                if turn.search_k >= 2:
                    lp_suf = _mean_lp((t_idx, "suf", turn.search_k))
                    if lp_suf is not None:
                        lp_suf_by_k[turn.search_k] = lp_suf
                        gap_val = lp_term_f - lp_suf
                        gap_by_turn_k[turn.search_k] = gap_val
                        gap_by_k[turn.search_k].append(gap_val)
                        suf_eligible += 1
                        if gap_val <= float(suf_thresh):
                            redundant_turns.append(turn)
                            k_star = min(k_star, turn.search_k - 1)

        # 2) Evaluate Necessity utilities across ALL regimes (winning, losing, all-wrong)
        for turn in traj.turns:
            gap_val = gap_by_turn_k.get(turn.search_k)
            if enable_necessity and (enable_k1 or turn.search_k >= 2):
                lp_loo = _mean_lp((t_idx, "loo", turn.search_k))
                if lp_loo is None:
                    continue
                u_term = lp_term_f - lp_loo
                u_nec = u_term
                # Intermediate action bridge strictly on winning trajs (already omitted in prepare for regime <= 0)
                if traj.regime == 1:
                    lp_br_f = _mean_lp((t_idx, "br_f", turn.search_k))
                    lp_br_a = _mean_lp((t_idx, "br_a", turn.search_k))
                    if lp_br_f is not None and lp_br_a is not None:
                        u_step = lp_br_f - lp_br_a
                        u_nec = max(u_step, u_term)

                    # Overdetermination-Free MSP de-masking strictly on winning trajs at k == k* < K
                    if od_free and enable_sufficiency and turn.search_k == k_star and k_star < traj.num_searches:
                        lp_after = lp_suf_by_k.get(k_star + 1)
                        lp_before = lp_base if k_star == 1 else lp_suf_by_k.get(k_star)
                        if lp_after is not None and lp_before is not None:
                            u_msp = lp_after - lp_before
                            if u_msp > u_nec:
                                od_u_lifts.append(u_msp - u_nec)
                                u_nec = u_msp
                            od_demasked_count += 1

                u_term_by_k[turn.search_k].append(u_term)
                u_nec_by_k[turn.search_k].append(u_nec)
                u_nec_by_regime[traj.regime].append(u_nec)
                raw_grouped[(traj.uid, turn.search_k, traj.regime)].append((turn, u_nec, gap_val))

    # Rao-Blackwell same-document pooling within each (uid, k, regime) subgroup
    grouped: dict[tuple[str, int, int], list[tuple[HindsightSearchTurn, float]]] = {}
    all_utils: list[float] = []
    step_utils: dict[int, list[float]] = defaultdict(list)
    same_doc_groups = 0
    contrast_groups = 0
    multi_item_groups = 0

    for key, items in raw_grouped.items():
        _, k, _ = key
        if dedup_doc_u and len(items) >= 2:
            doc_buckets = defaultdict(list)
            for idx_item, (turn, u_val, _) in enumerate(items):
                dkey = turn.obs_key if turn.obs_key else f"__unique_{idx_item}"
                doc_buckets[dkey].append(u_val)
            doc_means = {dk: float(np.mean(vs)) for dk, vs in doc_buckets.items()}
            pooled = []
            for idx_item, (turn, _, _) in enumerate(items):
                dkey = turn.obs_key if turn.obs_key else f"__unique_{idx_item}"
                u_eff = doc_means[dkey]
                pooled.append((turn, u_eff))
                all_utils.append(u_eff)
                step_utils[k].append(u_eff)
            grouped[key] = pooled
            multi_item_groups += 1
            if len(doc_buckets) == 1:
                same_doc_groups += 1
            else:
                contrast_groups += 1
        else:
            grouped[key] = [(turn, u_val) for turn, u_val, _ in items]
            if len(items) >= 2:
                multi_item_groups += 1
                contrast_groups += 1
            for _, u_val, _ in items:
                all_utils.append(u_val)
                step_utils[k].append(u_val)

    global_std = float(np.std(all_utils)) if len(all_utils) >= 2 else 1.0
    if not math.isfinite(global_std) or global_std <= GROUP_EPS:
        global_std = 1.0
    step_sigma: dict[int, float] = {}
    for k, vals in step_utils.items():
        sd = float(np.std(vals)) if len(vals) >= 2 else global_std
        step_sigma[k] = sd if (math.isfinite(sd) and sd > GROUP_EPS) else global_std

    # 1) Write Necessity zero-bias subgroup attribution per (uid, k, regime)
    i_nec_signed: list[float] = []
    i_nec_abs: list[float] = []
    i_nec_signed_by_regime: dict[int, list[float]] = defaultdict(list)
    i_nec_abs_by_k: dict[int, list[float]] = defaultdict(list)
    aw_adv_abs: list[float] = []
    active_groups = 0
    aw_active_groups = 0

    for (_, k, regime), items in grouped.items():
        if len(items) < 2:
            continue
        vals = np.array([u for _, u in items], dtype=np.float64)
        denom = global_std if scale_scope == "global" else step_sigma[k]
        z = np.clip((vals - vals.mean()) / (denom + GROUP_EPS), -float(clip_post), float(clip_post))
        mods_raw = float(beta_post) * z

        if regime == 0:
            # All-Wrong rescue: activate ONLY if at least one rollout retrieved real y* evidence!
            if (not all_wrong_rescue) or aw_adv is None or float(vals.max()) < float(aw_min_u):
                continue
            if float(np.ptp(vals)) <= GROUP_EPS:
                continue
            active_groups += 1
            aw_active_groups += 1
            for (turn, _), iv in zip(items, mods_raw, strict=True):
                i_nec_signed.append(float(iv))
                i_nec_signed_by_regime[0].append(float(iv))
                i_nec_abs.append(abs(float(iv)))
                i_nec_abs_by_k[k].append(abs(float(iv)))
                a_val = float(aw_lambda) * math.tanh(float(iv))
                aw_adv_abs.append(abs(a_val))
                for r in turn.search_rows:
                    aw_adv[r, turn.search_columns] = a_val
        else:
            active_groups += 1
            for (turn, _), iv in zip(items, mods_raw, strict=True):
                i_nec_signed.append(float(iv))
                i_nec_signed_by_regime[regime].append(float(iv))
                i_nec_abs.append(abs(float(iv)))
                i_nec_abs_by_k[k].append(abs(float(iv)))
                m_val = float(lambda_post) * math.tanh(float(iv))
                for r in turn.search_rows:
                    mod[r, turn.search_columns] = m_val

    # 2) Override post-sufficiency redundant searches (winning trajs only, Gap <= suf_thresh) with -lambda_post
    for turn in redundant_turns:
        for r in turn.search_rows:
            mod[r, turn.search_columns] = -float(lambda_post)

    def _mean(xs):
        return float(np.mean(xs)) if len(xs) else 0.0

    all_attempts = [c for xs in source_attempts.values() for c in xs]
    stats = {
        "hs_winning_multi_trajs": float(win_trajs),
        "hs_winning_multi_attempted": float(winning_multi_attempted),
        "hs_win_trajs": float(win_trajs),
        "hs_lose_trajs": float(lose_trajs),
        "hs_aw_trajs": float(aw_trajs),
        "hs_total_trajs": float(win_trajs + lose_trajs + aw_trajs),
        "hs_forward_rows": float(len(row_map)),
        "hs_u_term_k1_mean": _mean(u_term_by_k.get(1, [])),
        "hs_u_term_k2_mean": _mean(u_term_by_k.get(2, [])),
        "hs_u_term_k3_mean": _mean(u_term_by_k.get(3, [])),
        "hs_u_nec_k1_mean": _mean(u_nec_by_k.get(1, [])),
        "hs_u_nec_k2_mean": _mean(u_nec_by_k.get(2, [])),
        "hs_u_nec_k3_mean": _mean(u_nec_by_k.get(3, [])),
        "hs_u_nec_win_mean": _mean(u_nec_by_regime.get(1, [])),
        "hs_u_nec_lose_mean": _mean(u_nec_by_regime.get(-1, [])),
        "hs_u_nec_aw_mean": _mean(u_nec_by_regime.get(0, [])),
        "hs_gap_k2_mean": _mean(gap_by_k.get(2, [])),
        "hs_gap_k3_mean": _mean(gap_by_k.get(3, [])),
        "hs_suf_penalized_count": float(len(redundant_turns)),
        "hs_suf_penalized_ratio": len(redundant_turns) / max(suf_eligible, 1),
        "hs_od_demasked_count": float(od_demasked_count),
        "hs_od_demasked_ratio": od_demasked_count / max(win_trajs, 1),
        "hs_od_u_lift_mean": _mean(od_u_lifts),
        "hs_global_sigma": float(global_std) if all_utils else 0.0,
        "hs_i_nec_abs_mean": _mean(i_nec_abs),
        "hs_signed_i_nec_mean": _mean(i_nec_signed),
        "hs_signed_i_nec_win_mean": _mean(i_nec_signed_by_regime.get(1, [])),
        "hs_signed_i_nec_lose_mean": _mean(i_nec_signed_by_regime.get(-1, [])),
        "hs_signed_i_nec_aw_mean": _mean(i_nec_signed_by_regime.get(0, [])),
        "hs_i_nec_k1_abs_mean": _mean(i_nec_abs_by_k.get(1, [])),
        "hs_i_nec_k2_abs_mean": _mean(i_nec_abs_by_k.get(2, [])),
        "hs_i_nec_k3_abs_mean": _mean(i_nec_abs_by_k.get(3, [])),
        "hs_aw_active_groups": float(aw_active_groups),
        "hs_aw_adv_abs_mean": _mean(aw_adv_abs),
        "hs_active_group_ratio": active_groups / max(len(grouped), 1),
        "hs_dedup_same_doc_group_ratio": same_doc_groups / max(multi_item_groups, 1),
        "hs_dedup_contrast_group_ratio": contrast_groups / max(multi_item_groups, 1),
        "avg_turns": _mean(all_attempts),
    }
    stats.update({f"avg_turns/{src}": _mean(vals) for src, vals in source_attempts.items()})
    metrics_out = {f"post_readiness/{k}": v for k, v in stats.items()}
    if return_aw_adv:
        return mod, aw_adv, metrics_out
    return mod, metrics_out
