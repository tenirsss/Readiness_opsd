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
)

HINDSIGHT_NS_MODE = "hindsight_ns"
HINDSIGHT_NEC_MODES = frozenset({"dual_max", "loo_only"})
ANSWER_SPAN = re.compile(r"<answer>.*?</answer>", re.I | re.S)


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
    # Zero-document baseline prompt h_1 + shell (populated when od_free=True, enable_k1=True, enable_sufficiency=True)
    base_prompt_ids: list[int] | None = None


def _ablate_ith_observation(prompt_text: str, obs_idx: int) -> str | None:
    """Replace the `obs_idx`-th (0-based) <documents>...</documents> block with empty tags."""
    matches = list(OBSERVATION.finditer(prompt_text))
    if obs_idx < 0 or obs_idx >= len(matches):
        return None
    target = matches[obs_idx]
    tag = target.group(1)
    if not target.group(2).strip():
        return None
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
) -> tuple[list[HindsightTrajectory], dict[str, list[int]], int]:
    """Extract winning multi-search (A_i > 0, K >= 2) trajectories with valid terminal <answer>."""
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
                search_entries.append((step, list(copies), columns, obs_key))
            elif ANSWER_SPAN.search(text):
                ans_row = i

        source_attempts[source].append(traj_attempts)

        # Pre-filter strictly to winning (A_i > 0) multi-search (K >= 2) trajectories
        if not all_searches_valid or len(search_entries) < 2 or ans_row is None:
            continue
        first_search_row = search_entries[0][1][0]
        first_search_col = search_entries[0][2][0]
        adv_val = float(adv_cpu[first_search_row, first_search_col].item())
        if not (math.isfinite(adv_val) and adv_val > GROUP_EPS):
            continue
        winning_multi_attempted += 1

        # Verify terminal answer span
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

        # Decode terminal prompt h_T and verify 1-to-1 observation count == K
        term_p_ids = input_ids[ans_row, :prompt_width][prompt_mask[ans_row]]
        if len(term_p_ids) == 0:
            continue
        term_prompt_text = tokenizer.decode(term_p_ids.tolist(), skip_special_tokens=False)
        obs_matches = list(OBSERVATION.finditer(term_prompt_text))
        num_k = len(search_entries)
        if len(obs_matches) != num_k:
            continue

        terminal_factual_ids = _encode_prompt_with_shell(tokenizer, term_prompt_text, prompt_width)
        if terminal_factual_ids is None:
            continue

        base_prompt_ids = None
        if od_free and enable_necessity and enable_k1 and enable_sufficiency:
            p1_row = search_entries[0][1][0]
            p1_ids = input_ids[p1_row, :prompt_width][prompt_mask[p1_row]]
            if len(p1_ids) > 0:
                p1_text = tokenizer.decode(p1_ids.tolist(), skip_special_tokens=False)
                base_prompt_ids = _encode_prompt_with_shell(tokenizer, p1_text, prompt_width)

        turns: list[HindsightSearchTurn] = []
        traj_ok = True
        for idx_k, (step, copies, columns, obs_key) in enumerate(search_entries):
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

            suffix_ids = None
            if enable_sufficiency and search_k >= 2:
                row_k = copies[0]
                pk_ids = input_ids[row_k, :prompt_width][prompt_mask[row_k]]
                if len(pk_ids) > 0:
                    pk_text = tokenizer.decode(pk_ids.tolist(), skip_special_tokens=False)
                    suffix_ids = _encode_prompt_with_shell(tokenizer, pk_text, prompt_width)

            bridge_f_ids = None
            bridge_a_ids = None
            bridge_act_ids = None
            # Only need explicit 1-step bridge scoring for intermediate 2 <= k < K
            # (for k == K, U_step == U_term identically!)
            if need_nec and nec_mode == "dual_max" and 2 <= search_k < num_k:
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
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute bounded hindsight modulation tensor in [-lambda_post, +lambda_post]."""
    shape = batch.batch["response_mask"].shape
    mod = torch.zeros(shape, dtype=torch.float32)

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

    # Group winning multi-search turns by (uid, search_k) for zero-bias subgroup centering
    raw_grouped: dict[tuple[str, int], list[tuple[HindsightSearchTurn, float, float | None]]] = defaultdict(list)
    u_term_by_k: dict[int, list[float]] = defaultdict(list)
    u_nec_by_k: dict[int, list[float]] = defaultdict(list)
    gap_by_k: dict[int, list[float]] = defaultdict(list)
    redundant_turns: list[HindsightSearchTurn] = []
    suf_eligible = 0
    od_demasked_count = 0
    od_u_lifts: list[float] = []

    for t_idx, traj in enumerate(trajs):
        lp_term_f = _mean_lp((t_idx, "term_f", 0))
        if lp_term_f is None:
            continue
        lp_base = _mean_lp((t_idx, "base", 0))

        # 1) Evaluate Sufficiency gaps for k >= 2 first to identify minimal sufficient prefix k*
        lp_suf_by_k: dict[int, float] = {}
        gap_by_turn_k: dict[int, float] = {}
        k_star = traj.num_searches
        if enable_sufficiency:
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

        # 2) Evaluate Necessity utilities, de-masking symmetric overdetermination at k == k* < K
        for turn in traj.turns:
            gap_val = gap_by_turn_k.get(turn.search_k)
            if enable_necessity and (enable_k1 or turn.search_k >= 2):
                lp_loo = _mean_lp((t_idx, "loo", turn.search_k))
                if lp_loo is None:
                    continue
                u_term = lp_term_f - lp_loo
                u_nec = u_term
                # Intermediate bridge max for 2 <= k < K
                lp_br_f = _mean_lp((t_idx, "br_f", turn.search_k))
                lp_br_a = _mean_lp((t_idx, "br_a", turn.search_k))
                if lp_br_f is not None and lp_br_a is not None:
                    u_step = lp_br_f - lp_br_a
                    u_nec = max(u_step, u_term)

                # Overdetermination-Free Minimal-Sufficient-Prefix Necessity at k == k* < K:
                # When suffix o_{k*+1..K} is redundant (Gap[k*+1] <= suf_thresh), redundant
                # docs in h_T mask o_{k*}'s true LOO contribution. Evaluating LOO on the
                # minimal sufficient prefix h_{k*+1} = (q, o_1..o_{k*}) gives exact marginal
                # answer gain l(a* | h_{k*+1}) - l(a* | h_{k*}).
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
                raw_grouped[(traj.uid, turn.search_k)].append((turn, u_nec, gap_val))

    # Rao-Blackwell same-document pooling within each (uid, k) winning subgroup
    grouped: dict[tuple[str, int], list[tuple[HindsightSearchTurn, float]]] = {}
    all_utils: list[float] = []
    step_utils: dict[int, list[float]] = defaultdict(list)
    same_doc_groups = 0
    contrast_groups = 0
    multi_item_groups = 0

    for key, items in raw_grouped.items():
        _, k = key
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

    # 1) Write Necessity zero-bias subgroup attribution
    i_nec_signed: list[float] = []
    i_nec_abs: list[float] = []
    i_nec_abs_by_k: dict[int, list[float]] = defaultdict(list)
    active_groups = 0
    for (_, k), items in grouped.items():
        if len(items) < 2:
            continue
        active_groups += 1
        vals = np.array([u for _, u in items], dtype=np.float64)
        denom = global_std if scale_scope == "global" else step_sigma[k]
        z = np.clip((vals - vals.mean()) / (denom + GROUP_EPS), -float(clip_post), float(clip_post))
        mods_raw = float(beta_post) * z
        for (turn, _), iv in zip(items, mods_raw, strict=True):
            i_nec_signed.append(float(iv))
            i_nec_abs.append(abs(float(iv)))
            i_nec_abs_by_k[k].append(abs(float(iv)))
            m_val = float(lambda_post) * math.tanh(float(iv))
            for r in turn.search_rows:
                mod[r, turn.search_columns] = m_val

    # 2) Override post-sufficiency redundant searches (Gap <= suf_thresh) with -lambda_post (s = -1.0)
    for turn in redundant_turns:
        for r in turn.search_rows:
            mod[r, turn.search_columns] = -float(lambda_post)

    def _mean(xs):
        return float(np.mean(xs)) if len(xs) else 0.0

    all_attempts = [c for xs in source_attempts.values() for c in xs]
    stats = {
        "hs_winning_multi_trajs": float(len(trajs)),
        "hs_winning_multi_attempted": float(winning_multi_attempted),
        "hs_forward_rows": float(len(row_map)),
        "hs_u_term_k1_mean": _mean(u_term_by_k.get(1, [])),
        "hs_u_term_k2_mean": _mean(u_term_by_k.get(2, [])),
        "hs_u_term_k3_mean": _mean(u_term_by_k.get(3, [])),
        "hs_u_nec_k1_mean": _mean(u_nec_by_k.get(1, [])),
        "hs_u_nec_k2_mean": _mean(u_nec_by_k.get(2, [])),
        "hs_u_nec_k3_mean": _mean(u_nec_by_k.get(3, [])),
        "hs_gap_k2_mean": _mean(gap_by_k.get(2, [])),
        "hs_gap_k3_mean": _mean(gap_by_k.get(3, [])),
        "hs_suf_penalized_count": float(len(redundant_turns)),
        "hs_suf_penalized_ratio": len(redundant_turns) / max(suf_eligible, 1),
        "hs_od_demasked_count": float(od_demasked_count),
        "hs_od_demasked_ratio": od_demasked_count / max(len(trajs), 1),
        "hs_od_u_lift_mean": _mean(od_u_lifts),
        "hs_global_sigma": float(global_std) if all_utils else 0.0,
        "hs_i_nec_abs_mean": _mean(i_nec_abs),
        "hs_signed_i_nec_mean": _mean(i_nec_signed),
        "hs_i_nec_k1_abs_mean": _mean(i_nec_abs_by_k.get(1, [])),
        "hs_i_nec_k2_abs_mean": _mean(i_nec_abs_by_k.get(2, [])),
        "hs_i_nec_k3_abs_mean": _mean(i_nec_abs_by_k.get(3, [])),
        "hs_active_group_ratio": active_groups / max(len(grouped), 1),
        "hs_dedup_same_doc_group_ratio": same_doc_groups / max(multi_item_groups, 1),
        "hs_dedup_contrast_group_ratio": contrast_groups / max(multi_item_groups, 1),
        "avg_turns": _mean(all_attempts),
    }
    stats.update({f"avg_turns/{src}": _mean(vals) for src, vals in source_attempts.items()})
    return mod, {f"post_readiness/{k}": v for k, v in stats.items()}
