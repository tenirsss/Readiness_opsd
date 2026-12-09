#!/usr/bin/env python3
"""Offline diagnostic for Ex-Post Counterfactual Tool Attribution (U_k) vs stop-odds (dS_k).

Measures how strongly removing/masking retrieved documents o_k from step k drops the
conditional log-probability of downstream action spans (<search> query tokens and
<answer> content tokens) under both the trained policy (direct_frontier300) and the
frozen base model (Qwen2.5-3B-Instruct), and compares directly against legacy stop-odds dS_k.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import glob
import json
import math
from pathlib import Path
import random
import re
import time

import numpy as np


WORKSPACE = Path("/inspire/hdd/global_user/baibizhe-240108090031/chensiyao")
EVISD_ROOT = WORKSPACE / "EviSD"
EVAL_ROOT = WORKSPACE / "experiments/evisd_direct_3b/evaluation"
POST_EVAL_ROOT = WORKSPACE / "experiments/evisd_direct_3b/evaluation_direct_post"
DEFAULT_OUT_DIR = WORKSPACE / "experiments/evisd_direct_3b/validation"

DEFAULT_POLICY_MODEL = WORKSPACE / "experiments/evisd_native_eval/models/direct_frontier300"
DEFAULT_REF_MODEL = EVISD_ROOT / "models/Qwen/Qwen2.5-3B-Instruct"

SEARCH_TEMPLATE_NO_HIS = """
You are an expert agent tasked with answering the given question step-by-step.
Your question: {task_description}

Now it's your turn to respond for the current step.
You should first conduct reasoning process. This process MUST be enclosed within <think> </think> tags. 
After completing your reasoning, choose only one of the following actions (do not perform both):
(1) If you find you lack some knowledge, you can call a search engine to get more external information using format: <search> your query </search>.
(2) If you have enough knowledge to answer the question confidently, provide your final answer within <answer> </answer> tags, without detailed illustrations. For example, <answer>Beijing</answer>.
"""

SEARCH_TEMPLATE = """
You are an expert agent tasked with answering the given question step-by-step.
Your question: {task_description}

Prior to this step, you have already taken {step_count} step(s). Below is the interaction history where <search> </search> wrapped your past search queries and <documents> </documents> wrapped the corresponding search results returned by the external search engine. History:
{memory_context}

Now it's your turn to respond for the current step.
You should first conduct reasoning process. This process MUST be enclosed within <think> </think> tags. 
After completing your reasoning, choose only one of the following actions (do not perform both):
(1) If you find you lack some knowledge, you can call a search engine to get more external information using format: <search> your query </search>.
(2) If you have enough knowledge to answer the question confidently, provide your final answer within <answer> </answer> tags, without detailed illustrations. For example, <answer>Beijing</answer>.
"""

SEARCH_RE = re.compile(r"<search>(.*?)</search>", re.I | re.S)
ANSWER_RE = re.compile(r"<answer>(.*?)</answer>", re.I | re.S)
THINK_RE = re.compile(r"<think>(.*?)</think>", re.I | re.S)
DOC_TITLE_RE = re.compile(r'Doc\s+\d+:\s*"([^"]+)"')
DEFAULT_SHELL = "<think>\n\n</think>\n<"


def norm_text(s: str) -> str:
    s = s.lower()
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    return " ".join(s.split())


def contains_gold(text: str, golds: list[str]) -> bool:
    nt = norm_text(text)
    if not nt:
        return False
    for g in golds:
        ng = norm_text(str(g))
        if ng and ng in nt:
            return True
    return False


def extract_doc_titles(obs: str) -> list[str]:
    return [m.group(1).strip() for m in DOC_TITLE_RE.finditer(obs or "")]


def jaccard_words(a: str, b: str) -> float:
    sa = set(re.findall(r"[a-z0-9]+", a.lower()))
    sb = set(re.findall(r"[a-z0-9]+", b.lower()))
    return len(sa & sb) / len(sa | sb) if (sa and sb) else 0.0


def build_step_prompt(question: str, past_turns: list[dict], ablate_idx: int | None = None,
                      ablate_mode: str = "mask_obs") -> str:
    """Build exact SearchEnvironmentManager user prompt for a turn given prior turns."""
    lines = []
    step_num = 0
    for idx, t in enumerate(past_turns):
        if ablate_idx is not None and idx == ablate_idx and ablate_mode == "drop_step":
            continue
        step_num += 1
        act = t.get("action", "")
        obs = t.get("observation", "")
        if ablate_idx is not None and idx == ablate_idx and ablate_mode == "mask_obs":
            obs = "<documents></documents>"
        lines.append(f"Step {step_num}:{act} {obs}\n")
    if not lines:
        return SEARCH_TEMPLATE_NO_HIS.format(task_description=question)
    return SEARCH_TEMPLATE.format(
        task_description=question,
        memory_context="\n".join(lines),
        step_count=len(lines),
    )


def format_chat(tokenizer, user_text: str) -> str:
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": user_text}],
        tokenize=False,
        add_generation_prompt=True,
    )


def find_span_token_indices(tokenizer, resp_text: str, char_start: int, char_end: int) -> list[int]:
    enc = tokenizer(resp_text, add_special_tokens=False, return_offsets_mapping=True)
    idxs = []
    for i, (a, b) in enumerate(enc["offset_mapping"]):
        if a < char_end and b > char_start and a < b:
            idxs.append(i)
    return idxs


def extract_turn_spans(tokenizer, resp_text: str) -> dict[str, list[int]]:
    """Return token indices inside resp_text for search content, answer content, and think."""
    spans = {"search": [], "answer": [], "think": [], "action_content": []}
    sm = SEARCH_RE.search(resp_text)
    if sm:
        q = sm.group(1)
        lo = sm.start(1) + len(q) - len(q.lstrip())
        hi = sm.start(1) + len(q.rstrip())
        if lo < hi:
            spans["search"] = find_span_token_indices(tokenizer, resp_text, lo, hi)
    am = ANSWER_RE.search(resp_text)
    if am:
        a = am.group(1)
        lo = am.start(1) + len(a) - len(a.lstrip())
        hi = am.start(1) + len(a.rstrip())
        if lo < hi:
            spans["answer"] = find_span_token_indices(tokenizer, resp_text, lo, hi)
    tm = THINK_RE.search(resp_text)
    if tm:
        t = tm.group(1)
        lo = tm.start(1) + len(t) - len(t.lstrip())
        hi = tm.start(1) + len(t.rstrip())
        if lo < hi:
            spans["think"] = find_span_token_indices(tokenizer, resp_text, lo, hi)
    spans["action_content"] = sorted(set(spans["search"] + spans["answer"]))
    return spans


def load_curated_and_sampled_trajectories(seed: int = 42, per_bucket: int = 12) -> list[dict]:
    """Select showcase cases + stratified multi-turn trajectories across frontier300/post300/poe300."""
    sources = {
        "frontier300": EVAL_ROOT / "direct_frontier300",
        "post300": POST_EVAL_ROOT / "direct_post300",
        "poe300": EVAL_ROOT / "direct_frontier_poe300",
    }
    showcase_specs = [
        ("frontier300", "2wikimultihopqa", 36599, "ronnie_rocket_frontier_win"),
        ("poe300", "2wikimultihopqa", 36599, "ronnie_rocket_poe_poison"),
        ("frontier300", "bamboogle", 51603, "annabel_lee_frontier_win"),
        ("poe300", "bamboogle", 51603, "annabel_lee_poe_poison"),
        ("frontier300", "musique", 49195, "tim_dubois_frontier_dup_stop"),
        ("post300", "musique", 49195, "tim_dubois_post_3hop_win"),
        ("frontier300", "musique", 49207, "julias_house_frontier_stop"),
        ("post300", "musique", 49207, "julias_house_post_3hop_win"),
    ]
    showcase_lookup = {(m, ds, r): tag for m, ds, r, tag in showcase_specs}
    target_datasets = {"hotpotqa", "2wikimultihopqa", "musique", "nq"}

    selected = []
    seen_keys = set()
    buckets = defaultdict(list)

    for model_name, root in sources.items():
        for fn in sorted(glob.glob(str(root / "shard_*/predictions.jsonl"))):
            with open(fn) as f:
                for line in f:
                    r = json.loads(line)
                    ds = r["source"]
                    row_id = r["row"]
                    key = (model_name, ds, row_id)
                    if key in showcase_lookup:
                        rec = dict(r)
                        rec["model_source"] = model_name
                        rec["showcase_tag"] = showcase_lookup[key]
                        selected.append(rec)
                        seen_keys.add(key)
                        continue
                    if ds not in target_datasets:
                        continue
                    # Only trajectories with >=2 search turns + final answer turn (or >=2 turns total)
                    # so within-trajectory turn comparison is meaningful
                    if int(r["num_searches"]) < 2 or not r["has_valid_answer"]:
                        continue
                    if len(r["turns"]) < 3:
                        continue
                    # Keep frontier300 & poe300 & post300 balanced
                    buckets[(model_name, ds, int(bool(r["em"])))].append(r)

    rng = random.Random(seed)
    for (model_name, ds, em_val), pool in sorted(buckets.items()):
        # Sample evenly across buckets; for nq take slightly fewer per model so total ~240
        k = per_bucket if ds != "musique" else max(8, per_bucket - 4)
        if model_name == "post300" and ds != "musique":
            k = max(6, k // 2)
        picks = rng.sample(pool, min(k, len(pool)))
        for r in picks:
            key = (model_name, ds, r["row"])
            if key in seen_keys:
                continue
            seen_keys.add(key)
            rec = dict(r)
            rec["model_source"] = model_name
            rec["showcase_tag"] = None
            selected.append(rec)
    return selected


def annotate_turn_diagnostics(traj: dict) -> list[dict]:
    """Attach automatic ground-truth / text-level diagnostic labels to each search turn."""
    turns = traj["turns"]
    golds = traj["golden_answers"]
    seen_titles = set()
    seen_gold = False
    search_indices = [i for i, t in enumerate(turns) if t.get("searched") and t.get("observation")]
    out = []
    for pos, idx in enumerate(search_indices):
        t = turns[idx]
        obs = t.get("observation", "")
        query = t.get("query") or ""
        titles = extract_doc_titles(obs)
        doc1_title = titles[0] if titles else ""
        is_dup_doc1 = bool(doc1_title and doc1_title.lower() in seen_titles)
        novel_title_ratio = (
            sum(1 for x in titles if x.lower() not in seen_titles) / len(titles)
            if titles else 0.0
        )
        has_gold_now = contains_gold(obs, golds)
        new_gold_hit = bool(has_gold_now and not seen_gold)

        # Check if any newly retrieved doc title appears in a subsequent search query or answer
        new_titles = [x for x in titles if x.lower() not in seen_titles]
        downstream_queries = " ".join(
            (turns[j].get("query") or "") for j in range(idx + 1, len(turns)) if turns[j].get("searched")
        )
        downstream_ans = str(traj.get("pred_answer") or "")
        downstream_q_norm = norm_text(downstream_queries)
        downstream_a_norm = norm_text(downstream_ans)

        bridge_in_next_q = any(
            len(norm_text(nt)) >= 3 and norm_text(nt) in downstream_q_norm
            for nt in new_titles
        )
        title_or_ans_in_obs = bool(
            downstream_a_norm and len(downstream_a_norm) >= 2 and downstream_a_norm in norm_text(obs)
        )
        q_copy_jacc = jaccard_words(traj["question"], query)

        out.append({
            "turn_idx": idx,
            "search_k": pos + 1,  # 1-indexed search ordinal
            "query": query,
            "doc1_title": doc1_title,
            "all_titles": titles,
            "is_dup_doc1": is_dup_doc1,
            "novel_title_ratio": novel_title_ratio,
            "has_gold_now": has_gold_now,
            "new_gold_hit": new_gold_hit,
            "already_had_gold": seen_gold,
            "bridge_in_next_q": bridge_in_next_q,
            "pred_ans_in_obs": title_or_ans_in_obs,
            "q_copy_jacc": q_copy_jacc,
        })
        seen_titles.update(x.lower() for x in titles)
        seen_gold = seen_gold or has_gold_now
    return out


def compute_auc(pos_vals: list[float], neg_vals: list[float]) -> float:
    if not pos_vals or not neg_vals:
        return float("nan")
    wins = 0.0
    total = len(pos_vals) * len(neg_vals)
    for p in pos_vals:
        for n in neg_vals:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    return wins / total


def score_pairs_batch(model, tokenizer, pairs: list[tuple[str, str, dict[str, list[int]]]],
                      batch_size: int = 8, max_len: int = 4096) -> list[dict]:
    """Compute per-span log-prob sums/means for (prompt_text, response_text, spans)."""
    import torch

    device = next(model.parameters()).device
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

    # Pre-tokenize
    encoded = []
    for prompt_str, resp_str, spans in pairs:
        p_ids = tokenizer.encode(prompt_str, add_special_tokens=False)
        r_ids = tokenizer.encode(resp_str, add_special_tokens=False)
        # Left-truncate prompt if needed, preserving response intact
        if len(p_ids) + len(r_ids) > max_len:
            keep_p = max(1, max_len - len(r_ids))
            p_ids = p_ids[-keep_p:]
        encoded.append((p_ids, r_ids, spans))

    # Sort by total length for efficient padding
    order = sorted(range(len(encoded)), key=lambda i: len(encoded[i][0]) + len(encoded[i][1]))
    results = [None] * len(encoded)

    with torch.no_grad():
        for start in range(0, len(order), batch_size):
            chunk_idx = order[start:start + batch_size]
            seqs = [encoded[i][0] + encoded[i][1] for i in chunk_idx]
            width = max(len(s) for s in seqs)
            input_ids = torch.full((len(seqs), width), pad_id, dtype=torch.long, device=device)
            attn = torch.zeros((len(seqs), width), dtype=torch.long, device=device)
            for row, s in enumerate(seqs):
                input_ids[row, :len(s)] = torch.tensor(s, dtype=torch.long, device=device)
                attn[row, :len(s)] = 1

            with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
                hidden = model.model(input_ids=input_ids, attention_mask=attn, use_cache=False).last_hidden_state
                # Project ONLY the response token positions through lm_head (saves ~20x VRAM on 152k vocab!)
                for row, orig_i in enumerate(chunk_idx):
                    p_len = len(encoded[orig_i][0])
                    r_len = len(encoded[orig_i][1])
                    spans = encoded[orig_i][2]
                    if r_len <= 0:
                        results[orig_i] = {f"{k}_{s}": 0.0 if s != "n" else 0 for k in spans for s in ("sum", "mean", "n")}
                        continue
                    h_resp = hidden[row, p_len - 1:p_len - 1 + r_len, :]
                    logits_resp = model.lm_head(h_resp).float()
                    lp_resp = torch.log_softmax(logits_resp, dim=-1)
                    target_ids = input_ids[row, p_len:p_len + r_len]
                    resp_lps = lp_resp.gather(-1, target_ids.unsqueeze(-1)).squeeze(-1).cpu().numpy()
                    res = {}
                    for name, idxs in spans.items():
                        valid = [t for t in idxs if 0 <= t < len(resp_lps)]
                        if valid:
                            vals = resp_lps[valid]
                            res[f"{name}_sum"] = float(vals.sum())
                            res[f"{name}_mean"] = float(vals.mean())
                            res[f"{name}_n"] = len(valid)
                        else:
                            res[f"{name}_sum"] = 0.0
                            res[f"{name}_mean"] = 0.0
                            res[f"{name}_n"] = 0
                    results[orig_i] = res
            del hidden, input_ids, attn
    return results


def score_stop_odds_ref(model, tokenizer, trajs: list[dict], batch_size: int = 8, max_len: int = 4096) -> list[list[float]]:
    """Compute legacy post_readiness dS_k = S_k - S_{k-1} at each search boundary."""
    import torch

    device = next(model.parameters()).device
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

    shared = tokenizer.encode(DEFAULT_SHELL, add_special_tokens=False)
    s_tok = tokenizer.encode(DEFAULT_SHELL + "search>", add_special_tokens=False)[len(shared)]
    a_tok = tokenizer.encode(DEFAULT_SHELL + "answer>", add_special_tokens=False)[len(shared)]

    # Build boundary prompts for every state 0..K of each trajectory
    prompts = []
    traj_slices = []
    for traj in trajs:
        turns = traj["turns"]
        search_idxs = [i for i, t in enumerate(turns) if t.get("searched") and t.get("observation")]
        start_idx = len(prompts)
        # S_0 (before 1st search), S_1 (after 1st search), ..., S_K (after K-th search)
        for m in range(len(search_idxs) + 1):
            past = turns[:search_idxs[m - 1] + 1] if m > 0 else []
            p_str = format_chat(tokenizer, build_step_prompt(traj["question"], past)) + DEFAULT_SHELL
            prompts.append(p_str)
        traj_slices.append((start_idx, len(prompts)))

    encoded = [tokenizer.encode(p, add_special_tokens=False)[-max_len:] for p in prompts]
    order = sorted(range(len(encoded)), key=lambda i: len(encoded[i]))
    margins = [0.0] * len(encoded)

    with torch.no_grad():
        for start in range(0, len(order), batch_size):
            chunk = order[start:start + batch_size]
            seqs = [encoded[i] for i in chunk]
            width = max(len(s) for s in seqs)
            input_ids = torch.full((len(seqs), width), pad_id, dtype=torch.long, device=device)
            attn = torch.zeros((len(seqs), width), dtype=torch.long, device=device)
            last_pos = []
            for row, s in enumerate(seqs):
                input_ids[row, :len(s)] = torch.tensor(s, dtype=torch.long, device=device)
                attn[row, :len(s)] = 1
                last_pos.append(len(s) - 1)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
                hidden = model.model(input_ids=input_ids, attention_mask=attn, use_cache=False).last_hidden_state
                idx_row = torch.arange(len(chunk), device=device)
                idx_pos = torch.tensor(last_pos, dtype=torch.long, device=device)
                last_h = hidden[idx_row, idx_pos, :]
                last_logits = model.lm_head(last_h).float()
            for row, orig_i in enumerate(chunk):
                lg = last_logits[row]
                margins[orig_i] = float((lg[a_tok] - lg[s_tok]).item())
            del hidden, last_h, last_logits, input_ids, attn

    out = []
    for lo, hi in traj_slices:
        s_vals = margins[lo:hi]
        deltas = [s_vals[k] - s_vals[k - 1] for k in range(1, len(s_vals))]
        out.append(deltas)
    return out


def score_trajectories_counterfactual(model, tokenizer, trajs: list[dict], ablate_mode: str = "mask_obs",
                                      batch_size: int = 8) -> list[list[dict]]:
    """For every trajectory and search turn k, compute U_k on next-search, answer, all-action, and think."""
    # Gather all (prompt, resp, spans) jobs: full + ablated for each (traj, search_k, downstream_j)
    jobs = []
    # Map (traj_i, step_j, ablate_k_or_None) -> job_index
    job_map = {}

    # Precompute response spans for every turn
    all_spans = []
    for ti, traj in enumerate(trajs):
        t_spans = [extract_turn_spans(tokenizer, t.get("response", "")) for t in traj["turns"]]
        all_spans.append(t_spans)

        turns = traj["turns"]
        search_idxs = [i for i, t in enumerate(turns) if t.get("searched") and t.get("observation")]
        if not search_idxs:
            continue

        # Downstream steps are all j > min(search_idxs) that have either search or answer content
        downstream_js = [
            j for j in range(search_idxs[0] + 1, len(turns))
            if t_spans[j]["action_content"] or t_spans[j]["think"]
        ]
        # Full context jobs
        for j in downstream_js:
            key = (ti, j, None)
            if key not in job_map:
                p_str = format_chat(tokenizer, build_step_prompt(traj["question"], turns[:j]))
                job_map[key] = len(jobs)
                jobs.append((p_str, turns[j]["response"], t_spans[j]))

        # Ablated context jobs: for each search turn k_idx, ablate k_idx on every downstream j > k_idx
        for k_idx in search_idxs:
            for j in downstream_js:
                if j <= k_idx:
                    continue
                key = (ti, j, k_idx)
                if key not in job_map:
                    p_str = format_chat(
                        tokenizer,
                        build_step_prompt(traj["question"], turns[:j], ablate_idx=k_idx, ablate_mode=ablate_mode),
                    )
                    job_map[key] = len(jobs)
                    jobs.append((p_str, turns[j]["response"], t_spans[j]))

    print(f"  Scoring {len(jobs)} forward jobs (ablate_mode={ablate_mode})...", flush=True)
    t0 = time.time()
    job_results = score_pairs_batch(model, tokenizer, jobs, batch_size=batch_size)
    print(f"  Done in {time.time() - t0:.1f}s.", flush=True)

    # Aggregate U_k per trajectory & search turn
    traj_turn_scores = []
    for ti, traj in enumerate(trajs):
        turns = traj["turns"]
        t_spans = all_spans[ti]
        search_idxs = [i for i, t in enumerate(turns) if t.get("searched") and t.get("observation")]
        ans_idxs = [i for i, t in enumerate(turns) if t_spans[i]["answer"]]

        per_turn = []
        for pos, k_idx in enumerate(search_idxs):
            next_search_j = next((j for j in search_idxs if j > k_idx), None)
            final_ans_j = ans_idxs[-1] if ans_idxs and ans_idxs[-1] > k_idx else None

            def diff_field(j_list, field):
                s_diff, n_tok = 0.0, 0
                for j in j_list:
                    full_r = job_results[job_map[(ti, j, None)]]
                    abl_r = job_results[job_map[(ti, j, k_idx)]]
                    s_diff += full_r[f"{field}_sum"] - abl_r[f"{field}_sum"]
                    n_tok += full_r[f"{field}_n"]
                return s_diff, (s_diff / n_tok if n_tok > 0 else 0.0), n_tok

            all_down = [j for j in range(k_idx + 1, len(turns)) if (ti, j, k_idx) in job_map]
            all_sum, all_mean, all_n = diff_field(all_down, "action_content")
            think_sum, think_mean, _ = diff_field(all_down, "think")
            next_sum, next_mean, next_n = diff_field([next_search_j], "search") if next_search_j is not None and (ti, next_search_j, k_idx) in job_map else (0.0, 0.0, 0)
            ans_sum, ans_mean, ans_n = diff_field([final_ans_j], "answer") if final_ans_j is not None and (ti, final_ans_j, k_idx) in job_map else (0.0, 0.0, 0)

            per_turn.append({
                "u_all_sum": all_sum,
                "u_all_mean": all_mean,
                "u_all_n": all_n,
                "u_next_sum": next_sum,
                "u_next_mean": next_mean,
                "u_next_n": next_n,
                "u_ans_sum": ans_sum,
                "u_ans_mean": ans_mean,
                "u_ans_n": ans_n,
                "u_think_mean": think_mean,
            })
        traj_turn_scores.append(per_turn)
    return traj_turn_scores


def render_report(records: list[dict], report_path: Path) -> None:
    lines = ["# Offline Diagnostic Report: Ex-Post Counterfactual Tool Attribution ($U_k$) vs Stop-Odds ($\\Delta S_k$)\n"]
    lines.append(f"- Total analyzed trajectories: **{len(records)}**")
    total_turns = sum(len(r["turn_diagnostics"]) for r in records)
    lines.append(f"- Total analyzed search turns: **{total_turns}**\n")

    # 1. Showcase turn-by-turn comparison
    lines.append("## 1. Showcase Trajectories (Turn-by-Turn $U_k$ vs $\\Delta S_k$)\n")
    for r in records:
        if not r.get("showcase_tag"):
            continue
        lines.append(f"### `{r['showcase_tag']}` (`{r['model_source']}`, `{r['source']}`, EM={int(r['em'])})")
        lines.append(f"- **Q**: {r['question']} | **Gold**: `{r['golden_answers'][:2]}` | **Pred**: `{r['pred_answer']}`\n")
        lines.append("| k | Query (trunc) | Doc1 | Tags | $\\pi_\\theta$ `U_all` | $\\pi_\\theta$ `U_next` | $\\pi_\\theta$ `U_ans` | $\\pi_\\theta$ `U_drop` | `ref` `U_all` | legacy $\\Delta S_k$ |")
        lines.append("|---:|---|---|---|---:|---:|---:|---:|---:|---:|")
        for td in r["turn_diagnostics"]:
            tags = []
            if td["new_gold_hit"]: tags.append("GOLD_HIT")
            if td["bridge_in_next_q"]: tags.append("BRIDGE")
            if td["is_dup_doc1"]: tags.append("DUP_DOC")
            if td["already_had_gold"]: tags.append("POST_GOLD")
            tag_s = ",".join(tags) if tags else "-"
            pm = td["policy_mask_obs"]
            pd = td["policy_drop_step"]
            rm = td["ref_mask_obs"]
            lines.append(
                f"| {td['search_k']} | `{td['query'][:42]}` | `{td['doc1_title'][:24]}` | `{tag_s}` | "
                f"{pm['u_all_sum']:+.2f} ({pm['u_all_mean']:+.2f}) | {pm['u_next_sum']:+.2f} | {pm['u_ans_sum']:+.2f} | "
                f"{pd['u_all_sum']:+.2f} | {rm['u_all_sum']:+.2f} | {td['ref_delta_s']:+.2f} |"
            )
        lines.append("")

    # 2. Aggregate AUC comparisons across all turns!
    lines.append("## 2. Signal Quality AUC: Counterfactual $U_k$ vs Legacy Stop-Odds $\\Delta S_k$\n")
    all_turns = []
    for r in records:
        for td in r["turn_diagnostics"]:
            item = dict(td)
            item["source"] = r["source"]
            item["em"] = int(bool(r["em"]))
            item["model_source"] = r["model_source"]
            all_turns.append(item)

    metrics_extractors = [
        ("policy_U_all_sum (mask_obs)", lambda x: x["policy_mask_obs"]["u_all_sum"]),
        ("policy_U_all_mean (mask_obs)", lambda x: x["policy_mask_obs"]["u_all_mean"]),
        ("policy_U_next_sum (mask_obs)", lambda x: x["policy_mask_obs"]["u_next_sum"]),
        ("policy_U_ans_sum (mask_obs)", lambda x: x["policy_mask_obs"]["u_ans_sum"]),
        ("policy_U_think_mean (mask_obs)", lambda x: x["policy_mask_obs"]["u_think_mean"]),
        ("policy_U_all_sum (drop_step)", lambda x: x["policy_drop_step"]["u_all_sum"]),
        ("ref_U_all_sum (mask_obs)", lambda x: x["ref_mask_obs"]["u_all_sum"]),
        ("legacy_stop_odds_dS_k", lambda x: x["ref_delta_s"]),
    ]

    # Define diagnostic binary tasks
    tasks = [
        (
            "Task A: Useful (new_gold_hit OR bridge) vs Redundant (dup_doc1) [k>=2]",
            [x for x in all_turns if x["search_k"] >= 2 and (x["new_gold_hit"] or x["bridge_in_next_q"]) and not x["is_dup_doc1"]],
            [x for x in all_turns if x["search_k"] >= 2 and x["is_dup_doc1"]],
        ),
        (
            "Task B: Multi-hop Turn-1 Bridge Hit (bridge_in_next_q) vs Miss [k=1, multihop]",
            [x for x in all_turns if x["search_k"] == 1 and x["source"] != "nq" and x["bridge_in_next_q"]],
            [x for x in all_turns if x["search_k"] == 1 and x["source"] != "nq" and not x["bridge_in_next_q"] and not x["new_gold_hit"]],
        ),
        (
            "Task C: New Gold Answer Hit vs Miss [k>=2, all domains]",
            [x for x in all_turns if x["search_k"] >= 2 and x["new_gold_hit"]],
            [x for x in all_turns if x["search_k"] >= 2 and not x["new_gold_hit"] and not x["bridge_in_next_q"]],
        ),
        (
            "Task D: NQ Useful Hit (new_gold_hit) vs Redundant/Miss [all k, NQ]",
            [x for x in all_turns if x["source"] == "nq" and x["new_gold_hit"]],
            [x for x in all_turns if x["source"] == "nq" and not x["new_gold_hit"]],
        ),
        (
            "Task E: Decomposed Query (Jacc<0.8) vs Verbatim Copy (Jacc>=0.8) [k=1, multihop, EM=1]",
            [x for x in all_turns if x["search_k"] == 1 and x["source"] != "nq" and x["em"] == 1 and x["q_copy_jacc"] < 0.8],
            [x for x in all_turns if x["search_k"] == 1 and x["source"] != "nq" and x["em"] == 1 and x["q_copy_jacc"] >= 0.8],
        ),
    ]

    for title, pos, neg in tasks:
        lines.append(f"### {title} (n_pos={len(pos)}, n_neg={len(neg)})")
        lines.append("| Signal | AUC | Pos Mean | Neg Mean | Pos Median | Neg Median |")
        lines.append("|---|---:|---:|---:|---:|---:|")
        for mname, fn in metrics_extractors:
            pv = [fn(x) for x in pos]
            nv = [fn(x) for x in neg]
            auc = compute_auc(pv, nv)
            pm = np.mean(pv) if pv else float("nan")
            nm = np.mean(nv) if nv else float("nan")
            pmed = np.median(pv) if pv else float("nan")
            nmed = np.median(nv) if nv else float("nan")
            lines.append(f"| `{mname}` | **{auc:.3f}** | {pm:+.3f} | {nm:+.3f} | {pmed:+.3f} | {nmed:+.3f} |")
        lines.append("")

    # 3. Within-trajectory pairwise hit vs miss accuracy!
    lines.append("## 3. Within-Trajectory Credit Ordering (Same Trajectory: Useful Turn vs Duplicate/Miss Turn)\n")
    lines.append("| Signal | EM=1 Useful>Dup Acc (n) | EM=1 Useful>Miss Acc (n) | EM=0 Bridge>Miss Acc (n) |")
    lines.append("|---|---:|---:|---:|")
    for mname, fn in metrics_extractors:
        c1, n1, c2, n2, c3, n3 = 0.0, 0, 0.0, 0, 0.0, 0
        for r in records:
            tds = r["turn_diagnostics"]
            em = int(bool(r["em"]))
            useful = [x for x in tds if (x["new_gold_hit"] or x["bridge_in_next_q"]) and not x["is_dup_doc1"]]
            dups = [x for x in tds if x["is_dup_doc1"]]
            misses = [x for x in tds if not x["new_gold_hit"] and not x["bridge_in_next_q"] and not x["has_gold_now"]]
            if em == 1:
                for u in useful:
                    for d in dups:
                        n1 += 1
                        if fn(u) > fn(d): c1 += 1
                        elif fn(u) == fn(d): c1 += 0.5
                    for m in misses:
                        n2 += 1
                        if fn(u) > fn(m): c2 += 1
                        elif fn(u) == fn(m): c2 += 0.5
            else:
                bridges = [x for x in tds if x["bridge_in_next_q"]]
                for b in bridges:
                    for m in misses:
                        n3 += 1
                        if fn(b) > fn(m): c3 += 1
                        elif fn(b) == fn(m): c3 += 0.5
        a1 = f"{100*c1/n1:.1f}% ({n1})" if n1 else "-"
        a2 = f"{100*c2/n2:.1f}% ({n2})" if n2 else "-"
        a3 = f"{100*c3/n3:.1f}% ({n3})" if n3 else "-"
        lines.append(f"| `{mname}` | **{a1}** | **{a2}** | **{a3}** |")
    lines.append("")

    # 4. Failed trajectories (EM=0): Type A (poison/ans-causing) vs Type B (good bridge, bad hop 2)
    lines.append("## 4. Failed Trajectories (`EM=0`, multi-hop): Separating Turn-1 Good Bridge vs Turn-1 Poison/Miss\n")
    em0_t1 = [x for x in all_turns if x["em"] == 0 and x["search_k"] == 1 and x["source"] != "nq"]
    good_bridge_em0 = [x for x in em0_t1 if x["bridge_in_next_q"] and not x["pred_ans_in_obs"]]
    poison_ans_em0 = [x for x in em0_t1 if x["pred_ans_in_obs"]]
    pure_miss_em0 = [x for x in em0_t1 if not x["bridge_in_next_q"] and not x["pred_ans_in_obs"]]
    lines.append(f"- Multi-hop `EM=0` Turn-1 counts: total={len(em0_t1)} | good_bridge_only={len(good_bridge_em0)} | pred_ans_in_obs(poison)={len(poison_ans_em0)} | pure_miss={len(pure_miss_em0)}\n")
    lines.append("| Bucket (`EM=0`, k=1) | n | `U_next_sum` mean | `U_ans_sum` mean | `U_all_sum` mean | `U_ans / (|U_next|+|U_ans|+eps)` |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for bname, blist in [("good_bridge_only", good_bridge_em0), ("pred_ans_in_obs (poison)", poison_ans_em0), ("pure_miss", pure_miss_em0)]:
        if not blist:
            lines.append(f"| {bname} | 0 | - | - | - | - |")
            continue
        un = np.mean([x["policy_mask_obs"]["u_next_sum"] for x in blist])
        ua = np.mean([x["policy_mask_obs"]["u_ans_sum"] for x in blist])
        ul = np.mean([x["policy_mask_obs"]["u_all_sum"] for x in blist])
        ratio = np.mean([
            x["policy_mask_obs"]["u_ans_sum"] / (abs(x["policy_mask_obs"]["u_next_sum"]) + abs(x["policy_mask_obs"]["u_ans_sum"]) + 1e-4)
            for x in blist
        ])
        lines.append(f"| {bname} | {len(blist)} | {un:+.3f} | {ua:+.3f} | {ul:+.3f} | {ratio:+.3f} |")

    report_path.write_text("\n".join(lines) + "\n")
    print(f"Wrote report to {report_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--policy-model", type=Path, default=DEFAULT_POLICY_MODEL)
    parser.add_argument("--ref-model", type=Path, default=DEFAULT_REF_MODEL)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--per-bucket", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    trajs = load_curated_and_sampled_trajectories(seed=args.seed, per_bucket=args.per_bucket)
    print(f"Selected {len(trajs)} trajectories.")
    by_src = defaultdict(int)
    for t in trajs:
        by_src[(t["model_source"], t["source"])] += 1
    for k, v in sorted(by_src.items()):
        print(f"  {k}: {v}")

    turn_diags_all = [annotate_turn_diagnostics(t) for t in trajs]
    print(f"Total annotated search turns: {sum(len(x) for x in turn_diags_all)}")
    if args.dry_run:
        for t, tds in zip(trajs, turn_diags_all):
            if t.get("showcase_tag"):
                print(f"  [showcase] {t['showcase_tag']}: {len(tds)} searches, doc1s={[d['doc1_title'] for d in tds]}")
        return

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Running on device={device}", flush=True)

    # 1. Policy model (direct_frontier300)
    print(f"\n[1/2] Loading policy model: {args.policy_model}", flush=True)
    tok = AutoTokenizer.from_pretrained(str(args.policy_model), trust_remote_code=True)
    policy = AutoModelForCausalLM.from_pretrained(
        str(args.policy_model), torch_dtype=torch.bfloat16, trust_remote_code=True
    ).to(device).eval()

    pol_mask = score_trajectories_counterfactual(policy, tok, trajs, ablate_mode="mask_obs", batch_size=args.batch_size)
    pol_drop = score_trajectories_counterfactual(policy, tok, trajs, ablate_mode="drop_step", batch_size=args.batch_size)
    del policy
    torch.cuda.empty_cache()

    # 2. Frozen base ref model (Qwen2.5-3B-Instruct): both counterfactual U_k and legacy stop-odds dS_k
    print(f"\n[2/2] Loading ref model: {args.ref_model}", flush=True)
    ref_tok = AutoTokenizer.from_pretrained(str(args.ref_model), trust_remote_code=True)
    ref = AutoModelForCausalLM.from_pretrained(
        str(args.ref_model), torch_dtype=torch.bfloat16, trust_remote_code=True
    ).to(device).eval()

    ref_mask = score_trajectories_counterfactual(ref, ref_tok, trajs, ablate_mode="mask_obs", batch_size=args.batch_size)
    ref_ds = score_stop_odds_ref(ref, ref_tok, trajs, batch_size=args.batch_size)
    del ref
    torch.cuda.empty_cache()

    # Merge and save
    out_records = []
    for t, tds, pm, pd, rm, ds_list in zip(trajs, turn_diags_all, pol_mask, pol_drop, ref_mask, ref_ds, strict=True):
        merged_tds = []
        for td, pm_i, pd_i, rm_i, ds_i in zip(tds, pm, pd, rm, ds_list, strict=True):
            item = dict(td)
            item["policy_mask_obs"] = pm_i
            item["policy_drop_step"] = pd_i
            item["ref_mask_obs"] = rm_i
            item["ref_delta_s"] = ds_i
            merged_tds.append(item)
        out_records.append({
            "model_source": t["model_source"],
            "source": t["source"],
            "row": t["row"],
            "showcase_tag": t.get("showcase_tag"),
            "question": t["question"],
            "golden_answers": t["golden_answers"],
            "pred_answer": t["pred_answer"],
            "em": t["em"],
            "num_searches": t["num_searches"],
            "turn_diagnostics": merged_tds,
        })

    jsonl_path = args.out_dir / "counterfactual_attr_diag.jsonl"
    with open(jsonl_path, "w") as f:
        for r in out_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"Wrote raw diagnostics to {jsonl_path}")

    report_path = args.out_dir / "counterfactual_attr_report.md"
    render_report(out_records, report_path)


if __name__ == "__main__":
    main()
