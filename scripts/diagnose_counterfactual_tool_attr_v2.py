#!/usr/bin/env python3
"""Offline diagnostic v2 for Ex-Post Counterfactual Tool Attribution (U_k) vs Stop-Odds (dS_k).

Fixes the two issues uncovered in v1:
  1. Causal d-separation by teacher-forced <think> text: adds `U_direct_act`, which scores
     downstream `<search>...</search>` and `<answer>...</answer>` directly after an empty
     shell `<think>\\n\\n</think>\\n`, breaking d-separation completely.
  2. Missing <think> tags on frontier300 Turn>=2: adds tag-agnostic `U_full_resp`, which
     scores the entire downstream response (reasoning + action) from token 0 with no tag
     regex dependency (and reuses `old_log_probs` directly during RL training).
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import glob
import json
import os
from pathlib import Path
import random
import re
import time

import numpy as np


EVISD_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = Path(os.environ.get("EVISD_WORKSPACE", str(EVISD_ROOT.parent)))
EVAL_ROOT = Path(os.environ.get("EVISD_EVAL_ROOT", str(WORKSPACE / "experiments/evisd_direct_3b/evaluation")))
POST_EVAL_ROOT = Path(os.environ.get("EVISD_POST_EVAL_ROOT", str(WORKSPACE / "experiments/evisd_direct_3b/evaluation_direct_post")))
DEFAULT_OUT_DIR = Path(os.environ.get("EVISD_DIAG_OUT_DIR", str(EVISD_ROOT / "outputs/direct_3b/validation")))

DEFAULT_POLICY_MODEL = Path(os.environ.get("EVISD_POLICY_MODEL", str(WORKSPACE / "experiments/evisd_native_eval/models/direct_frontier300")))
DEFAULT_REF_MODEL = Path(os.environ.get("EVISD_REF_MODEL", str(EVISD_ROOT / "models/Qwen/Qwen2.5-3B-Instruct")))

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
DOC_TITLE_RE = re.compile(r'Doc\s+\d+:\s*"([^"]+)"')
DEFAULT_SHELL = "<think>\n\n</think>\n<"
EMPTY_THINK_PREFIX = "<think>\n\n</think>\n"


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


def extract_direct_action_str(resp_text: str) -> tuple[str | None, str | None, str | None]:
    """Return (action_type, full_tag_str, inner_content) for a turn response."""
    sm = SEARCH_RE.search(resp_text)
    if sm and sm.group(1).strip():
        return "search", sm.group(0), sm.group(1).strip()
    am = ANSWER_RE.search(resp_text)
    if am and am.group(1).strip():
        return "answer", am.group(0), am.group(1).strip()
    return None, None, None


def find_span_token_indices(tokenizer, text: str, char_start: int, char_end: int) -> list[int]:
    enc = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    return [i for i, (a, b) in enumerate(enc["offset_mapping"]) if a < char_end and b > char_start and a < b]


def load_curated_and_sampled_trajectories(seed: int = 42, per_bucket: int = 12) -> list[dict]:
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
                    if int(r["num_searches"]) < 2 or not r["has_valid_answer"] or len(r["turns"]) < 3:
                        continue
                    buckets[(model_name, ds, int(bool(r["em"])))].append(r)

    rng = random.Random(seed)
    for (model_name, ds, em_val), pool in sorted(buckets.items()):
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
        pred_ans_in_obs = bool(
            downstream_a_norm and len(downstream_a_norm) >= 2 and downstream_a_norm in norm_text(obs)
        )
        q_copy_jacc = jaccard_words(traj["question"], query)

        out.append({
            "turn_idx": idx,
            "search_k": pos + 1,
            "query": query,
            "doc1_title": doc1_title,
            "all_titles": titles,
            "is_dup_doc1": is_dup_doc1,
            "novel_title_ratio": novel_title_ratio,
            "has_gold_now": has_gold_now,
            "new_gold_hit": new_gold_hit,
            "already_had_gold": seen_gold,
            "bridge_in_next_q": bridge_in_next_q,
            "pred_ans_in_obs": pred_ans_in_obs,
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


def score_pairs_batch(model, tokenizer, pairs: list[tuple[str, str, list[int] | None]],
                      batch_size: int = 4, max_len: int = 4096) -> list[tuple[float, float, int]]:
    """Compute (sum_lp, mean_lp, n_tok) over target token indices (or all response tokens if None).

    Projects ONLY the scored response token positions through `lm_head` to keep VRAM tiny (~10GB).
    """
    import torch

    device = next(model.parameters()).device
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

    encoded = []
    for prompt_str, resp_str, target_idxs in pairs:
        p_ids = tokenizer.encode(prompt_str, add_special_tokens=False)
        r_ids = tokenizer.encode(resp_str, add_special_tokens=False)
        if len(p_ids) + len(r_ids) > max_len:
            keep_p = max(1, max_len - len(r_ids))
            p_ids = p_ids[-keep_p:]
        encoded.append((p_ids, r_ids, target_idxs))

    order = sorted(range(len(encoded)), key=lambda i: len(encoded[i][0]) + len(encoded[i][1]))
    results: list[tuple[float, float, int]] = [(0.0, 0.0, 0)] * len(encoded)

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
                for row, orig_i in enumerate(chunk_idx):
                    p_len = len(encoded[orig_i][0])
                    r_len = len(encoded[orig_i][1])
                    t_idxs = encoded[orig_i][2]
                    if r_len <= 0:
                        continue
                    valid = list(range(r_len)) if t_idxs is None else [t for t in t_idxs if 0 <= t < r_len]
                    if not valid:
                        continue
                    pos_t = torch.tensor([p_len - 1 + t for t in valid], dtype=torch.long, device=device)
                    tgt_t = torch.tensor([p_len + t for t in valid], dtype=torch.long, device=device)
                    h_sel = hidden[row, pos_t, :]
                    logits_sel = model.lm_head(h_sel).float()
                    lp_sel = torch.log_softmax(logits_sel, dim=-1)
                    target_ids = input_ids[row, tgt_t]
                    vals = lp_sel.gather(-1, target_ids.unsqueeze(-1)).squeeze(-1).cpu().numpy()
                    results[orig_i] = (float(vals.sum()), float(vals.mean()), len(valid))
            del hidden, input_ids, attn
    return results


def score_stop_odds_ref(model, tokenizer, trajs: list[dict], batch_size: int = 4, max_len: int = 4096) -> list[list[float]]:
    import torch

    device = next(model.parameters()).device
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

    shared = tokenizer.encode(DEFAULT_SHELL, add_special_tokens=False)
    s_tok = tokenizer.encode(DEFAULT_SHELL + "search>", add_special_tokens=False)[len(shared)]
    a_tok = tokenizer.encode(DEFAULT_SHELL + "answer>", add_special_tokens=False)[len(shared)]

    prompts = []
    traj_slices = []
    for traj in trajs:
        turns = traj["turns"]
        search_idxs = [i for i, t in enumerate(turns) if t.get("searched") and t.get("observation")]
        start_idx = len(prompts)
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
        out.append([s_vals[k] - s_vals[k - 1] for k in range(1, len(s_vals))])
    return out


def score_full_response_counterfactual(model, tokenizer, trajs: list[dict], ablate_mode: str = "mask_obs",
                                       batch_size: int = 4) -> list[list[dict]]:
    """Formulation 1 (U_full_resp): score ENTIRE downstream response (reasoning + action) from token 0."""
    jobs = []
    job_map = {}

    for ti, traj in enumerate(trajs):
        turns = traj["turns"]
        search_idxs = [i for i, t in enumerate(turns) if t.get("searched") and t.get("observation")]
        if not search_idxs:
            continue
        downstream_js = [j for j in range(search_idxs[0] + 1, len(turns)) if (turns[j].get("response") or "").strip()]
        for j in downstream_js:
            key = (ti, j, None)
            if key not in job_map:
                p_str = format_chat(tokenizer, build_step_prompt(traj["question"], turns[:j]))
                job_map[key] = len(jobs)
                jobs.append((p_str, turns[j]["response"], None))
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
                    jobs.append((p_str, turns[j]["response"], None))

    print(f"  [U_full_resp/{ablate_mode}] Scoring {len(jobs)} jobs...", flush=True)
    t0 = time.time()
    job_res = score_pairs_batch(model, tokenizer, jobs, batch_size=batch_size)
    print(f"  Done in {time.time() - t0:.1f}s.", flush=True)

    out = []
    for ti, traj in enumerate(trajs):
        turns = traj["turns"]
        search_idxs = [i for i, t in enumerate(turns) if t.get("searched") and t.get("observation")]
        ans_idxs = [i for i, t in enumerate(turns) if ANSWER_RE.search(t.get("response", ""))]
        per_turn = []
        for k_idx in search_idxs:
            next_s = next((j for j in search_idxs if j > k_idx), None)
            final_a = ans_idxs[-1] if ans_idxs and ans_idxs[-1] > k_idx else None
            all_down = [j for j in range(k_idx + 1, len(turns)) if (ti, j, k_idx) in job_map]

            def agg(j_list):
                s_diff, n_tok = 0.0, 0
                for j in j_list:
                    fs, _, fn = job_res[job_map[(ti, j, None)]]
                    as_, _, _ = job_res[job_map[(ti, j, k_idx)]]
                    s_diff += fs - as_
                    n_tok += fn
                return s_diff, (s_diff / n_tok if n_tok > 0 else 0.0), n_tok

            all_sum, all_mean, all_n = agg(all_down)
            nxt_sum, nxt_mean, _ = agg([next_s]) if next_s is not None and (ti, next_s, k_idx) in job_map else (0.0, 0.0, 0)
            ans_sum, ans_mean, _ = agg([final_a]) if final_a is not None and (ti, final_a, k_idx) in job_map else (0.0, 0.0, 0)
            per_turn.append({
                "u_all_sum": all_sum, "u_all_mean": all_mean, "u_all_n": all_n,
                "u_next_sum": nxt_sum, "u_next_mean": nxt_mean,
                "u_ans_sum": ans_sum, "u_ans_mean": ans_mean,
            })
        out.append(per_turn)
    return out


def score_direct_action_counterfactual(model, tokenizer, trajs: list[dict], ablate_mode: str = "mask_obs",
                                       batch_size: int = 4) -> list[list[dict]]:
    """Formulation 2 (U_direct_act): bypass <think> via empty shell `<think>\\n\\n</think>\\n`
    so reasoning text cannot d-separate `o_k -> action_j`. Score ONLY action content tokens!"""
    jobs = []
    job_map = {}
    turn_act_info = []

    for ti, traj in enumerate(trajs):
        turns = traj["turns"]
        info_list = []
        for t in turns:
            atype, full_tag, inner = extract_direct_action_str(t.get("response", ""))
            if full_tag and inner:
                # Find token span of inner content inside full_tag
                lo = full_tag.find(inner)
                hi = lo + len(inner)
                content_idxs = find_span_token_indices(tokenizer, full_tag, lo, hi)
                info_list.append((atype, full_tag, content_idxs))
            else:
                info_list.append((None, None, []))
        turn_act_info.append(info_list)

        search_idxs = [i for i, t in enumerate(turns) if t.get("searched") and t.get("observation")]
        if not search_idxs:
            continue
        downstream_js = [j for j in range(search_idxs[0] + 1, len(turns)) if info_list[j][1] is not None]
        for j in downstream_js:
            _, full_tag, c_idxs = info_list[j]
            key = (ti, j, None)
            if key not in job_map:
                p_str = format_chat(tokenizer, build_step_prompt(traj["question"], turns[:j])) + EMPTY_THINK_PREFIX
                job_map[key] = len(jobs)
                jobs.append((p_str, full_tag, c_idxs))
        for k_idx in search_idxs:
            for j in downstream_js:
                if j <= k_idx:
                    continue
                _, full_tag, c_idxs = info_list[j]
                key = (ti, j, k_idx)
                if key not in job_map:
                    p_str = format_chat(
                        tokenizer,
                        build_step_prompt(traj["question"], turns[:j], ablate_idx=k_idx, ablate_mode=ablate_mode),
                    ) + EMPTY_THINK_PREFIX
                    job_map[key] = len(jobs)
                    jobs.append((p_str, full_tag, c_idxs))

    print(f"  [U_direct_act/{ablate_mode}] Scoring {len(jobs)} jobs...", flush=True)
    t0 = time.time()
    job_res = score_pairs_batch(model, tokenizer, jobs, batch_size=batch_size)
    print(f"  Done in {time.time() - t0:.1f}s.", flush=True)

    out = []
    for ti, traj in enumerate(trajs):
        turns = traj["turns"]
        info_list = turn_act_info[ti]
        search_idxs = [i for i, t in enumerate(turns) if t.get("searched") and t.get("observation")]
        ans_idxs = [i for i in range(len(turns)) if info_list[i][0] == "answer"]
        per_turn = []
        for k_idx in search_idxs:
            next_s = next((j for j in search_idxs if j > k_idx and info_list[j][0] == "search"), None)
            final_a = ans_idxs[-1] if ans_idxs and ans_idxs[-1] > k_idx else None
            all_down = [j for j in range(k_idx + 1, len(turns)) if (ti, j, k_idx) in job_map]

            def agg(j_list):
                s_diff, n_tok = 0.0, 0
                for j in j_list:
                    fs, _, fn = job_res[job_map[(ti, j, None)]]
                    as_, _, _ = job_res[job_map[(ti, j, k_idx)]]
                    s_diff += fs - as_
                    n_tok += fn
                return s_diff, (s_diff / n_tok if n_tok > 0 else 0.0), n_tok

            all_sum, all_mean, all_n = agg(all_down)
            nxt_sum, nxt_mean, _ = agg([next_s]) if next_s is not None and (ti, next_s, k_idx) in job_map else (0.0, 0.0, 0)
            ans_sum, ans_mean, _ = agg([final_a]) if final_a is not None and (ti, final_a, k_idx) in job_map else (0.0, 0.0, 0)
            per_turn.append({
                "u_all_sum": all_sum, "u_all_mean": all_mean, "u_all_n": all_n,
                "u_next_sum": nxt_sum, "u_next_mean": nxt_mean,
                "u_ans_sum": ans_sum, "u_ans_mean": ans_mean,
            })
        out.append(per_turn)
    return out


def render_report(records: list[dict], report_path: Path) -> None:
    lines = ["# Offline Diagnostic v2: Unblocked Counterfactual Tool Attribution ($U_{\\text{full}}$ & $U_{\\text{direct}}$) vs Stop-Odds ($\\Delta S_k$)\n"]
    lines.append(f"- Total analyzed trajectories: **{len(records)}**")
    lines.append(f"- Total analyzed search turns: **{sum(len(r['turn_diagnostics']) for r in records)}**\n")

    lines.append("## 1. Showcase Trajectories (Unblocked $U_{\\text{direct}}$ & $U_{\\text{full}}$ vs Legacy $\\Delta S_k$)\n")
    for r in records:
        if not r.get("showcase_tag"):
            continue
        lines.append(f"### `{r['showcase_tag']}` (`{r['model_source']}`, `{r['source']}`, EM={int(r['em'])})")
        lines.append(f"- **Q**: {r['question']} | **Gold**: `{r['golden_answers'][:2]}` | **Pred**: `{r['pred_answer']}`\n")
        lines.append("| k | Query (trunc) | Doc1 | Tags | `dir_all` (`next`/`ans`) | `dir_mean` | `full_sum` (`mean`) | `ref_dir_all` | legacy $\\Delta S_k$ |")
        lines.append("|---:|---|---|---|---:|---:|---:|---:|---:|")
        for td in r["turn_diagnostics"]:
            tags = []
            if td["new_gold_hit"]: tags.append("GOLD_HIT")
            if td["bridge_in_next_q"]: tags.append("BRIDGE")
            if td["is_dup_doc1"]: tags.append("DUP_DOC")
            if td["already_had_gold"]: tags.append("POST_GOLD")
            tag_s = ",".join(tags) if tags else "-"
            da = td["pol_direct_mask"]
            fr = td["pol_full_mask"]
            rd = td["ref_direct_mask"]
            lines.append(
                f"| {td['search_k']} | `{td['query'][:38]}` | `{td['doc1_title'][:22]}` | `{tag_s}` | "
                f"**{da['u_all_sum']:+.2f}** (`{da['u_next_sum']:+.2f}`/`{da['u_ans_sum']:+.2f}`) | {da['u_all_mean']:+.2f} | "
                f"{fr['u_all_sum']:+.1f} (`{fr['u_all_mean']:+.3f}`) | {rd['u_all_sum']:+.2f} | {td['ref_delta_s']:+.2f} |"
            )
        lines.append("")

    all_turns = []
    for r in records:
        for td in r["turn_diagnostics"]:
            item = dict(td)
            item["source"] = r["source"]
            item["em"] = int(bool(r["em"]))
            item["model_source"] = r["model_source"]
            all_turns.append(item)

    metrics_extractors = [
        ("pol_direct_U_all_sum (mask_obs)", lambda x: x["pol_direct_mask"]["u_all_sum"]),
        ("pol_direct_U_all_mean (mask_obs)", lambda x: x["pol_direct_mask"]["u_all_mean"]),
        ("pol_direct_U_next_sum (mask_obs)", lambda x: x["pol_direct_mask"]["u_next_sum"]),
        ("pol_direct_U_ans_sum (mask_obs)", lambda x: x["pol_direct_mask"]["u_ans_sum"]),
        ("pol_direct_U_all_sum (drop_step)", lambda x: x["pol_direct_drop"]["u_all_sum"]),
        ("pol_full_resp_sum (mask_obs)", lambda x: x["pol_full_mask"]["u_all_sum"]),
        ("pol_full_resp_mean (mask_obs)", lambda x: x["pol_full_mask"]["u_all_mean"]),
        ("ref_direct_U_all_sum (mask_obs)", lambda x: x["ref_direct_mask"]["u_all_sum"]),
        ("ref_full_resp_mean (mask_obs)", lambda x: x["ref_full_mask"]["u_all_mean"]),
        ("legacy_stop_odds_dS_k", lambda x: x["ref_delta_s"]),
    ]

    lines.append("## 2. Signal Quality AUC: Unblocked $U_k$ vs Legacy Stop-Odds $\\Delta S_k$\n")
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
            lines.append(
                f"| `{mname}` | **{auc:.3f}** | {np.mean(pv) if pv else 0:+.3f} | {np.mean(nv) if nv else 0:+.3f} | "
                f"{np.median(pv) if pv else 0:+.3f} | {np.median(nv) if nv else 0:+.3f} |"
            )
        lines.append("")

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
                        c1 += 1.0 if fn(u) > fn(d) else (0.5 if fn(u) == fn(d) else 0.0)
                    for m in misses:
                        n2 += 1
                        c2 += 1.0 if fn(u) > fn(m) else (0.5 if fn(u) == fn(m) else 0.0)
            else:
                bridges = [x for x in tds if x["bridge_in_next_q"]]
                for b in bridges:
                    for m in misses:
                        n3 += 1
                        c3 += 1.0 if fn(b) > fn(m) else (0.5 if fn(b) == fn(m) else 0.0)
        a1 = f"{100*c1/n1:.1f}% ({n1})" if n1 else "-"
        a2 = f"{100*c2/n2:.1f}% ({n2})" if n2 else "-"
        a3 = f"{100*c3/n3:.1f}% ({n3})" if n3 else "-"
        lines.append(f"| `{mname}` | **{a1}** | **{a2}** | **{a3}** |")
    lines.append("")

    lines.append("## 4. Failed Trajectories (`EM=0`, multi-hop, k=1): Good Bridge vs Poison vs Pure Miss (Unblocked `U_direct`)\n")
    em0_t1 = [x for x in all_turns if x["em"] == 0 and x["search_k"] == 1 and x["source"] != "nq"]
    good_bridge_em0 = [x for x in em0_t1 if x["bridge_in_next_q"] and not x["pred_ans_in_obs"]]
    poison_ans_em0 = [x for x in em0_t1 if x["pred_ans_in_obs"]]
    pure_miss_em0 = [x for x in em0_t1 if not x["bridge_in_next_q"] and not x["pred_ans_in_obs"]]
    lines.append(f"- Multi-hop `EM=0` Turn-1 counts: total={len(em0_t1)} | good_bridge_only={len(good_bridge_em0)} | pred_ans_in_obs(poison)={len(poison_ans_em0)} | pure_miss={len(pure_miss_em0)}\n")
    lines.append("| Bucket (`EM=0`, k=1) | n | `dir U_next` mean | `dir U_ans` mean | `dir U_all` mean | `full U_mean` |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for bname, blist in [("good_bridge_only", good_bridge_em0), ("pred_ans_in_obs (poison)", poison_ans_em0), ("pure_miss", pure_miss_em0)]:
        if not blist:
            lines.append(f"| {bname} | 0 | - | - | - | - |")
            continue
        un = np.mean([x["pol_direct_mask"]["u_next_sum"] for x in blist])
        ua = np.mean([x["pol_direct_mask"]["u_ans_sum"] for x in blist])
        ul = np.mean([x["pol_direct_mask"]["u_all_sum"] for x in blist])
        fm = np.mean([x["pol_full_mask"]["u_all_mean"] for x in blist])
        lines.append(f"| {bname} | {len(blist)} | {un:+.3f} | {ua:+.3f} | {ul:+.3f} | {fm:+.3f} |")

    report_path.write_text("\n".join(lines) + "\n")
    print(f"Wrote v2 report to {report_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--policy-model", type=Path, default=DEFAULT_POLICY_MODEL)
    parser.add_argument("--ref-model", type=Path, default=DEFAULT_REF_MODEL)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--per-bucket", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    trajs = load_curated_and_sampled_trajectories(seed=args.seed, per_bucket=args.per_bucket)
    turn_diags_all = [annotate_turn_diagnostics(t) for t in trajs]
    print(f"Selected {len(trajs)} trajectories, {sum(len(x) for x in turn_diags_all)} search turns.")
    if args.dry_run:
        return

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Running v2 diagnostic on device={device}", flush=True)

    print(f"\n[1/2] Loading policy model: {args.policy_model}", flush=True)
    tok = AutoTokenizer.from_pretrained(str(args.policy_model), trust_remote_code=True)
    policy = AutoModelForCausalLM.from_pretrained(
        str(args.policy_model), dtype=torch.bfloat16, trust_remote_code=True
    ).to(device).eval()

    pol_direct_mask = score_direct_action_counterfactual(policy, tok, trajs, ablate_mode="mask_obs", batch_size=args.batch_size)
    pol_direct_drop = score_direct_action_counterfactual(policy, tok, trajs, ablate_mode="drop_step", batch_size=args.batch_size)
    pol_full_mask = score_full_response_counterfactual(policy, tok, trajs, ablate_mode="mask_obs", batch_size=args.batch_size)
    del policy
    torch.cuda.empty_cache()

    print(f"\n[2/2] Loading ref model: {args.ref_model}", flush=True)
    ref_tok = AutoTokenizer.from_pretrained(str(args.ref_model), trust_remote_code=True)
    ref = AutoModelForCausalLM.from_pretrained(
        str(args.ref_model), dtype=torch.bfloat16, trust_remote_code=True
    ).to(device).eval()

    ref_direct_mask = score_direct_action_counterfactual(ref, ref_tok, trajs, ablate_mode="mask_obs", batch_size=args.batch_size)
    ref_full_mask = score_full_response_counterfactual(ref, ref_tok, trajs, ablate_mode="mask_obs", batch_size=args.batch_size)
    ref_ds = score_stop_odds_ref(ref, ref_tok, trajs, batch_size=args.batch_size)
    del ref
    torch.cuda.empty_cache()

    out_records = []
    for t, tds, pdm, pdd, pfm, rdm, rfm, ds_list in zip(
        trajs, turn_diags_all, pol_direct_mask, pol_direct_drop, pol_full_mask, ref_direct_mask, ref_full_mask, ref_ds, strict=True
    ):
        merged_tds = []
        for td, pdm_i, pdd_i, pfm_i, rdm_i, rfm_i, ds_i in zip(tds, pdm, pdd, pfm, rdm, rfm, ds_list, strict=True):
            item = dict(td)
            item["pol_direct_mask"] = pdm_i
            item["pol_direct_drop"] = pdd_i
            item["pol_full_mask"] = pfm_i
            item["ref_direct_mask"] = rdm_i
            item["ref_full_mask"] = rfm_i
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

    jsonl_path = args.out_dir / "counterfactual_attr_v2_diag.jsonl"
    with open(jsonl_path, "w") as f:
        for r in out_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"Wrote raw v2 diagnostics to {jsonl_path}")

    report_path = args.out_dir / "counterfactual_attr_v2_report.md"
    render_report(out_records, report_path)


if __name__ == "__main__":
    main()
