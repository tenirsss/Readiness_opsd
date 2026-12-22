#!/usr/bin/env python3
"""60-second GPU offline diagnostic for Unified y*-Anchored Hindsight Causal Necessity & Sufficiency.

Compares 5 credit-assignment paradigms head-to-head on existing Search-R1 evaluation rollouts
(`predictions.jsonl`, covering BOTH winning EM=1 and losing EM=0 trajectories, K=1 and K>=2):
  1. IGPO (ICLR 2026)        : exp(l(y* | h_{k+1})) - exp(l(y* | h_k))
  2. ECA-Step (arXiv:2611)   : l(y* | h_{k+1}) - l(y* | h_k)
  3. ECA-Horizon (arXiv:2611): l(y* | h_T) - l(y* | h_k)
  4. GCA (arXiv:2610)        : 1[norm(y*) in norm(o_k)]
  5. Old Action-CF U_step    : l(a_{k+1} | h_{k+1}) - l(a_{k+1} | h_{k+1} \\ o_k)
  6. Unified U_term(y*)      : l(y* | h_T) - l(y* | h_T \\ o_k)  (K=1: l(y*|h_2) - l(y*|h_1))
  7. Unified U_od_free(y*)   : Overdetermination-Free MSP LOO on y* (k==k*<K de-masked)
  8. Unified dual_max(y*)    : max(U_od_free(y*), U_step) on 2 <= k < K

Evaluates:
  - Test 1: HotpotQA EM=1 gold-supporting-doc AUROC (all / k=1 / k>=2) & within-traj win rate
  - Test 2: HotpotQA EM=0 losing-trajectory gold-doc AUROC, win rate & "Junk k=1 + Gold k=2" trap
  - Test 3: All-wrong group rescue (EM=0 trajs with >=1 gold doc vs 0 gold docs)
  - Test 4: Evidence-gated Sufficiency early-stop precision/recall/F1 on EM=1 and EM=0
  - Test 5: PopQA 1-hop overdetermination recovery (U_term vs U_od_free on k=1)
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import random
import re
import sys
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np

from scripts.diagnose_counterfactual_tool_attr_v2 import (
    EMPTY_THINK_PREFIX,
    build_step_prompt,
    compute_auc,
    contains_gold,
    extract_direct_action_str,
    extract_doc_titles,
    format_chat,
    norm_text,
    score_pairs_batch,
)


def load_test_metadata(parquet_path: Path) -> dict[int, dict[str, Any]]:
    """Load HotpotQA supporting_facts titles and PopQA entity titles keyed by row index."""
    import pyarrow.parquet as pq

    table = pq.read_table(parquet_path, columns=["data_source", "metadata"])
    ds_list = table["data_source"].to_pylist()
    md_list = table["metadata"].to_pylist()
    out: dict[int, dict[str, Any]] = {}
    for idx, (ds, md) in enumerate(zip(ds_list, md_list, strict=True)):
        if not isinstance(md, dict):
            continue
        if ds == "hotpotqa":
            sf = md.get("supporting_facts") or {}
            titles = sf.get("title") or []
            if isinstance(titles, np.ndarray):
                titles = titles.tolist()
            gold_titles = sorted({norm_text(str(t)) for t in titles if str(t).strip()})
            if gold_titles:
                out[idx] = {"gold_titles": gold_titles}
        elif ds == "popqa":
            st = md.get("s_wiki_title")
            if st:
                out[idx] = {"gold_titles": [norm_text(str(st))]}
    return out


def iter_predictions(pred_path: Path):
    """Yield prediction records from a single predictions.jsonl or a directory of shard_*/predictions.jsonl."""
    if pred_path.is_file():
        files = [pred_path]
    else:
        files = sorted(pred_path.glob("shard_*/predictions.jsonl"))
        if not files and (pred_path / "predictions.jsonl").is_file():
            files = [pred_path / "predictions.jsonl"]
    if not files:
        raise FileNotFoundError(f"No predictions.jsonl found under {pred_path}")
    for fp in files:
        with fp.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    yield json.loads(line)


def select_canonical_y_star(golden_answers: list[str]) -> str:
    """Pick a clean canonical reference answer y* from ground_truth target list."""
    cands = [str(a).strip() for a in (golden_answers or []) if str(a).strip()]
    if not cands:
        return ""
    # Prefer the first canonical target (standard in NQ/HotpotQA/PopQA)
    return cands[0]


def title_matches_gold(doc_titles: list[str], gold_titles_norm: list[str]) -> set[str]:
    """Return subset of normalized gold titles matched by retrieved doc titles."""
    matched: set[str] = set()
    norm_docs = [norm_text(t) for t in doc_titles if norm_text(t)]
    for g in gold_titles_norm:
        if not g:
            continue
        for d in norm_docs:
            if d == g or (len(g) >= 5 and (g in d or d in g)):
                matched.add(g)
                break
    return matched


def annotate_gold_turns(traj: dict[str, Any], gold_titles_norm: list[str]) -> list[dict[str, Any]]:
    """Extract search turns and label each with gold-title hit, new gold hit, and post-gold redundancy."""
    turns = traj.get("turns") or []
    golds = traj.get("golden_answers") or []
    search_indices = [i for i, t in enumerate(turns) if t.get("searched") and (t.get("observation") or "").strip()]
    gold_set = set(gold_titles_norm)
    covered_before: set[str] = set()
    annotated: list[dict[str, Any]] = []

    for pos, t_idx in enumerate(search_indices):
        t = turns[t_idx]
        obs = t.get("observation") or ""
        titles = extract_doc_titles(obs)
        matched = title_matches_gold(titles, gold_titles_norm) if gold_set else set()
        new_gold = matched - covered_before
        all_gold_covered_before = bool(gold_set) and gold_set.issubset(covered_before)
        str_hit = contains_gold(obs, golds)
        annotated.append({
            "search_k": pos + 1,
            "turn_idx": t_idx,
            "obs": obs,
            "titles": titles,
            "is_gold_hit": bool(matched),
            "is_new_gold_hit": bool(new_gold),
            "is_post_gold_redundant": all_gold_covered_before,
            "gca_str_hit": float(str_hit),
        })
        covered_before |= matched
    return annotated


def sample_balanced_trajectories(
    pred_path: Path,
    meta_by_row: dict[int, dict[str, Any]],
    *,
    max_hotpot: int = 300,
    max_popqa: int = 160,
    seed: int = 42,
) -> dict[str, list[dict[str, Any]]]:
    """Sample balanced EM=1 / EM=0 trajectories for HotpotQA (with gold titles) and PopQA."""
    buckets: dict[tuple[str, int, int], list[dict[str, Any]]] = defaultdict(list)
    for rec in iter_predictions(pred_path):
        src = rec.get("source")
        if src not in ("hotpotqa", "popqa"):
            continue
        row_id = int(rec["row"])
        if src == "hotpotqa" and row_id not in meta_by_row:
            continue
        turns = rec.get("turns") or []
        s_cnt = sum(1 for t in turns if t.get("searched") and (t.get("observation") or "").strip())
        if s_cnt < 1:
            continue
        y_star = select_canonical_y_star(rec.get("golden_answers") or [])
        if not y_star:
            continue
        em = int(rec.get("em", 0))
        is_multi = 1 if s_cnt >= 2 else 0
        rec = dict(rec)
        rec["y_star"] = y_star
        rec["gold_titles"] = meta_by_row.get(row_id, {}).get("gold_titles", [])
        buckets[(src, em, is_multi)].append(rec)

    rng = random.Random(seed)
    selected: dict[str, list[dict[str, Any]]] = {"hotpotqa": [], "popqa": []}

    # HotpotQA: 80% multi-search (split 50/50 EM=1 & EM=0), 20% K=1 (split 50/50)
    hp_multi_each = int(max_hotpot * 0.40)
    hp_k1_each = int(max_hotpot * 0.10)
    for (em, is_multi, quota) in [
        (1, 1, hp_multi_each),
        (0, 1, hp_multi_each),
        (1, 0, hp_k1_each),
        (0, 0, hp_k1_each),
    ]:
        pool = buckets[("hotpotqa", em, is_multi)]
        rng.shuffle(pool)
        selected["hotpotqa"].extend(pool[:quota])

    # PopQA: focus on K>=2 (to measure 1-hop overdetermination on EM=1 & EM=0) + small K=1 slice
    pq_multi_each = int(max_popqa * 0.40)
    pq_k1_each = int(max_popqa * 0.10)
    for (em, is_multi, quota) in [
        (1, 1, pq_multi_each),
        (0, 1, pq_multi_each),
        (1, 0, pq_k1_each),
        (0, 0, pq_k1_each),
    ]:
        pool = buckets[("popqa", em, is_multi)]
        rng.shuffle(pool)
        selected["popqa"].extend(pool[:quota])

    return selected


def build_scoring_jobs(
    trajs: list[dict[str, Any]],
    tokenizer,
) -> tuple[list[tuple[str, str, list[int] | None]], list[dict[str, Any]]]:
    """Pack all prompt/target pairs across all trajectories into one flat batched forward list."""
    pairs: list[tuple[str, str, list[int] | None]] = []
    traj_records: list[dict[str, Any]] = []

    def _add(prompt_text: str, target_text: str) -> int:
        idx = len(pairs)
        chat_p = format_chat(tokenizer, prompt_text) + EMPTY_THINK_PREFIX
        pairs.append((chat_p, target_text, None))
        return idx

    for traj in trajs:
        question = traj["question"]
        turns = traj["turns"]
        y_star_tag = f"<answer>{traj['y_star']}</answer>"
        ann_turns = annotate_gold_turns(traj, traj.get("gold_titles") or [])
        if not ann_turns:
            continue

        search_turn_dicts = [turns[a["turn_idx"]] for a in ann_turns]
        num_k = len(search_turn_dicts)

        # Prefix prompts h_1 (0 docs), h_2 (o_1), ..., h_K (o_1..o_{K-1}), h_T (o_1..o_K)
        # Note: h_{k} is prompt BEFORE search k (0-indexed: prefix_idx[0]=h_1, prefix_idx[k-1]=h_k, prefix_idx[K]=h_T)
        prefix_pair_idx: list[int] = []
        for m in range(num_k + 1):
            p_txt = build_step_prompt(question, search_turn_dicts[:m], ablate_idx=None)
            prefix_pair_idx.append(_add(p_txt, y_star_tag))

        # Terminal LOO prompts (h_T \ o_k) for k = 1..K when K >= 2
        loo_pair_idx: list[int | None] = []
        for idx_k in range(num_k):
            if num_k == 1:
                # For K=1, h_T \ o_1 IS h_1 (prefix_pair_idx[0])!
                loo_pair_idx.append(prefix_pair_idx[0])
            else:
                p_loo = build_step_prompt(question, search_turn_dicts, ablate_idx=idx_k, ablate_mode="mask_obs")
                loo_pair_idx.append(_add(p_loo, y_star_tag))

        # Old action-CF U_step pairs for comparison (k = 1..K when next turn has valid action)
        step_f_idx: list[int | None] = []
        step_a_idx: list[int | None] = []
        for pos, a in enumerate(ann_turns):
            nxt_t_idx = a["turn_idx"] + 1
            if nxt_t_idx < len(turns):
                nxt_resp = turns[nxt_t_idx].get("response") or ""
                _, act_str, _ = extract_direct_action_str(nxt_resp)
                if act_str:
                    hist_k = search_turn_dicts[: pos + 1]
                    pf = build_step_prompt(question, hist_k, ablate_idx=None)
                    pa = build_step_prompt(question, hist_k, ablate_idx=pos, ablate_mode="mask_obs")
                    step_f_idx.append(_add(pf, act_str))
                    step_a_idx.append(_add(pa, act_str))
                    continue
            step_f_idx.append(None)
            step_a_idx.append(None)

        traj_records.append({
            "row": traj["row"],
            "source": traj["source"],
            "em": int(traj["em"]),
            "num_k": num_k,
            "y_star": traj["y_star"],
            "gold_titles": traj.get("gold_titles") or [],
            "ann_turns": ann_turns,
            "prefix_pair_idx": prefix_pair_idx,
            "loo_pair_idx": loo_pair_idx,
            "step_f_idx": step_f_idx,
            "step_a_idx": step_a_idx,
        })

    return pairs, traj_records


def compute_all_methods_on_records(
    traj_records: list[dict[str, Any]],
    mean_lps: list[float],
    *,
    suf_thresh: float = 0.15,
    ev_gain_thresh: float = 0.25,
    conf_thresh: float = -0.35,
) -> list[dict[str, Any]]:
    """Compute all 8 credit-assignment signals + sufficiency flags on every turn."""
    enriched: list[dict[str, Any]] = []
    for rec in traj_records:
        num_k = rec["num_k"]
        pref_lps = [mean_lps[i] for i in rec["prefix_pair_idx"]]  # length num_k + 1: [h_1, h_2, ..., h_T]
        lp_base = pref_lps[0]
        lp_term = pref_lps[num_k]

        # Sufficiency gaps and evidence-gated minimal sufficient prefix k*
        k_star_raw = num_k
        k_star_gated = num_k
        turn_rows: list[dict[str, Any]] = []

        gaps: list[float | None] = [None] * num_k
        ev_gains: list[float] = [0.0] * num_k
        suf_raw_flags: list[bool] = [False] * num_k
        suf_gated_flags: list[bool] = [False] * num_k

        for idx_k in range(num_k):
            k = idx_k + 1
            ev_gains[idx_k] = pref_lps[idx_k] - lp_base  # evidence gain BEFORE search k
            if k >= 2:
                gap_k = lp_term - pref_lps[idx_k]
                gaps[idx_k] = gap_k
                is_raw = gap_k <= suf_thresh
                has_ev_support = (ev_gains[idx_k] > ev_gain_thresh) or (pref_lps[idx_k] >= conf_thresh)
                is_gated = is_raw and has_ev_support
                suf_raw_flags[idx_k] = is_raw
                suf_gated_flags[idx_k] = is_gated
                if is_raw:
                    k_star_raw = min(k_star_raw, k - 1)
                if is_gated:
                    k_star_gated = min(k_star_gated, k - 1)

        for idx_k, ann in enumerate(rec["ann_turns"]):
            k = idx_k + 1
            lp_before = pref_lps[idx_k]
            lp_after = pref_lps[idx_k + 1]
            lp_loo = mean_lps[rec["loo_pair_idx"][idx_k]]

            igpo = math.exp(lp_after) - math.exp(lp_before)
            eca_step = lp_after - lp_before
            eca_horizon = lp_term - lp_before
            u_term = lp_term - lp_loo
            u_od_free = u_term
            if k == k_star_gated and k_star_gated < num_k:
                u_msp = lp_after - lp_before
                u_od_free = max(u_od_free, u_msp)

            sf = rec["step_f_idx"][idx_k]
            sa = rec["step_a_idx"][idx_k]
            u_step = (mean_lps[sf] - mean_lps[sa]) if (sf is not None and sa is not None) else float("nan")
            u_dual_max = max(u_od_free, u_step) if (2 <= k < num_k and math.isfinite(u_step)) else u_od_free

            turn_rows.append({
                **ann,
                "lp_base": lp_base,
                "lp_before": lp_before,
                "lp_after": lp_after,
                "lp_term": lp_term,
                "gap": gaps[idx_k],
                "ev_gain_before": ev_gains[idx_k],
                "suf_raw": suf_raw_flags[idx_k],
                "suf_gated": suf_gated_flags[idx_k],
                "k_star_gated": k_star_gated,
                "scores": {
                    "IGPO": igpo,
                    "ECA-Step": eca_step,
                    "ECA-Horizon": eca_horizon,
                    "GCA-StrHit": ann["gca_str_hit"],
                    "Old-U_step": u_step,
                    "Unified-LOO": u_term,
                    "Unified-ODFree": u_od_free,
                    "Unified-DualMax": u_dual_max,
                },
            })

        enriched.append({
            **rec,
            "lp_base": lp_base,
            "lp_term": lp_term,
            "k_star_raw": k_star_raw,
            "k_star_gated": k_star_gated,
            "turn_rows": turn_rows,
        })
    return enriched


METHODS = [
    "IGPO",
    "ECA-Step",
    "ECA-Horizon",
    "GCA-StrHit",
    "Old-U_step",
    "Unified-LOO",
    "Unified-ODFree",
    "Unified-DualMax",
]


def eval_necessity_slice(
    trajs: list[dict[str, Any]],
    *,
    label_key: str = "is_new_gold_hit",
    k_filter=None,
) -> dict[str, dict[str, float]]:
    """Compute global AUROC and within-trajectory pairwise win rate for each method."""
    out: dict[str, dict[str, float]] = {}
    for m in METHODS:
        pos, neg = [], []
        pair_wins, pair_tot = 0.0, 0
        junk1_gold2_wins, junk1_gold2_tot = 0.0, 0

        for tr in trajs:
            rows = [r for r in tr["turn_rows"] if (k_filter is None or k_filter(r["search_k"]))]
            for r in rows:
                v = r["scores"][m]
                if not math.isfinite(v):
                    continue
                if r[label_key]:
                    pos.append(v)
                else:
                    neg.append(v)

            # Within-trajectory pairwise win rate (gold > non-gold in SAME trajectory)
            g_rows = [r for r in rows if r[label_key] and math.isfinite(r["scores"][m])]
            b_rows = [r for r in rows if (not r[label_key]) and math.isfinite(r["scores"][m])]
            for gr in g_rows:
                for br in b_rows:
                    pair_tot += 1
                    vg, vb = gr["scores"][m], br["scores"][m]
                    if vg > vb:
                        pair_wins += 1.0
                    elif vg == vb:
                        pair_wins += 0.5

            # Specific ECA-Horizon trap: Turn 1 is non-gold (junk) AND Turn 2 is gold!
            if len(tr["turn_rows"]) >= 2:
                r1, r2 = tr["turn_rows"][0], tr["turn_rows"][1]
                if (not r1[label_key]) and r2[label_key]:
                    v1, v2 = r1["scores"][m], r2["scores"][m]
                    if math.isfinite(v1) and math.isfinite(v2):
                        junk1_gold2_tot += 1
                        if v2 > v1:
                            junk1_gold2_wins += 1.0
                        elif v2 == v1:
                            junk1_gold2_wins += 0.5

        out[m] = {
            "auroc": compute_auc(pos, neg),
            "n_pos": len(pos),
            "n_neg": len(neg),
            "within_win": (pair_wins / pair_tot) if pair_tot else float("nan"),
            "within_n": pair_tot,
            "junk1_gold2_win": (junk1_gold2_wins / junk1_gold2_tot) if junk1_gold2_tot else float("nan"),
            "junk1_gold2_n": junk1_gold2_tot,
        }
    return out


def eval_sufficiency_slice(trajs: list[dict[str, Any]]) -> dict[str, dict[str, float]]:
    """Evaluate raw vs evidence-gated suffix ablation on detecting post-gold redundant turns (k >= 2)."""
    res = {}
    for flag_name in ("suf_raw", "suf_gated"):
        tp = fp = fn = tn = 0
        pos_neg_gap, neg_neg_gap = [], []
        for tr in trajs:
            for r in tr["turn_rows"]:
                if r["search_k"] < 2 or r["gap"] is None:
                    continue
                truth = bool(r["is_post_gold_redundant"])
                pred = bool(r[flag_name])
                if truth and pred:
                    tp += 1
                elif (not truth) and pred:
                    fp += 1
                elif truth and (not pred):
                    fn += 1
                else:
                    tn += 1
                if truth:
                    pos_neg_gap.append(-r["gap"])
                else:
                    neg_neg_gap.append(-r["gap"])
        prec = tp / max(tp + fp, 1)
        rec = tp / max(tp + fn, 1)
        f1 = 2 * prec * rec / max(prec + rec, 1e-9)
        res[flag_name] = {
            "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "precision": prec, "recall": rec, "f1": f1,
            "pred_rate": (tp + fp) / max(tp + fp + fn + tn, 1),
            "truth_rate": (tp + fn) / max(tp + fp + fn + tn, 1),
            "gap_auroc": compute_auc(pos_neg_gap, neg_neg_gap),
        }
    return res


def eval_all_wrong_rescue(em0_trajs: list[dict[str, Any]]) -> dict[str, dict[str, float]]:
    """Test separating EM=0 trajectories that retrieved >=1 gold doc vs 0 gold docs."""
    out: dict[str, dict[str, float]] = {}
    for m in METHODS:
        pos_max, neg_max = [], []
        for tr in em0_trajs:
            has_any_gold = any(r["is_gold_hit"] for r in tr["turn_rows"])
            vals = [r["scores"][m] for r in tr["turn_rows"] if math.isfinite(r["scores"][m])]
            if not vals:
                continue
            agg = max(vals)
            if has_any_gold:
                pos_max.append(agg)
            else:
                neg_max.append(agg)
        out[m] = {
            "traj_max_auroc": compute_auc(pos_max, neg_max),
            "pos_mean": float(np.mean(pos_max)) if pos_max else float("nan"),
            "neg_mean": float(np.mean(neg_max)) if neg_max else float("nan"),
            "n_pos": len(pos_max),
            "n_neg": len(neg_max),
        }
    return out


def eval_popqa_overdetermination(popqa_trajs: list[dict[str, Any]]) -> dict[str, Any]:
    """Measure how often k=1 on 1-hop PopQA K>=2 gets masked by redundant k=2 and restored by OD-Free."""
    multi = [t for t in popqa_trajs if t["num_k"] >= 2]
    masked_cases = []
    pos_loo, neg_loo = [], []
    pos_od, neg_od = [], []
    pos_igpo, neg_igpo = [], []
    for tr in multi:
        r1 = tr["turn_rows"][0]
        r2 = tr["turn_rows"][1]
        is_hit1 = bool(r1["is_gold_hit"] or r1["gca_str_hit"] > 0.5)
        v_loo = r1["scores"]["Unified-LOO"]
        v_od = r1["scores"]["Unified-ODFree"]
        v_ig = r1["scores"]["IGPO"]
        if is_hit1:
            pos_loo.append(v_loo)
            pos_od.append(v_od)
            pos_igpo.append(v_ig)
        else:
            neg_loo.append(v_loo)
            neg_od.append(v_od)
            neg_igpo.append(v_ig)
        if r2["suf_gated"]:
            masked_cases.append((v_loo, v_od, is_hit1, tr["em"]))
    return {
        "n_multi": len(multi),
        "n_k1_sufficient": len(masked_cases),
        "k1_suf_loo_mean": float(np.mean([x[0] for x in masked_cases])) if masked_cases else float("nan"),
        "k1_suf_od_mean": float(np.mean([x[1] for x in masked_cases])) if masked_cases else float("nan"),
        "k1_suf_masked_frac_lt_0_15": float(np.mean([x[0] < 0.15 for x in masked_cases])) if masked_cases else float("nan"),
        "k1_hit_auroc_loo": compute_auc(pos_loo, neg_loo),
        "k1_hit_auroc_od_free": compute_auc(pos_od, neg_od),
        "k1_hit_auroc_igpo": compute_auc(pos_igpo, neg_igpo),
    }


def print_table(title: str, stats: dict[str, dict[str, float]]):
    print(f"\n=== {title} ===")
    print(f"{'Method':<18} | {'AUROC':>7} | {'WinRate':>8} (n)   | {'Junk1->Gold2':>12} (n)")
    print("-" * 68)
    for m in METHODS:
        s = stats[m]
        print(
            f"{m:<18} | {s['auroc']:7.4f} | {s['within_win']:8.4f} ({s['within_n']:>3d}) | "
            f"{s['junk1_gold2_win']:12.4f} ({s['junk1_gold2_n']:>3d})"
        )


def run_self_test():
    """Pure-CPU synthetic self-test verifying scoring math, ECA-Horizon trap, and OD-Free de-masking."""
    # Construct 2 synthetic HotpotQA trajectories (one EM=0 Junk1->Gold2, one EM=1 OD-masked)
    rec1 = {
        "row": 1, "source": "hotpotqa", "em": 0, "num_k": 2, "y_star": "Los Angeles",
        "gold_titles": ["leonardo dicaprio"],
        "ann_turns": [
            {"search_k": 1, "turn_idx": 0, "is_gold_hit": False, "is_new_gold_hit": False, "is_post_gold_redundant": False, "gca_str_hit": 0.0},
            {"search_k": 2, "turn_idx": 1, "is_gold_hit": True, "is_new_gold_hit": True, "is_post_gold_redundant": False, "gca_str_hit": 1.0},
        ],
        "prefix_pair_idx": [0, 1, 2],  # h_1=-2.8, h_2=-2.8 (junk o_1!), h_T=-0.3 (gold o_2!)
        "loo_pair_idx": [3, 4],        # h_T\o_1=-0.3 (u_term=0.0), h_T\o_2=-2.8 (u_term=2.5)
        "step_f_idx": [None, None], "step_a_idx": [None, None],
    }
    rec2 = {
        "row": 2, "source": "popqa", "em": 1, "num_k": 2, "y_star": "Paris",
        "gold_titles": ["france"],
        "ann_turns": [
            {"search_k": 1, "turn_idx": 0, "is_gold_hit": True, "is_new_gold_hit": True, "is_post_gold_redundant": False, "gca_str_hit": 1.0},
            {"search_k": 2, "turn_idx": 1, "is_gold_hit": True, "is_new_gold_hit": False, "is_post_gold_redundant": True, "gca_str_hit": 1.0},
        ],
        "prefix_pair_idx": [5, 6, 7],  # h_1=-2.5, h_2=-0.22 (o_1 nailed it!), h_T=-0.20 (o_2 dup!)
        "loo_pair_idx": [8, 9],        # h_T\o_1=-0.23 (masked u_term=0.03!), h_T\o_2=-0.22
        "step_f_idx": [None, None], "step_a_idx": [None, None],
    }
    lps = [-2.8, -2.8, -0.3, -0.3, -2.8, -2.5, -0.22, -0.20, -0.23, -0.22]
    enriched = compute_all_methods_on_records([rec1, rec2], lps)

    # Verify Junk1->Gold2 trap: ECA-Horizon gives Turn 1 and Turn 2 IDENTICAL score (2.5 == 2.5 -> fails!),
    # while Unified-ODFree gives Turn 1 = 0.0 and Turn 2 = 2.5 (100% win)!
    r1_t1, r1_t2 = enriched[0]["turn_rows"]
    assert math.isclose(r1_t1["scores"]["ECA-Horizon"], r1_t2["scores"]["ECA-Horizon"], abs_tol=1e-6)
    assert r1_t2["scores"]["Unified-ODFree"] > r1_t1["scores"]["Unified-ODFree"] + 2.0

    # Verify PopQA 1-hop OD-Free: naive LOO masked Turn 1 to 0.03, OD-Free restores it to 2.28, and flags k=2 redundant!
    r2_t1, r2_t2 = enriched[1]["turn_rows"]
    assert r2_t1["scores"]["Unified-LOO"] < 0.05
    assert r2_t1["scores"]["Unified-ODFree"] > 2.2
    assert r2_t2["suf_gated"] is True
    print("SELF-TEST PASSED: ECA-Horizon trap & OD-Free de-masking verified!")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true", help="Run CPU-only synthetic verification and exit.")
    parser.add_argument("--model", type=Path, default=None, help="Merged HF checkpoint dir (3B or 7B).")
    parser.add_argument("--predictions", type=Path, default=None, help="predictions.jsonl or eval checkpoint dir.")
    parser.add_argument("--test-parquet", type=Path, default=REPO_ROOT / "data/searchR1_processed_direct/test.parquet")
    parser.add_argument("--max-hotpot", type=int, default=300)
    parser.add_argument("--max-popqa", type=int, default=160)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--suf-thresh", type=float, default=0.15)
    parser.add_argument("--ev-gain-thresh", type=float, default=0.25)
    parser.add_argument("--conf-thresh", type=float, default=-0.35)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args()

    if args.self_test:
        run_self_test()
        return

    if args.model is None or args.predictions is None:
        parser.error("--model and --predictions are required unless --self-test is set")

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.time()
    print(f"[1/4] Loading metadata from {args.test_parquet} ...")
    meta_by_row = load_test_metadata(args.test_parquet)
    sampled = sample_balanced_trajectories(
        args.predictions, meta_by_row, max_hotpot=args.max_hotpot, max_popqa=args.max_popqa, seed=args.seed
    )
    all_trajs = sampled["hotpotqa"] + sampled["popqa"]
    print(
        f"      Sampled HotpotQA={len(sampled['hotpotqa'])} "
        f"(EM=1:{sum(t['em']==1 for t in sampled['hotpotqa'])}, EM=0:{sum(t['em']==0 for t in sampled['hotpotqa'])}), "
        f"PopQA={len(sampled['popqa'])}."
    )

    print(f"[2/4] Loading tokenizer & model from {args.model} ...")
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    pairs, traj_records = build_scoring_jobs(all_trajs, tokenizer)
    print(f"      Built {len(pairs)} forward pairs across {len(traj_records)} trajectories.")

    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, device_map="auto", trust_remote_code=True
    )
    model.eval()

    print(f"[3/4] Scoring {len(pairs)} pairs (batch_size={args.batch_size}) ...")
    t_score = time.time()
    raw_scores = score_pairs_batch(model, tokenizer, pairs, batch_size=args.batch_size, max_len=4096)
    mean_lps = [m for (_, m, _) in raw_scores]
    print(f"      Scoring finished in {time.time() - t_score:.1f}s (total {time.time() - t0:.1f}s).")

    print("[4/4] Computing comparative diagnostics ...")
    enriched = compute_all_methods_on_records(
        traj_records, mean_lps,
        suf_thresh=args.suf_thresh, ev_gain_thresh=args.ev_gain_thresh, conf_thresh=args.conf_thresh,
    )
    hp_all = [t for t in enriched if t["source"] == "hotpotqa"]
    hp_em1_m = [t for t in hp_all if t["em"] == 1 and t["num_k"] >= 2]
    hp_em0_m = [t for t in hp_all if t["em"] == 0 and t["num_k"] >= 2]
    hp_em0_all = [t for t in hp_all if t["em"] == 0]
    pq_all = [t for t in enriched if t["source"] == "popqa"]

    report = {
        "counts": {
            "hp_em1_multi": len(hp_em1_m),
            "hp_em0_multi": len(hp_em0_m),
            "hp_em0_all": len(hp_em0_all),
            "popqa_all": len(pq_all),
            "forward_pairs": len(pairs),
            "elapsed_sec": round(time.time() - t0, 2),
        },
        "test1_hp_em1_all": eval_necessity_slice(hp_em1_m),
        "test1_hp_em1_k1": eval_necessity_slice(hp_em1_m, k_filter=lambda k: k == 1),
        "test2_hp_em0_all": eval_necessity_slice(hp_em0_m),
        "test2_hp_em0_k1": eval_necessity_slice(hp_em0_m, k_filter=lambda k: k == 1),
        "test2_hp_em0_k2p": eval_necessity_slice(hp_em0_m, k_filter=lambda k: k >= 2),
        "test3_all_wrong_rescue": eval_all_wrong_rescue(hp_em0_all),
        "test4_suf_em1": eval_sufficiency_slice(hp_em1_m),
        "test4_suf_em0": eval_sufficiency_slice(hp_em0_m),
        "test5_popqa_od": eval_popqa_overdetermination(pq_all),
    }

    print_table(f"TEST 1: HotpotQA EM=1 Multi-Turn Gold-Doc Necessity (N={len(hp_em1_m)})", report["test1_hp_em1_all"])
    print_table(f"TEST 1b: HotpotQA EM=1 Hop-1 (k=1 ONLY) Gold-Doc Necessity", report["test1_hp_em1_k1"])
    print_table(f"TEST 2: HotpotQA EM=0 LOSING Multi-Turn Gold-Doc Necessity (N={len(hp_em0_m)})", report["test2_hp_em0_all"])
    print_table(f"TEST 2b: HotpotQA EM=0 LOSING Hop-1 (k=1 ONLY) Gold-Doc Necessity", report["test2_hp_em0_k1"])

    print(f"\n=== TEST 3: All-Wrong Group Rescue (EM=0 trajs with >=1 gold vs 0 gold, N={len(hp_em0_all)}) ===")
    for m in METHODS:
        s = report["test3_all_wrong_rescue"][m]
        print(f"{m:<18} | Traj-Max AUROC={s['traj_max_auroc']:.4f} | pos={s['pos_mean']:+.3f} vs neg={s['neg_mean']:+.3f}")

    print("\n=== TEST 4: Sufficiency Early-Stop Detection (Post-Gold Redundant Turns k>=2) ===")
    for split, key in [("HotpotQA EM=1", "test4_suf_em1"), ("HotpotQA EM=0", "test4_suf_em0")]:
        print(f"  [{split}]")
        for fn in ("suf_raw", "suf_gated"):
            s = report[key][fn]
            print(
                f"    {fn:<10}: Prec={s['precision']:.3f} Rec={s['recall']:.3f} F1={s['f1']:.3f} "
                f"PredRate={s['pred_rate']:.3f} (Truth={s['truth_rate']:.3f}) GapAUC={s['gap_auroc']:.4f}"
            )

    print("\n=== TEST 5: PopQA 1-Hop Overdetermination (K>=2) ===")
    p5 = report["test5_popqa_od"]
    print(
        f"  Multi={p5['n_multi']}, k=1-Sufficient={p5['n_k1_sufficient']} | "
        f"Masked(<0.15)={p5['k1_suf_masked_frac_lt_0_15']:.1%} | "
        f"U_loo_mean={p5['k1_suf_loo_mean']:.3f} -> U_od_mean={p5['k1_suf_od_mean']:.3f} | "
        f"k=1 Hit AUROC: LOO={p5['k1_hit_auroc_loo']:.4f} vs OD-Free={p5['k1_hit_auroc_od_free']:.4f} vs IGPO={p5['k1_hit_auroc_igpo']:.4f}"
    )

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"\nSaved full JSON report to {args.out_json}")


if __name__ == "__main__":
    main()
