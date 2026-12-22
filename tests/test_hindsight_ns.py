"""CPU unit tests for Zero-Annotation Hindsight Causal Necessity & Sufficiency (`hindsight_ns`)."""

import math
import os
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf
from transformers import AutoTokenizer

from verl import DataProto
from verl.trainer.ppo.hindsight_ns import (
    HINDSIGHT_NS_MODE,
    _ablate_ith_observation,
    apply_hindsight_ns_advantages,
    build_hindsight_ns_batch,
    compute_hindsight_ns_modulation,
    prepare_hindsight_ns_trajectories,
)
from verl.trainer.ppo.post_readiness import apply_post_readiness, validate_post_config

MODEL_PATH = os.environ.get(
    "EVISD_MODEL_DIR",
    str(Path(__file__).resolve().parents[1] / "models/Qwen/Qwen2.5-3B-Instruct"),
)


def _make_row(tokenizer, prompt_str, resp_str, prompt_width, resp_width):
    pad_id = tokenizer.pad_token_id
    p_ids = tokenizer.encode(prompt_str, add_special_tokens=False)
    r_ids = tokenizer.encode(resp_str, add_special_tokens=False)
    assert len(p_ids) <= prompt_width and len(r_ids) <= resp_width
    p_pad = prompt_width - len(p_ids)
    r_pad = resp_width - len(r_ids)
    inp_p = [pad_id] * p_pad + p_ids
    msk_p = [0] * p_pad + [1] * len(p_ids)
    inp_r = r_ids + [pad_id] * r_pad
    msk_r = [1] * len(r_ids) + [0] * r_pad
    return (
        torch.tensor(inp_p + inp_r, dtype=torch.long),
        torch.tensor(msk_p + msk_r, dtype=torch.long),
        torch.tensor(inp_r, dtype=torch.long),
        torch.tensor(msk_r, dtype=torch.long),
    )


def test_ablate_ith_observation():
    # Include the literal instructional placeholder `<documents> </documents>` from SEARCH_TEMPLATE!
    p3 = (
        "History where <search> </search> wrapped queries and <documents> </documents> wrapped results:\n"
        "Step 1:<documents>Doc A</documents>\n"
        "Step 2:<documents>Doc B</documents>\n"
        "Step 3:<documents>Doc C</documents>\n"
    )
    a0 = _ablate_ith_observation(p3, 0)
    a1 = _ablate_ith_observation(p3, 1)
    a2 = _ablate_ith_observation(p3, 2)
    assert "<documents></documents>" in a0 and "Doc A" not in a0 and "Doc B" in a0 and "Doc C" in a0
    assert "<documents> </documents>" in a0  # header placeholder untouched!
    assert "<documents></documents>" in a1 and "Doc B" not in a1 and "Doc A" in a1 and "Doc C" in a1
    assert "<documents></documents>" in a2 and "Doc C" not in a2 and "Doc A" in a2 and "Doc B" in a2
    assert _ablate_ith_observation(p3, 3) is None
    assert _ablate_ith_observation(p3, -1) is None


def test_hindsight_ns_end_to_end():
    tok = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
    pw, rw = 220, 64

    p0 = "<|im_start|>user\nQuestion: Where was Inception lead actor born?<|im_end|>\n<|im_start|>assistant\n"
    # Traj A (winning, K=3): good k=1, good k=2 (bridge + answer), redundant k=3 (suffix gap <= 0.15!)
    p1_a = p0 + "Step 1:<search>Inception lead</search> <documents>Doc 1: Leonardo DiCaprio stars in Inception.</documents>\n"
    p2_a = p1_a + "Step 2:<search>DiCaprio birthplace</search> <documents>Doc 2: DiCaprio was born in Los Angeles.</documents>\n"
    p3_a = p2_a + "Step 3:<search>DiCaprio born city</search> <documents>Doc 3: DiCaprio born in LA.</documents>\n"

    # Traj B (winning, K=2): weak k=1, strong k=2 (necessary!)
    p1_b = p0 + "Step 1:<search>Inception movie</search> <documents>Doc 1: Inception is a 2010 film.</documents>\n"
    p2_b = p1_b + "Step 2:<search>Inception lead born</search> <documents>Doc 2: DiCaprio born in Los Angeles.</documents>\n"

    # Traj C (winning, K=1): single-search -> must be skipped (zero multi-turn ambiguity, zero 0-doc cliff)
    p1_c = p0 + "Step 1:<search>Inception lead born</search> <documents>Doc 1: DiCaprio born in LA.</documents>\n"

    # Traj D (losing, A=-1.0, K=2): must be skipped by pre-filter (0 forward rows!)
    p1_d = p0 + "Step 1:<search>wrong query</search> <documents>Doc 1: Irrelevant.</documents>\n"
    p2_d = p1_d + "Step 2:<search>wrong query 2</search> <documents>Doc 2: Still irrelevant.</documents>\n"

    spec = [
        # (uid, traj_uid, step, source, adv_val, prompt, resp, feedback)
        ("q1", "tA", 0, "hotpotqa", +1.0, p0, "<think>1</think><search>Inception lead</search>",
         "<documents>Doc 1: Leonardo DiCaprio stars in Inception.</documents>"),
        # Duplicate row copy from adjust_batch
        ("q1", "tA", 0, "hotpotqa", +1.0, p0, "<think>1</think><search>Inception lead</search>",
         "<documents>Doc 1: Leonardo DiCaprio stars in Inception.</documents>"),
        ("q1", "tA", 1, "hotpotqa", +1.0, p1_a, "<think>2</think><search>DiCaprio birthplace</search>",
         "<documents>Doc 2: DiCaprio was born in Los Angeles.</documents>"),
        ("q1", "tA", 2, "hotpotqa", +1.0, p2_a, "<think>3</think><search>DiCaprio born city</search>",
         "<documents>Doc 3: DiCaprio born in LA.</documents>"),
        ("q1", "tA", 3, "hotpotqa", +1.0, p3_a, "<think>ans</think><answer>Los Angeles</answer>", ""),

        ("q1", "tB", 0, "hotpotqa", +1.0, p0, "<think>1</think><search>Inception movie</search>",
         "<documents>Doc 1: Inception is a 2010 film.</documents>"),
        ("q1", "tB", 1, "hotpotqa", +1.0, p1_b, "<think>2</think><search>Inception lead born</search>",
         "<documents>Doc 2: DiCaprio born in Los Angeles.</documents>"),
        ("q1", "tB", 2, "hotpotqa", +1.0, p2_b, "<think>ans</think><answer>Los Angeles</answer>", ""),

        ("q1", "tC", 0, "hotpotqa", +1.0, p0, "<think>1</think><search>Inception lead born</search>",
         "<documents>Doc 1: DiCaprio born in LA.</documents>"),
        ("q1", "tC", 1, "hotpotqa", +1.0, p1_c, "<think>ans</think><answer>Los Angeles</answer>", ""),

        ("q1", "tD", 0, "hotpotqa", -1.0, p0, "<think>1</think><search>wrong query</search>",
         "<documents>Doc 1: Irrelevant.</documents>"),
        ("q1", "tD", 1, "hotpotqa", -1.0, p1_d, "<think>2</think><search>wrong query 2</search>",
         "<documents>Doc 2: Still irrelevant.</documents>"),
        ("q1", "tD", 2, "hotpotqa", -1.0, p2_d, "<think>ans</think><answer>Wrong</answer>", ""),
    ]

    inps, amsk, resps, rmsk, advs = [], [], [], [], []
    for x in spec:
        i_id, a_m, r_id, r_m = _make_row(tok, x[5], x[6], pw, rw)
        inps.append(i_id)
        amsk.append(a_m)
        resps.append(r_id)
        rmsk.append(r_m)
        advs.append(torch.full((rw,), x[4], dtype=torch.float32) * r_m.float())

    B = len(spec)
    batch = DataProto.from_dict(
        tensors={
            "input_ids": torch.stack(inps),
            "attention_mask": torch.stack(amsk),
            "responses": torch.stack(resps),
            "response_mask": torch.stack(rmsk),
            "advantages": torch.stack(advs),
        },
        non_tensors={
            "uid": np.array([x[0] for x in spec], dtype=object),
            "traj_uid": np.array([x[1] for x in spec], dtype=object),
            "turn_step": np.array([x[2] for x in spec], dtype=object),
            "data_source": np.array([x[3] for x in spec], dtype=object),
            "search_feedback": np.array([x[7] for x in spec], dtype=object),
            "is_action_valid": np.array([True] * B, dtype=object),
        },
    )

    trajs, src_att, win_multi = prepare_hindsight_ns_trajectories(
        batch, tok, batch.batch["advantages"], nec_mode="dual_max", enable_sufficiency=True,
    )
    # Only tA (K=3) and tB (K=2) kept; tC (K=1) and tD (A=-1) skipped!
    assert win_multi == 2
    assert [t.traj_uid for t in trajs] == ["tA", "tB"]
    assert src_att["hotpotqa"] == [3, 2, 1, 2]

    hs_batch, row_map = build_hindsight_ns_batch(batch, trajs, tok)
    assert hs_batch is not None
    # Verify exact minimal row packing:
    #   tA (K=3): 1 term_f + 3 loo + 2 suf (k=2,3) + 2 bridge (only k=2!) = 8 rows
    #   tB (K=2): 1 term_f + 2 loo + 1 suf (k=2) + 0 bridge (k=2==K!) = 4 rows
    assert len(row_map) == 12
    assert (0, "br_f", 2) in row_map and (0, "br_f", 3) not in row_map
    assert (1, "br_f", 2) not in row_map

    # Construct synthetic log-probs:
    #   tA (idx 0): term_f = -0.2
    #     k=1: loo = -1.0 -> U_term = 0.8 (strong first hop!)
    #     k=2: loo = -0.3 -> U_term = 0.1, bridge br_f=-0.2, br_a=-1.1 -> U_step = 0.9 -> U_nec = max(0.9, 0.1) = 0.9!
    #          suf(k=2) = -1.5 -> Gap_2 = 1.3 > 0.15 (necessary!)
    #     k=3: loo = -0.22 -> U_term = 0.02
    #          suf(k=3) = -0.25 -> Gap_3 = 0.05 <= 0.15 (REDUNDANT post-sufficiency!)
    #   tB (idx 1): term_f = -0.2
    #     k=1: loo = -0.3 -> U_term = 0.1 (weak first hop!)
    #     k=2: loo = -1.2 -> U_term = 1.0 (strong final hop!)
    #          suf(k=2) = -1.4 -> Gap_2 = 1.2 > 0.15 (necessary!)
    lp_vals = torch.zeros((len(row_map), rw), dtype=torch.float32)

    def _set(key, val):
        r, _ = row_map[key]
        lp_vals[r, :] = val

    _set((0, "term_f", 0), -0.2)
    _set((0, "loo", 1), -1.0)
    _set((0, "loo", 2), -0.3)
    _set((0, "br_f", 2), -0.2)
    _set((0, "br_a", 2), -1.1)
    _set((0, "suf", 2), -1.5)
    _set((0, "loo", 3), -0.22)
    _set((0, "suf", 3), -0.25)

    _set((1, "term_f", 0), -0.2)
    _set((1, "loo", 1), -0.3)
    _set((1, "loo", 2), -1.2)
    _set((1, "suf", 2), -1.4)

    mod, metrics = compute_hindsight_ns_modulation(
        batch, trajs, row_map, lp_vals, src_att, win_multi,
        lambda_post=0.2, beta_post=0.45, clip_post=3.0,
        enable_sufficiency=True, suf_thresh=0.15, dedup_doc_u=True, scale_scope="global",
    )

    # 1) Exact zero covariance bias on necessity subgroup centering
    assert abs(metrics["post_readiness/hs_signed_i_nec_mean"]) < 1e-6
    assert math.isclose(metrics["post_readiness/hs_u_nec_k1_mean"], 0.45, rel_tol=1e-5)  # (0.8 + 0.1)/2
    assert math.isclose(metrics["post_readiness/hs_u_nec_k2_mean"], 0.95, rel_tol=1e-5)  # (0.9 + 1.0)/2
    assert metrics["post_readiness/hs_suf_penalized_count"] == 1.0

    # 2) k=1 unlocked: tA strong k=1 (U=0.8) gets positive boost on BOTH duplicate rows 0 & 1; tB weak k=1 (U=0.1) gets negative!
    tA_k1_cols = trajs[0].turns[0].search_columns
    tB_k1_cols = trajs[1].turns[0].search_columns
    assert mod[0, tA_k1_cols].mean().item() > 0.0
    assert torch.allclose(mod[0, tA_k1_cols], mod[1, tA_k1_cols])  # duplicate copy synced!
    assert mod[5, tB_k1_cols].mean().item() < 0.0

    # 3) k=3 redundant post-sufficiency (Gap_3 = 0.05 <= 0.15) overridden strictly to -lambda_post = -0.2!
    tA_k3_cols = trajs[0].turns[2].search_columns
    assert torch.allclose(mod[3, tA_k3_cols], torch.full((len(tA_k3_cols),), -0.2))

    # 4) Untouched rows: tC (K=1, rows 8..9), tD (A=-1, rows 10..12), and answer rows (4, 7) strictly 0.0
    for r in (4, 7, 8, 9, 10, 11, 12):
        assert torch.all(mod[r] == 0.0)

    # 5) Apply to GRPO advantages via apply_post_readiness: redundant k=3 trimmed from +1.0 -> +0.8, strong k=1 > +1.0
    new_adv = apply_post_readiness(batch.batch["advantages"], batch.batch["advantages"], mod)
    assert math.isclose(new_adv[3, tA_k3_cols[0]].item(), 0.8, rel_tol=1e-5)
    assert new_adv[0, tA_k1_cols[0]].item() > 1.0
    assert new_adv[5, tB_k1_cols[0]].item() < 1.0
    assert torch.allclose(new_adv[10], batch.batch["advantages"][10])  # losing traj untouched

    # 6) Verify `hindsight_k2p_nec_suf` (enable_k1=False): skips k=1 loo rows, keeps k>=2 nec + suf
    trajs_k2p, src_k2p, wm_k2p = prepare_hindsight_ns_trajectories(
        batch, tok, batch.batch["advantages"],
        nec_mode="dual_max", enable_k1=False, enable_necessity=True, enable_sufficiency=True,
    )
    hs_k2p, rmap_k2p = build_hindsight_ns_batch(batch, trajs_k2p, tok)
    assert hs_k2p is not None and len(rmap_k2p) == 10  # 12 - 2 (skipped k=1 loo on tA & tB)
    assert (0, "loo", 1) not in rmap_k2p and (1, "loo", 1) not in rmap_k2p
    lp_k2p = torch.zeros((len(rmap_k2p), rw), dtype=torch.float32)
    for k_key, val in [
        ((0, "term_f", 0), -0.2), ((0, "loo", 2), -0.3), ((0, "br_f", 2), -0.2), ((0, "br_a", 2), -1.1),
        ((0, "suf", 2), -1.5), ((0, "loo", 3), -0.22), ((0, "suf", 3), -0.25),
        ((1, "term_f", 0), -0.2), ((1, "loo", 2), -1.2), ((1, "suf", 2), -1.4),
    ]:
        lp_k2p[rmap_k2p[k_key][0], :] = val
    mod_k2p, m_k2p = compute_hindsight_ns_modulation(
        batch, trajs_k2p, rmap_k2p, lp_k2p, src_k2p, wm_k2p,
        lambda_post=0.2, beta_post=0.45, clip_post=3.0,
        enable_k1=False, enable_necessity=True, enable_sufficiency=True, suf_thresh=0.15,
    )
    assert torch.all(mod_k2p[0] == 0.0) and torch.all(mod_k2p[5] == 0.0)  # k=1 strictly untouched
    assert m_k2p["post_readiness/hs_u_nec_k1_mean"] == 0.0
    assert abs(m_k2p["post_readiness/hs_signed_i_nec_mean"]) < 1e-6
    assert torch.allclose(mod_k2p[3, tA_k3_cols], torch.full((len(tA_k3_cols),), -0.2))  # k=3 penalized

    # 7) Verify `hindsight_suf_only` (enable_necessity=False): packs ONLY term_f + suf rows (5 rows!)
    trajs_suf, src_suf, wm_suf = prepare_hindsight_ns_trajectories(
        batch, tok, batch.batch["advantages"],
        nec_mode="dual_max", enable_k1=False, enable_necessity=False, enable_sufficiency=True,
    )
    hs_suf, rmap_suf = build_hindsight_ns_batch(batch, trajs_suf, tok)
    assert hs_suf is not None and len(rmap_suf) == 5  # 2 term_f + 3 suf
    lp_suf = torch.zeros((len(rmap_suf), rw), dtype=torch.float32)
    for k_key, val in [
        ((0, "term_f", 0), -0.2), ((0, "suf", 2), -1.5), ((0, "suf", 3), -0.25),
        ((1, "term_f", 0), -0.2), ((1, "suf", 2), -1.4),
    ]:
        lp_suf[rmap_suf[k_key][0], :] = val
    mod_suf, m_suf = compute_hindsight_ns_modulation(
        batch, trajs_suf, rmap_suf, lp_suf, src_suf, wm_suf,
        lambda_post=0.2, beta_post=0.45, clip_post=3.0,
        enable_k1=False, enable_necessity=False, enable_sufficiency=True, suf_thresh=0.15,
    )
    assert m_suf["post_readiness/hs_suf_penalized_count"] == 1.0
    assert torch.allclose(mod_suf[3, tA_k3_cols], torch.full((len(tA_k3_cols),), -0.2))
    # Non-redundant k=2 rows (2, 6) strictly 0.0 when necessity is disabled
    assert torch.all(mod_suf[2] == 0.0) and torch.all(mod_suf[6] == 0.0)

    # 8) Verify `od_free=True` de-masks symmetric overdetermination at BOTH k*=1 (PopQA 1-hop) and k*=2 (2-hop + redundant k=3)!
    # Scenario:
    # - tB (K=2): o_1 nailed the answer (lp_suf(2) = -0.22 -> Gap_2 = 0.02 <= 0.15 => k*=1!),
    #   o_2 duplicated the answer so naive terminal LOO gives U_term(1) = -0.20 - (-0.23) = +0.03 (MASKED!).
    #   Meanwhile base 0-doc prompt lp_base = -2.80 -> exact MSP gain U_msp(1) = -0.22 - (-2.80) = +2.58!
    # - tA (K=3): o_1=hop1, o_2=hop2, o_3=redundant duplicate of o_2 (lp_suf(3) = -0.23 -> Gap_3 = 0.03 <= 0.15 => k*=2!),
    #   lp_suf(2) = -1.60 -> naive U_term(2) = 0.05 (MASKED by o_3!), exact MSP gain U_msp(2) = -0.23 - (-1.60) = +1.37!
    #   For tA's k=1 (k=1 < k*=2), U_term(1) = -0.20 - (-0.90) = +0.70 (unchanged).
    # Without od_free: tA_k1 (0.70) > tB_k1 (0.03) -> wrongly penalizes tB's perfect 1-hop Turn-1!
    # With od_free:    tB_k1 (2.58) > tA_k1 (0.70) -> properly rewards tB's 1-hop Turn-1 AND lifts tA's masked k=2!
    trajs_od, src_od, wm_od = prepare_hindsight_ns_trajectories(
        batch, tok, batch.batch["advantages"],
        nec_mode="dual_max", enable_k1=True, enable_necessity=True, enable_sufficiency=True, od_free=True,
    )
    hs_od, rmap_od = build_hindsight_ns_batch(batch, trajs_od, tok)
    assert hs_od is not None and len(rmap_od) == 14  # 12 + 2 base rows
    assert (0, "base", 0) in rmap_od and (1, "base", 0) in rmap_od
    lp_od = torch.zeros((len(rmap_od), rw), dtype=torch.float32)
    for k_key, val in [
        # tA (K=3, k*=2): o_3 masks o_2
        ((0, "term_f", 0), -0.20), ((0, "base", 0), -2.80),
        ((0, "loo", 1), -0.90),  # U_term(1)=0.70
        ((0, "loo", 2), -0.25), ((0, "br_f", 2), -0.20), ((0, "br_a", 2), -0.25),  # masked U_term(2)=U_step(2)=0.05
        ((0, "suf", 2), -1.60),  # Gap_2=1.40 > 0.15
        ((0, "loo", 3), -0.22), ((0, "suf", 3), -0.23),  # Gap_3=0.03 <= 0.15 -> k*=2! U_msp(2)=-0.23-(-1.60)=1.37!
        # tB (K=2, k*=1): o_2 masks o_1
        ((1, "term_f", 0), -0.20), ((1, "base", 0), -2.80),
        ((1, "loo", 1), -0.23),  # masked U_term(1)=0.03
        ((1, "loo", 2), -0.22), ((1, "suf", 2), -0.22),  # Gap_2=0.02 <= 0.15 -> k*=1! U_msp(1)=-0.22-(-2.80)=2.58!
    ]:
        lp_od[rmap_od[k_key][0], :] = val

    mod_no_od, _ = compute_hindsight_ns_modulation(
        batch, trajs_od, rmap_od, lp_od, src_od, wm_od,
        lambda_post=0.2, beta_post=0.45, clip_post=3.0,
        enable_k1=True, enable_necessity=True, enable_sufficiency=True, suf_thresh=0.15, od_free=False,
    )
    mod_with_od, m_od = compute_hindsight_ns_modulation(
        batch, trajs_od, rmap_od, lp_od, src_od, wm_od,
        lambda_post=0.2, beta_post=0.45, clip_post=3.0,
        enable_k1=True, enable_necessity=True, enable_sufficiency=True, suf_thresh=0.15, od_free=True,
    )
    # Without od_free: tB's Turn-1 was falsely penalized (< 0); WITH od_free: tB's Turn-1 is rewarded (> 0)!
    assert mod_no_od[5, tB_k1_cols].mean().item() < 0.0
    assert mod_with_od[5, tB_k1_cols].mean().item() > 0.0
    assert mod_with_od[0, tA_k1_cols].mean().item() < 0.0  # zero-bias conservation within (uid, k=1)
    assert abs(m_od["post_readiness/hs_signed_i_nec_mean"]) < 1e-6
    assert m_od["post_readiness/hs_od_demasked_count"] == 2.0  # both tA(k*=2) and tB(k*=1) de-masked!
    assert m_od["post_readiness/hs_od_u_lift_mean"] > 1.5
    # Both redundant turns (tA k=3 row 3, tB k=2 row 6) penalized to -lambda_post = -0.2!
    tB_k2_cols = trajs[1].turns[1].search_columns
    assert torch.allclose(mod_with_od[3, tA_k3_cols], torch.full((len(tA_k3_cols),), -0.2))
    assert torch.allclose(mod_with_od[6, tB_k2_cols], torch.full((len(tB_k2_cols),), -0.2))
    # tA's de-masked k=2 (row 2) lifted to positive (> 0) over tB's masked k=2 (0.02)!
    tA_k2_cols = trajs[0].turns[1].search_columns
    assert mod_with_od[2, tA_k2_cols].mean().item() > 0.0


def test_validate_hindsight_ns_config():
    good = OmegaConf.create({
        "algorithm": {"adv_estimator": "grpo", "evisd": {"enable": False}},
        "env": {"env_name": "search"},
        "post_readiness": {
            "enable": True, "mode": HINDSIGHT_NS_MODE,
            "lambda_post": 0.2, "beta_post": 0.45, "clip_post": 3.0,
            "hindsight_nec_mode": "dual_max", "hindsight_enable_sufficiency": True,
            "hindsight_suf_thresh": 0.15, "cf_scale_scope": "global",
        },
    })
    validate_post_config(good)

    bad = OmegaConf.create({
        "algorithm": {"adv_estimator": "grpo", "evisd": {"enable": False}},
        "env": {"env_name": "search"},
        "post_readiness": {
            "enable": True, "mode": HINDSIGHT_NS_MODE,
            "lambda_post": 0.2, "beta_post": 0.45, "clip_post": 3.0,
            "hindsight_nec_mode": "invalid_mode",
        },
    })
    try:
        validate_post_config(bad)
        raise AssertionError("Expected ValueError for invalid hindsight_nec_mode")
    except ValueError:
        pass

    bad_gold = OmegaConf.create({
        "algorithm": {"adv_estimator": "grpo", "evisd": {"enable": False}},
        "env": {"env_name": "search"},
        "post_readiness": {
            "enable": True, "mode": HINDSIGHT_NS_MODE,
            "lambda_post": 0.2, "beta_post": 0.45, "clip_post": 3.0,
            "hindsight_use_gold_answer": False,
            "hindsight_include_losing": True,
        },
    })
    try:
        validate_post_config(bad_gold)
        raise AssertionError("Expected ValueError when include_losing=True without use_gold_answer=True")
    except ValueError:
        pass


def test_unified_y_star_all_regimes():
    """Verify unified y*-anchored Hindsight NS across ALL regimes:
    - Losing trajectories (A < 0, including timeout without <answer>): protects evidence-finding hop, deepens junk hop
    - Single-search K=1 trajectories: included via exact 1-doc LOO
    - All-wrong hard groups (A == 0, R <= 0): rescued ONLY when max U >= aw_min_u, exact zero-mean
    - All-wrong pure-junk groups (max U < aw_min_u) and all-correct groups (A == 0, R > 0): strictly 0.0
    """
    tok = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
    pw, rw = 256, 48

    def _p(docs):
        hist = " ".join(f"Step {i+1}: <search> q{i+1} </search> <documents> {d} </documents>" for i, d in enumerate(docs))
        return f"Question: alpha beta {hist}"

    def _r_search(q):
        return f"<think> think </think> <search> {q} </search>"

    def _r_ans(a):
        return f"<think> done </think> <answer> {a} </answer>"

    rows_spec = []

    def add_row(uid, tuid, step, p_text, r_text, fb, adv, ep_r, target="paris", q="Where is Eiffel?"):
        rows_spec.append((uid, tuid, step, p_text, r_text, fb, adv, ep_r, target, q))

    # 1) Mixed group q_mix: 2 losing K=2 trajs (one answers wrong, one TIMES OUT with NO <answer>!) + 2 winning K=1 trajs
    # Losing traj L1 (has <answer> wrong, retrieved good gold doc on k=1!)
    add_row("q_mix", "L1", 0, _p([]), _r_search("good hop"), "<documents> gold france </documents>", -1.0, 0.0)
    add_row("q_mix", "L1", 1, _p(["gold france"]), _r_search("bad hop2"), "<documents> noise two </documents>", -1.0, 0.0)
    add_row("q_mix", "L1", 2, _p(["gold france", "noise two"]), _r_ans("london"), "", -1.0, 0.0)
    # Losing traj L2 (TIMEOUT: 2 searches, NO <answer> turn! Junk doc on k=1, good doc on k=2)
    add_row("q_mix", "L2", 0, _p([]), _r_search("junk hop"), "<documents> junk one </documents>", -1.0, 0.0)
    add_row("q_mix", "L2", 1, _p(["junk one"]), _r_search("gold hop2"), "<documents> gold paris </documents>", -1.0, 0.0)
    # Two winning K=1 trajs W1 (good doc) & W2 (weak doc)
    add_row("q_mix", "W1", 0, _p([]), _r_search("exact entity"), "<documents> eiffel paris </documents>", +1.0, 1.0)
    add_row("q_mix", "W1", 1, _p(["eiffel paris"]), _r_ans("paris"), "", +1.0, 1.0)
    add_row("q_mix", "W2", 0, _p([]), _r_search("vague entity"), "<documents> vague europe </documents>", +1.0, 1.0)
    add_row("q_mix", "W2", 1, _p(["vague europe"]), _r_ans("paris"), "", +1.0, 1.0)

    # 2) All-wrong hard group q_aw_good (A=0, ep_r=0): AW1 finds gold doc (U=1.5), AW2 misses (U=0.05) -> RESCUED!
    add_row("q_aw_good", "AW1", 0, _p([]), _r_search("smart q"), "<documents> gold clue </documents>", 0.0, 0.0)
    add_row("q_aw_good", "AW1", 1, _p(["gold clue"]), _r_ans("wrong"), "", 0.0, 0.0)
    add_row("q_aw_good", "AW2", 0, _p([]), _r_search("dumb q"), "<documents> trash text </documents>", 0.0, 0.0)
    add_row("q_aw_good", "AW2", 1, _p(["trash text"]), _r_ans("wrong"), "", 0.0, 0.0)

    # 3) All-wrong pure-junk group q_aw_junk (A=0, ep_r=0): max U = 0.20 < 0.50 -> STAYS 0.0!
    add_row("q_aw_junk", "AJ1", 0, _p([]), _r_search("junk a"), "<documents> noise a </documents>", 0.0, 0.0)
    add_row("q_aw_junk", "AJ1", 1, _p(["noise a"]), _r_ans("wrong"), "", 0.0, 0.0)
    add_row("q_aw_junk", "AJ2", 0, _p([]), _r_search("junk b"), "<documents> noise b </documents>", 0.0, 0.0)
    add_row("q_aw_junk", "AJ2", 1, _p(["noise b"]), _r_ans("wrong"), "", 0.0, 0.0)

    # 4) All-correct group q_all_corr (A=0, ep_r=1.0): NEVER rescued / stays 0.0!
    add_row("q_all_corr", "AC1", 0, _p([]), _r_search("easy a"), "<documents> easy doc a </documents>", 0.0, 1.0)
    add_row("q_all_corr", "AC1", 1, _p(["easy doc a"]), _r_ans("paris"), "", 0.0, 1.0)
    add_row("q_all_corr", "AC2", 0, _p([]), _r_search("easy b"), "<documents> easy doc b </documents>", 0.0, 1.0)
    add_row("q_all_corr", "AC2", 1, _p(["easy doc b"]), _r_ans("paris"), "", 0.0, 1.0)

    N = len(rows_spec)
    in_ids = torch.zeros((N, pw + rw), dtype=torch.long)
    attn = torch.zeros((N, pw + rw), dtype=torch.long)
    resps = torch.zeros((N, rw), dtype=torch.long)
    rmask = torch.zeros((N, rw), dtype=torch.long)
    advs = torch.zeros((N, rw), dtype=torch.float32)

    for idx, (_, _, _, p_t, r_t, _, a_val, _, _, _) in enumerate(rows_spec):
        p_ids = tok.encode(p_t, add_special_tokens=False)
        r_ids = tok.encode(r_t, add_special_tokens=False)
        pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
        in_ids[idx, :] = pad_id
        resps[idx, :] = pad_id
        in_ids[idx, pw - len(p_ids):pw] = torch.tensor(p_ids)
        attn[idx, pw - len(p_ids):pw] = 1
        in_ids[idx, pw:pw + len(r_ids)] = torch.tensor(r_ids)
        attn[idx, pw:pw + len(r_ids)] = 1
        resps[idx, :len(r_ids)] = torch.tensor(r_ids)
        rmask[idx, :len(r_ids)] = 1
        advs[idx, :len(r_ids)] = a_val

    batch = DataProto.from_dict(
        tensors={"input_ids": in_ids, "attention_mask": attn, "responses": resps, "response_mask": rmask, "advantages": advs},
        non_tensors={
            "uid": np.array([x[0] for x in rows_spec], dtype=object),
            "traj_uid": np.array([x[1] for x in rows_spec], dtype=object),
            "turn_step": np.array([x[2] for x in rows_spec], dtype=object),
            "search_feedback": np.array([x[5] for x in rows_spec], dtype=object),
            "is_action_valid": np.array([True] * N, dtype=object),
            "data_source": np.array(["hotpotqa"] * N, dtype=object),
            "episode_rewards": np.array([x[7] for x in rows_spec], dtype=np.float32),
            "env_kwargs": np.array([{"question": x[9], "ground_truth": {"target": [x[8]]}} for x in rows_spec], dtype=object),
        },
    )

    trajs, src_att, wm = prepare_hindsight_ns_trajectories(
        batch, tok, advs,
        nec_mode="dual_max", enable_k1=True, enable_necessity=True, enable_sufficiency=True,
        od_free=True, use_gold_answer=True, include_losing=True, include_k1_trajs=True, all_wrong_rescue=True,
    )
    # Expected 8 eligible trajs: L1, L2 (timeout!), W1, W2, AW1, AW2, AJ1, AJ2 (AC1 & AC2 excluded because ep_r=1.0!)
    t_by_id = {t.traj_uid: (idx, t) for idx, t in enumerate(trajs)}
    assert set(t_by_id.keys()) == {"L1", "L2", "W1", "W2", "AW1", "AW2", "AJ1", "AJ2"}, f"got {set(t_by_id.keys())}"
    assert t_by_id["L1"][1].regime == -1 and t_by_id["L2"][1].regime == -1
    assert t_by_id["W1"][1].regime == 1 and t_by_id["W2"][1].regime == 1
    assert t_by_id["AW1"][1].regime == 0 and t_by_id["AJ1"][1].regime == 0

    hs_batch, rmap = build_hindsight_ns_batch(batch, trajs, tok)
    assert hs_batch is not None
    # Verify NO suf/base/br rows created for losing or all-wrong trajs!
    for tid in ("L1", "L2", "AW1", "AW2", "AJ1", "AJ2"):
        slot = t_by_id[tid][0]
        assert (slot, "base", 0) not in rmap
        assert (slot, "suf", 2) not in rmap

    lp = torch.zeros((len(rmap), rw), dtype=torch.float32)

    def set_lp(tid, kind, k, val):
        slot = t_by_id[tid][0]
        lp[rmap[(slot, kind, k)][0], :] = val

    # L1: k=1 good (U=1.8), k=2 junk (U=0.05); L2 (timeout): k=1 junk (U=0.05), k=2 good (U=1.6)
    set_lp("L1", "term_f", 0, -0.4); set_lp("L1", "loo", 1, -2.2); set_lp("L1", "loo", 2, -0.45)
    set_lp("L2", "term_f", 0, -0.5); set_lp("L2", "loo", 1, -0.55); set_lp("L2", "loo", 2, -2.1)
    # W1 (K=1): U=2.0; W2 (K=1): U=0.2
    set_lp("W1", "term_f", 0, -0.2); set_lp("W1", "loo", 1, -2.2)
    set_lp("W2", "term_f", 0, -0.5); set_lp("W2", "loo", 1, -0.7)
    # AW1 finds real y* evidence (U=1.5 >= 0.50), AW2 misses (U=0.05) -> RESCUED!
    set_lp("AW1", "term_f", 0, -0.5); set_lp("AW1", "loo", 1, -2.0)
    set_lp("AW2", "term_f", 0, -2.5); set_lp("AW2", "loo", 1, -2.55)
    # AJ1 & AJ2 both junk (max U = 0.20 < 0.50) -> NOT rescued!
    set_lp("AJ1", "term_f", 0, -2.4); set_lp("AJ1", "loo", 1, -2.6)
    set_lp("AJ2", "term_f", 0, -2.5); set_lp("AJ2", "loo", 1, -2.55)

    mod, aw_adv, m = compute_hindsight_ns_modulation(
        batch, trajs, rmap, lp, src_att, wm,
        lambda_post=0.2, beta_post=0.45, clip_post=3.0,
        enable_k1=True, enable_necessity=True, enable_sufficiency=True,
        suf_thresh=0.15, od_free=True, all_wrong_rescue=True, aw_lambda=0.15, aw_min_u=0.50,
        return_aw_adv=True,
    )
    new_adv = apply_hindsight_ns_advantages(advs, advs, mod, aw_adv)

    # 1) Exact zero covariance bias across EVERY regime (+1, -1, 0)!
    assert abs(m["post_readiness/hs_signed_i_nec_win_mean"]) < 1e-6
    assert abs(m["post_readiness/hs_signed_i_nec_lose_mean"]) < 1e-6
    assert abs(m["post_readiness/hs_signed_i_nec_aw_mean"]) < 1e-6
    assert m["post_readiness/hs_aw_active_groups"] == 1.0  # ONLY q_aw_good, NOT q_aw_junk or q_all_corr!

    # 2) Losing trajectories (A=-1.0): L1's good k=1 PROTECTED (> -1.0, < 0.0), L2's junk k=1 BLAMED (< -1.0)!
    l1_k1_cols = t_by_id["L1"][1].turns[0].search_columns
    l2_k1_cols = t_by_id["L2"][1].turns[0].search_columns
    l2_k2_cols = t_by_id["L2"][1].turns[1].search_columns
    assert -1.0 < new_adv[0, l1_k1_cols[0]].item() < 0.0
    assert new_adv[3, l2_k1_cols[0]].item() < -1.0
    assert -1.0 < new_adv[4, l2_k2_cols[0]].item() < 0.0  # L2 timeout k=2 good hop protected!

    # 3) Winning K=1 trajectories: W1 boosted > 1.0, W2 trimmed < 1.0
    w1_cols = t_by_id["W1"][1].turns[0].search_columns
    w2_cols = t_by_id["W2"][1].turns[0].search_columns
    assert new_adv[5, w1_cols[0]].item() > 1.0
    assert 0.0 < new_adv[7, w2_cols[0]].item() < 1.0

    # 4) All-wrong rescue: AW1 > 0 (<= 0.15), AW2 < 0 (>= -0.15), exact opposite signs; AJ1/AJ2/AC1/AC2 strictly 0.0!
    aw1_cols = t_by_id["AW1"][1].turns[0].search_columns
    aw2_cols = t_by_id["AW2"][1].turns[0].search_columns
    assert 0.0 < new_adv[9, aw1_cols[0]].item() <= 0.15
    assert -0.15 <= new_adv[11, aw2_cols[0]].item() < 0.0
    assert math.isclose(new_adv[9, aw1_cols[0]].item() + new_adv[11, aw2_cols[0]].item(), 0.0, abs_tol=1e-6)
    for untouched_row in (13, 14, 15, 16, 17, 18, 19, 20):
        assert torch.all(new_adv[untouched_row] == 0.0)


if __name__ == "__main__":
    test_ablate_ith_observation()
    test_hindsight_ns_end_to_end()
    test_validate_hindsight_ns_config()
    test_unified_y_star_all_regimes()
    print("ALL test_hindsight_ns CHECKS PASSED!")
