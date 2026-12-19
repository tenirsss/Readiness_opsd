"""Unit tests for Dual Self-Interventional EviSD (Ex-Post Counterfactual Tool Attribution `cf_attr_poe`)."""

import math
import os
from pathlib import Path
import numpy as np
import torch
from omegaconf import OmegaConf
from transformers import AutoTokenizer

from verl import DataProto
from verl.trainer.ppo.evisd_utils import (
    apply_evisd_advantage_modulation,
    apply_tr_is_advantage_modulation,
    validate_pre_config,
)
from verl.trainer.ppo.post_readiness import (
    CF_ATTR_POE_MODE,
    CF_ATTR_TRAJ_POE_MODE,
    _ablate_last_observation,
    build_counterfactual_batch,
    compute_cf_attr_log_odds,
    compute_cf_attr_traj_log_odds,
    post_enabled,
    prepare_counterfactual_pairs,
    validate_post_config,
)

MODEL_PATH = os.environ.get(
    "EVISD_MODEL_DIR",
    str(Path(__file__).resolve().parents[1] / "models/Qwen/Qwen2.5-3B-Instruct"),
)


def test_ablate_last_observation():
    p2 = (
        "<|im_start|>user\nStep 1:<search>first q</search> <documents>Doc 1: Alpha</documents>\n"
        "Step 2:<search>second q</search> <documents>Doc 2: Beta</documents>\n<|im_end|>\n<|im_start|>assistant\n"
    )
    abl = _ablate_last_observation(p2)
    assert abl is not None
    assert "<documents>Doc 1: Alpha</documents>" in abl
    assert "<documents></documents>" in abl
    assert "Doc 2: Beta" not in abl
    assert "<|im_start|>user" in abl and "<|im_start|>assistant\n" in abl

    assert _ablate_last_observation("no docs here") is None
    assert _ablate_last_observation("<documents>   </documents>") is None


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


def test_prepare_build_and_compute_cf_attr():
    tok = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
    pw, rw = 160, 64

    # Two rollouts of the same question uid="q1" (traj A and traj B), plus one duplicate row from adjust_batch,
    # plus one truncated rollout traj C ending on search with no next turn.
    p0 = "<|im_start|>user\nQuestion: Where was director of Ronnie Rocket born?<|im_end|>\n<|im_start|>assistant\n"
    p1_a = (
        "<|im_start|>user\nStep 1:<search>director of Ronnie Rocket</search> "
        "<documents>Doc 1: David Lynch directed Ronnie Rocket.</documents>\n<|im_end|>\n<|im_start|>assistant\n"
    )
    p2_a = (
        "<|im_start|>user\nStep 1:<search>director of Ronnie Rocket</search> "
        "<documents>Doc 1: David Lynch directed Ronnie Rocket.</documents>\n"
        "Step 2:<search>Where was David Lynch born</search> "
        "<documents>Doc 1: David Lynch was born in Missoula, Montana.</documents>\n<|im_end|>\n<|im_start|>assistant\n"
    )
    p1_b = (
        "<|im_start|>user\nStep 1:<search>Where was director of Ronnie Rocket born</search> "
        "<documents>Doc 1: Rocket Gibraltar by Daniel Petrie.</documents>\n<|im_end|>\n<|im_start|>assistant\n"
    )

    spec = [
        # (uid, traj_uid, step, source, prompt, resp, feedback)
        ("q1", "tA", 0, "hotpotqa", p0, "<think>find dir</think><search>director of Ronnie Rocket</search>",
         "<documents>Doc 1: David Lynch directed Ronnie Rocket.</documents>"),
        # Duplicate copy of (tA, step 0) as produced by adjust_batch
        ("q1", "tA", 0, "hotpotqa", p0, "<think>find dir</think><search>director of Ronnie Rocket</search>",
         "<documents>Doc 1: David Lynch directed Ronnie Rocket.</documents>"),
        ("q1", "tA", 1, "hotpotqa", p1_a, "<think>David Lynch</think><search>Where was David Lynch born</search>",
         "<documents>Doc 1: David Lynch was born in Missoula, Montana.</documents>"),
        ("q1", "tA", 2, "hotpotqa", p2_a, "<think>Missoula</think><answer>Missoula, Montana</answer>", ""),
        ("q1", "tB", 0, "hotpotqa", p0, "<think>copy</think><search>Where was director of Ronnie Rocket born</search>",
         "<documents>Doc 1: Rocket Gibraltar by Daniel Petrie.</documents>"),
        ("q1", "tB", 1, "hotpotqa", p1_b, "<think>Petrie</think><answer>New Orleans</answer>", ""),
        # Unfollowed search turn at end of traj C (should be skipped cleanly)
        ("q2", "tC", 0, "nq", p0, "<think>try</think><search>some nq query</search>",
         "<documents>Doc 1: something</documents>"),
    ]

    inps, attns, resps, rmasks = [], [], [], []
    for _, _, _, _, pr, rs, _ in spec:
        i, a, r, m = _make_row(tok, pr, rs, pw, rw)
        inps.append(i); attns.append(a); resps.append(r); rmasks.append(m)

    B = len(spec)
    old_lp = torch.full((B, rw), -0.5, dtype=torch.float32)
    batch = DataProto.from_dict(
        tensors={
            "input_ids": torch.stack(inps),
            "attention_mask": torch.stack(attns),
            "responses": torch.stack(resps),
            "response_mask": torch.stack(rmasks),
            "old_log_probs": old_lp,
        },
        non_tensors={
            "uid": np.array([x[0] for x in spec], dtype=object),
            "traj_uid": np.array([x[1] for x in spec], dtype=object),
            "turn_step": np.array([x[2] for x in spec], dtype=np.int64),
            "data_source": np.array([x[3] for x in spec], dtype=object),
            "is_action_valid": np.array([True] * B, dtype=bool),
            "search_feedback": np.array([x[6] for x in spec], dtype=object),
        },
    )

    pairs, attempted, src_att = prepare_counterfactual_pairs(batch, tok)
    # tA has 2 followed searches (step 0 -> step 1, step 1 -> step 2), tB has 1 (step 0 -> step 1), tC has 0 followed
    assert attempted == 4, f"Expected 4 attempted search turns, got {attempted}"
    assert len(pairs) == 3, f"Expected 3 valid pairs, got {len(pairs)}"

    # Verify duplicate rows of (tA, step 0) are both captured
    p_tA_k1 = next(p for p in pairs if p.search_k == 1 and 0 in p.search_rows)
    assert p_tA_k1.search_rows == [0, 1]
    assert p_tA_k1.next_row == 2

    # Verify step 2 ablation preserved step 1 doc!
    p_tA_k2 = next(p for p in pairs if p.search_k == 2)
    decoded_cf_k2 = tok.decode(p_tA_k2.ablated_prompt_ids, skip_special_tokens=False)
    assert "David Lynch directed Ronnie Rocket" in decoded_cf_k2
    assert "Missoula, Montana" not in decoded_cf_k2
    assert "<documents></documents>" in decoded_cf_k2

    cf_batch = build_counterfactual_batch(batch, pairs, tok)
    assert cf_batch is not None
    assert cf_batch.batch["input_ids"].shape == (3, pw + rw)
    assert cf_batch.batch["attention_mask"].shape == (3, pw + rw)
    assert cf_batch.batch["position_ids"].shape == (3, pw + rw)
    assert (cf_batch.batch["attention_mask"].sum(dim=-1) > 0).all()

    # Construct synthetic cf_log_probs so U(tA, k=1) = +0.50, U(tB, k=1) = +0.10, U(tA, k=2) = +0.40
    # Remember old_lp = -0.50 everywhere, so cf_lp = -0.50 - U gives mean(old_lp - cf_lp) = U
    u_targets = []
    for p in pairs:
        if p.search_k == 1 and 0 in p.search_rows:
            u_targets.append(0.50)
        elif p.search_k == 2:
            u_targets.append(0.40)
        else:
            u_targets.append(0.10)
    cf_lp = torch.stack([torch.full((rw,), -0.5 - u, dtype=torch.float32) for u in u_targets])

    log_odds, metrics = compute_cf_attr_log_odds(batch, pairs, cf_lp, attempted, src_att, beta_post=0.45, clip_post=3.0)
    assert log_odds.shape == (B, rw)

    # For (q1, k=1): vals=[0.50, 0.10], mean=0.30, sigma_k1=0.20 => z=[+1.0, -1.0] => I_post=[+0.45, -0.45]
    assert torch.allclose(log_odds[0, p_tA_k1.search_columns], torch.tensor(0.45), atol=1e-4)
    # Duplicate row 1 must match row 0 identically!
    assert torch.allclose(log_odds[1], log_odds[0])
    p_tB_k1 = next(p for p in pairs if p.search_k == 1 and 4 in p.search_rows)
    assert torch.allclose(log_odds[4, p_tB_k1.search_columns], torch.tensor(-0.45), atol=1e-4)
    # Single-element group (q1, k=2) must be 0.0!
    assert torch.all(log_odds[2] == 0.0)
    # Unfollowed search row 6 must be 0.0!
    assert torch.all(log_odds[6] == 0.0)

    # Shift + scale invariance check on k=1
    cf_lp_shifted = torch.stack([torch.full((rw,), -0.5 - (3.0 * u + 1.7), dtype=torch.float32) for u in u_targets])
    log_odds_ss, _ = compute_cf_attr_log_odds(batch, pairs, cf_lp_shifted, attempted, src_att, beta_post=0.45, clip_post=3.0)
    assert torch.allclose(log_odds, log_odds_ss, atol=1e-4)

    assert math.isclose(metrics["post_readiness/cf_i_post_k1_abs_mean"], 0.45, rel_tol=1e-4)
    assert math.isclose(metrics["post_readiness/valid_turn_ratio"], 0.75, rel_tol=1e-4)

    # Verify fusion with apply_evisd_advantage_modulation preserves empty_gap & works on NQ (delta=0)
    adv = torch.ones((B, rw), dtype=torch.float32)
    s_lp = torch.zeros((B, rw), dtype=torch.float32)
    t_lp = torch.zeros((B, rw), dtype=torch.float32)
    mod_mask = torch.zeros((B, rw), dtype=torch.float32)
    mod_mask[0, p_tA_k1.search_columns] = 1.0
    policy = torch.zeros((B, 1), dtype=torch.int8)
    policy[0, 0] = -1  # empty_gap on row 0 -> MUST force score = -1.0 despite I_post = +0.45!
    new_adv, _ = apply_evisd_advantage_modulation(
        adv, s_lp, t_lp, batch.batch["response_mask"].float(),
        modulation_mask=mod_mask, beta=5.0, evisd_lambda=0.2,
        search_score_policy=policy, post_log_odds=log_odds,
    )
    assert torch.allclose(new_adv[0, p_tA_k1.search_columns], torch.tensor(0.8), atol=1e-5)
    # On row 4 (unannotated, delta=0, policy=0), I_post=-0.45 must activate seamlessly!
    expected_row4 = 1.0 + 0.2 * math.tanh(-0.45)
    assert torch.allclose(new_adv[4, p_tB_k1.search_columns], torch.tensor(expected_row4), atol=1e-5)


def test_validate_cf_attr_config():
    cfg = OmegaConf.create({
        "algorithm": {"adv_estimator": "grpo", "use_kl_in_reward": False,
                      "evisd": {"enable": True, "enable_teacher": True, "lambda": 0.2}},
        "actor_rollout_ref": {"actor": {"use_kl_loss": False, "strategy": "fsdp"}, "model": {}, "ref": {}},
        "env": {"env_name": "search"},
        "post_readiness": {"enable": True, "mode": CF_ATTR_POE_MODE, "beta_post": 0.45, "clip_post": 3.0, "lambda_post": 0.2},
    })
    assert post_enabled(cfg)
    validate_post_config(cfg)  # succeeds even WITHOUT KL ref!

    bad = OmegaConf.merge(cfg, {"post_readiness": {"beta_post": -0.1}})
    try:
        validate_post_config(bad)
        raise AssertionError("Expected ValueError for negative beta_post")
    except ValueError:
        pass

    cfg_traj = OmegaConf.merge(cfg, {"post_readiness": {"mode": CF_ATTR_TRAJ_POE_MODE}})
    assert post_enabled(cfg_traj) is True
    validate_post_config(cfg_traj)

    for valid_scope in ("uid_k", "uid_k_outcome", "uid_k_pos_only"):
        validate_post_config(OmegaConf.merge(cfg, {"post_readiness": {"cf_center_scope": valid_scope}}))
    bad_scope = OmegaConf.merge(cfg, {"post_readiness": {"cf_center_scope": "invalid_scope"}})
    try:
        validate_post_config(bad_scope)
        raise AssertionError("Expected ValueError for invalid cf_center_scope")
    except ValueError:
        pass

    for valid_scale in ("per_step", "global"):
        validate_post_config(OmegaConf.merge(cfg, {"post_readiness": {"cf_scale_scope": valid_scale}}))
    bad_scale = OmegaConf.merge(cfg, {"post_readiness": {"cf_scale_scope": "invalid_scale"}})
    try:
        validate_post_config(bad_scale)
        raise AssertionError("Expected ValueError for invalid cf_scale_scope")
    except ValueError:
        pass


def test_cf_attr_traj_poe_within_trajectory():
    tok = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=False)
    pw, rw = 160, 48

    # Traj 1 (t1, hotpotqa, K=3): turn0 effective (U=0.50), turn1 duplicate (U=0.02), turn2 effective (U=0.48)
    # Traj 2 (t2, nq, K=2): equal utility turns (U=0.40, U=0.40) -> MUST get 0.0 (no noise amplification!)
    # Traj 3 (t3, nq, K=1): single-search trajectory (U=0.90) -> MUST get strictly 0.0 (zero turn-count bias!)
    spec = [
        # t1 (rows 0..4, with duplicate copy of step 0 at row 1)
        ("q1", "t1", 0, "hotpotqa", "Q: county of Tim DuBois?\n", "<think>s1</think><search>Tim DuBois</search>", "<documents>Born in Southwest City, Missouri.</documents>"),
        ("q1", "t1", 0, "hotpotqa", "Q: county of Tim DuBois?\n", "<think>s1</think><search>Tim DuBois</search>", "<documents>Born in Southwest City, Missouri.</documents>"),
        ("q1", "t1", 1, "hotpotqa", "Q: county?\n<documents>Born in Southwest City, Missouri.</documents>\n", "<think>s2</think><search>Tim DuBois born</search>", "<documents>Born in Southwest City, Missouri.</documents>"),
        ("q1", "t1", 2, "hotpotqa", "Q: county?\n<documents>Born in Southwest City, Missouri.</documents>\n<documents>Born in Southwest City, Missouri.</documents>\n", "<think>s3</think><search>Southwest City Missouri county</search>", "<documents>Southwest City is in McDonald County.</documents>"),
        ("q1", "t1", 3, "hotpotqa", "Q: county?\n<documents>Southwest City is in McDonald County.</documents>\n", "<think>done</think><answer>McDonald County</answer>", ""),
        # t2 (rows 5..7, K=2 equal utility)
        ("q2", "t2", 0, "nq", "Q: test2?\n", "<think>a</think><search>alpha</search>", "<documents>Doc A</documents>"),
        ("q2", "t2", 1, "nq", "Q: test2?\n<documents>Doc A</documents>\n", "<think>b</think><search>beta</search>", "<documents>Doc B</documents>"),
        ("q2", "t2", 2, "nq", "Q: test2?\n<documents>Doc A</documents>\n<documents>Doc B</documents>\n", "<think>c</think><answer>AB</answer>", ""),
        # t3 (rows 8..9, K=1 single search)
        ("q3", "t3", 0, "nq", "Q: test3?\n", "<think>x</think><search>gamma</search>", "<documents>Doc G</documents>"),
        ("q3", "t3", 1, "nq", "Q: test3?\n<documents>Doc G</documents>\n", "<think>y</think><answer>G</answer>", ""),
    ]

    inps, attns, resps, rmasks = [], [], [], []
    for _, _, _, _, pr, rs, _ in spec:
        i, a, r, m = _make_row(tok, pr, rs, pw, rw)
        inps.append(i); attns.append(a); resps.append(r); rmasks.append(m)

    B = len(spec)
    old_lp = torch.full((B, rw), -0.5, dtype=torch.float32)
    batch = DataProto.from_dict(
        tensors={
            "input_ids": torch.stack(inps),
            "attention_mask": torch.stack(attns),
            "responses": torch.stack(resps),
            "response_mask": torch.stack(rmasks),
            "old_log_probs": old_lp,
        },
        non_tensors={
            "uid": np.array([x[0] for x in spec], dtype=object),
            "traj_uid": np.array([x[1] for x in spec], dtype=object),
            "turn_step": np.array([x[2] for x in spec], dtype=np.int64),
            "data_source": np.array([x[3] for x in spec], dtype=object),
            "is_action_valid": np.array([True] * B, dtype=bool),
            "search_feedback": np.array([x[6] for x in spec], dtype=object),
        },
    )

    pairs, attempted, src_att = prepare_counterfactual_pairs(batch, tok)
    assert len(pairs) == 6  # t1: 3, t2: 2, t3: 1
    u_map = {
        ("t1", 1): 0.50,
        ("t1", 2): 0.02,
        ("t1", 3): 0.48,
        ("t2", 1): 0.40,
        ("t2", 2): 0.40,
        ("t3", 1): 0.90,
    }
    cf_lp = torch.stack([
        torch.full((rw,), -0.5 - u_map[(p.traj_uid, p.search_k)], dtype=torch.float32)
        for p in pairs
    ])

    log_odds, metrics = compute_cf_attr_traj_log_odds(
        batch, pairs, cf_lp, attempted, src_att, beta_post=0.45, clip_post=3.0
    )
    assert log_odds.shape == (B, rw)

    p_t1_1 = next(p for p in pairs if p.traj_uid == "t1" and p.search_k == 1)
    p_t1_2 = next(p for p in pairs if p.traj_uid == "t1" and p.search_k == 2)
    p_t1_3 = next(p for p in pairs if p.traj_uid == "t1" and p.search_k == 3)

    v1 = log_odds[0, p_t1_1.search_columns[0]].item()
    v2 = log_odds[2, p_t1_2.search_columns[0]].item()
    v3 = log_odds[3, p_t1_3.search_columns[0]].item()

    # Effective turns strictly positive, duplicate turn strongly negative, exact zero-sum within t1!
    assert v1 > 0.0 and v3 > 0.0 and v2 < 0.0
    assert v1 > v3 > v2
    assert abs(v1 + v2 + v3) < 1e-5, f"Expected zero-sum within trajectory, got {v1 + v2 + v3}"
    # Duplicate row 1 matches row 0 identically
    assert torch.allclose(log_odds[1], log_odds[0])
    # Answer row 4 untouched
    assert torch.all(log_odds[4] == 0.0)
    # Equal-utility trajectory t2 gets strictly 0.0 (no noise amplification!)
    assert torch.all(log_odds[5] == 0.0) and torch.all(log_odds[6] == 0.0)
    # Single-search trajectory t3 strictly 0.0 (zero turn-count bias!)
    assert torch.all(log_odds[8] == 0.0) and torch.all(log_odds[9] == 0.0)
    # Metrics sanity
    assert abs(metrics["post_readiness/cf_active_traj_ratio"] - 2.0 / 3.0) < 1e-6
    assert abs(metrics["post_readiness/cf_single_turn_traj_ratio"] - 1.0 / 3.0) < 1e-6

    # Verify integration with apply_evisd_advantage_modulation:
    # - empty_gap (-1) overrides even positive post_log_odds
    # - bounded within +/- lambda * |A|
    adv = torch.ones((B, rw), dtype=torch.float32)
    stu_lp = old_lp.clone()
    tea_lp = old_lp.clone()  # zero pre gap
    mod_mask = torch.zeros((B, rw), dtype=torch.float32)
    policy = torch.zeros((B, rw), dtype=torch.float32)
    policy[0, p_t1_1.search_columns] = -1.0  # empty_gap on row 0
    new_adv, _ = apply_evisd_advantage_modulation(
        advantages=adv,
        student_log_probs=stu_lp,
        teacher_log_probs=tea_lp,
        response_mask=batch.batch["response_mask"].float(),
        modulation_mask=mod_mask,
        beta=5.0,
        evisd_lambda=0.2,
        search_score_policy=policy,
        post_log_odds=log_odds,
    )
    # Row 0 empty_gap strictly gets 1.0 - 0.2 = 0.8 despite positive v1
    assert torch.allclose(new_adv[0, p_t1_1.search_columns], torch.tensor(0.8), atol=1e-5)
    # Row 2 duplicate turn gets suppressed (< 1.0)
    assert (new_adv[2, p_t1_2.search_columns] < 1.0).all()
    # Row 3 effective turn gets boosted (> 1.0)
    assert (new_adv[3, p_t1_3.search_columns] > 1.0).all()
    # Row 8 single-search trajectory completely unchanged (== 1.0)
    assert torch.allclose(new_adv[8, batch.batch["response_mask"][8].bool()], torch.tensor(1.0), atol=1e-6)


def test_cf_attr_k2p_and_same_doc_dedup():
    tok = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=False)
    pw, rw = 160, 48

    # Question q1 (contrast group at k=2):
    #   t1, t2 retrieve identical good doc A at k=2 (with whitespace diff, different raw U=0.50 vs 0.30 -> pooled 0.40)
    #   t3 retrieves duplicate/bad doc B at k=2 (raw U=0.04)
    # Question q2 (all-identical-doc group at k=2):
    #   t4, t5 retrieve exact same doc C at k=2 with different raw U=0.60 vs 0.10 -> MUST get strictly 0.0!
    # Also all k=1 turns MUST be skipped when enable_k1=False!
    spec = [
        # q1, t1 (rows 0..2)
        ("q1", "t1", 0, "hotpotqa", "Q: q1?\n", "<think>a</think><search>s1</search>", "<documents>Doc 1</documents>"),
        ("q1", "t1", 1, "hotpotqa", "Q: q1?\n<documents>Doc 1</documents>\n", "<think>b</think><search>good q</search>", "<documents>Doc   Good A</documents>"),
        ("q1", "t1", 2, "hotpotqa", "Q: q1?\n<documents>Doc 1</documents>\n<documents>Doc   Good A</documents>\n", "<think>c</think><answer>A</answer>", ""),
        # q1, t2 (rows 3..5) - same doc A with different whitespace
        ("q1", "t2", 0, "hotpotqa", "Q: q1?\n", "<think>a</think><search>s1</search>", "<documents>Doc 1</documents>"),
        ("q1", "t2", 1, "hotpotqa", "Q: q1?\n<documents>Doc 1</documents>\n", "<think>b</think><search>good q2</search>", "<documents>Doc Good A</documents>"),
        ("q1", "t2", 2, "hotpotqa", "Q: q1?\n<documents>Doc 1</documents>\n<documents>Doc Good A</documents>\n", "<think>c</think><answer>A</answer>", ""),
        # q1, t3 (rows 6..8) - bad/duplicate doc B
        ("q1", "t3", 0, "hotpotqa", "Q: q1?\n", "<think>a</think><search>s1</search>", "<documents>Doc 1</documents>"),
        ("q1", "t3", 1, "hotpotqa", "Q: q1?\n<documents>Doc 1</documents>\n", "<think>b</think><search>dup q</search>", "<documents>Doc 1</documents>"),
        ("q1", "t3", 2, "hotpotqa", "Q: q1?\n<documents>Doc 1</documents>\n<documents>Doc 1</documents>\n", "<think>c</think><answer>X</answer>", ""),
        # q2, t4 (rows 9..11) - same doc C as t5
        ("q2", "t4", 0, "nq", "Q: q2?\n", "<think>a</think><search>s2</search>", "<documents>Doc 2</documents>"),
        ("q2", "t4", 1, "nq", "Q: q2?\n<documents>Doc 2</documents>\n", "<think>b</think><search>same q</search>", "<documents>Doc Same C</documents>"),
        ("q2", "t4", 2, "nq", "Q: q2?\n<documents>Doc 2</documents>\n<documents>Doc Same C</documents>\n", "<think>c</think><answer>C</answer>", ""),
        # q2, t5 (rows 12..14) - exact same doc C as t4
        ("q2", "t5", 0, "nq", "Q: q2?\n", "<think>a</think><search>s2</search>", "<documents>Doc 2</documents>"),
        ("q2", "t5", 1, "nq", "Q: q2?\n<documents>Doc 2</documents>\n", "<think>b</think><search>same q</search>", "<documents>Doc Same C</documents>"),
        ("q2", "t5", 2, "nq", "Q: q2?\n<documents>Doc 2</documents>\n<documents>Doc Same C</documents>\n", "<think>c</think><answer>C</answer>", ""),
    ]

    inps, attns, resps, rmasks = [], [], [], []
    for _, _, _, _, pr, rs, _ in spec:
        i, a, r, m = _make_row(tok, pr, rs, pw, rw)
        inps.append(i); attns.append(a); resps.append(r); rmasks.append(m)

    B = len(spec)
    old_lp = torch.full((B, rw), -0.5, dtype=torch.float32)
    batch = DataProto.from_dict(
        tensors={
            "input_ids": torch.stack(inps),
            "attention_mask": torch.stack(attns),
            "responses": torch.stack(resps),
            "response_mask": torch.stack(rmasks),
            "old_log_probs": old_lp,
        },
        non_tensors={
            "uid": np.array([x[0] for x in spec], dtype=object),
            "traj_uid": np.array([x[1] for x in spec], dtype=object),
            "turn_step": np.array([x[2] for x in spec], dtype=np.int64),
            "data_source": np.array([x[3] for x in spec], dtype=object),
            "is_action_valid": np.array([True] * B, dtype=bool),
            "search_feedback": np.array([x[6] for x in spec], dtype=object),
        },
    )

    pairs, attempted, src_att = prepare_counterfactual_pairs(batch, tok, enable_k1=False)
    # Only the 5 k=2 turns should be prepared (all 5 k=1 turns skipped!)
    assert len(pairs) == 5, f"Expected 5 k>=2 pairs, got {len(pairs)}"
    assert all(p.search_k == 2 for p in pairs)
    assert attempted == 5

    u_map = {"t1": 0.50, "t2": 0.30, "t3": 0.04, "t4": 0.60, "t5": 0.10}
    cf_lp = torch.stack([torch.full((rw,), -0.5 - u_map[p.traj_uid], dtype=torch.float32) for p in pairs])

    log_odds, metrics = compute_cf_attr_log_odds(
        batch, pairs, cf_lp, attempted, src_att,
        beta_post=0.45, clip_post=3.0, enable_k1=False, dedup_doc_u=True,
    )
    # All k=1 rows (0, 3, 6, 9, 12) MUST be strictly zero
    for k1_row in (0, 3, 6, 9, 12):
        assert torch.all(log_odds[k1_row] == 0.0)
    # q2 all-identical-doc rows (10, 13) MUST be strictly zero despite raw U=0.60 vs 0.10!
    assert torch.all(log_odds[10] == 0.0) and torch.all(log_odds[13] == 0.0)

    # q1: t1 (row 1) and t2 (row 4) retrieved same doc A -> MUST get IDENTICAL positive I_post!
    p_t1 = next(p for p in pairs if p.traj_uid == "t1")
    p_t2 = next(p for p in pairs if p.traj_uid == "t2")
    p_t3 = next(p for p in pairs if p.traj_uid == "t3")
    v1 = log_odds[1, p_t1.search_columns[0]].item()
    v2 = log_odds[4, p_t2.search_columns[0]].item()
    v3 = log_odds[7, p_t3.search_columns[0]].item()
    assert math.isclose(v1, v2, rel_tol=1e-6), f"Same doc A should match: {v1} vs {v2}"
    assert v1 > 0.0 and v3 < 0.0
    assert abs(v1 + v2 + v3) < 1e-5, f"Expected zero-sum within q1, got {v1 + v2 + v3}"

    assert metrics["post_readiness/cf_i_post_k1_abs_mean"] == 0.0
    assert math.isclose(metrics["post_readiness/cf_dedup_same_doc_group_ratio"], 0.5, rel_tol=1e-6)
    assert math.isclose(metrics["post_readiness/cf_dedup_contrast_group_ratio"], 0.5, rel_tol=1e-6)
    assert math.isclose(metrics["post_readiness/valid_turn_ratio"], 1.0, rel_tol=1e-6)

    # Empty pairs edge case (e.g. step 1 with no k>=2 searches yet)
    empty_lo, empty_m = compute_cf_attr_log_odds(
        batch, [], None, 0, {"nq": [1]}, beta_post=0.45, clip_post=3.0, enable_k1=False, dedup_doc_u=True,
    )
    assert torch.all(empty_lo == 0.0)
    assert all(math.isfinite(v) for v in empty_m.values())


def test_cf_attr_direct_action_and_outcome_signed():
    tok = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=False)
    pw, rw = 192, 64

    # Verify BPE boundary cleanliness between DIRECT_ACT_SHELL and <search>/<answer>
    shell = "<think>\n\n</think>\n"
    for act in ["<search>Where is David Lynch born?</search>", "<answer>Missoula, Montana</answer>"]:
        assert tok.encode(shell + act, add_special_tokens=False) == (
            tok.encode(shell, add_special_tokens=False) + tok.encode(act, add_special_tokens=False)
        ), f"Unexpected BPE merge across shell/action boundary for {act}"

    # 4 rollouts of same question q1 at k=2 (2 correct A=+1.5, 2 wrong A=-1.5):
    #   t1 (A=+1.5): helpful doc -> high U_direct = 0.80 -> MUST get boosted (> +1.5)!
    #   t2 (A=+1.5): duplicate doc -> low U_direct = 0.05 -> MUST get discounted (< +1.5)!
    #   t3 (A=-1.5): poison doc (hijacked wrong answer) -> high U_direct = 0.85 -> MUST be HEAVILY PENALIZED (< -1.5)!
    #   t4 (A=-1.5): irrelevant/low-impact doc -> low U_direct = 0.05 -> less penalized (> -1.5, still strongly negative)!
    # Also test frontier-style turn 2+ response WITHOUT <think> tags (pure reasoning + <answer>)!
    spec = [
        # t1 (rows 0..2): standard <think>...</think>\n<answer>
        ("q1", "t1", 0, "hotpotqa", "Q: q1?\n", "<think>s1</think><search>s1</search>", "<documents>Doc 1</documents>"),
        ("q1", "t1", 1, "hotpotqa", "Q: q1?\n<documents>Doc 1</documents>\n", "<think>s2</think><search>good q</search>", "<documents>Doc Good</documents>"),
        ("q1", "t1", 2, "hotpotqa", "Q: q1?\n<documents>Doc 1</documents>\n<documents>Doc Good</documents>\n",
         "<think>Long verbose reasoning quoting Doc Good in detail.</think>\n<answer>Missoula, Montana</answer>", ""),
        # t2 (rows 3..5): frontier-style omitted <think> tag
        ("q1", "t2", 0, "hotpotqa", "Q: q1?\n", "<think>s1</think><search>s1</search>", "<documents>Doc 1</documents>"),
        ("q1", "t2", 1, "hotpotqa", "Q: q1?\n<documents>Doc 1</documents>\n", "<think>s2</think><search>dup q</search>", "<documents>Doc 1</documents>"),
        ("q1", "t2", 2, "hotpotqa", "Q: q1?\n<documents>Doc 1</documents>\n<documents>Doc 1</documents>\n",
         "Reasoning without think tag.\n<answer>Missoula, Montana</answer>", ""),
        # t3 (rows 6..8): wrong trajectory hijacked by poison doc
        ("q1", "t3", 0, "hotpotqa", "Q: q1?\n", "<think>s1</think><search>s1</search>", "<documents>Doc 1</documents>"),
        ("q1", "t3", 1, "hotpotqa", "Q: q1?\n<documents>Doc 1</documents>\n", "<think>s2</think><search>poison q</search>", "<documents>Doc Poison</documents>"),
        ("q1", "t3", 2, "hotpotqa", "Q: q1?\n<documents>Doc 1</documents>\n<documents>Doc Poison</documents>\n",
         "<think>According to Doc Poison...</think>\n<answer>Wrong City</answer>", ""),
        # t4 (rows 9..11): wrong trajectory with irrelevant doc
        ("q1", "t4", 0, "hotpotqa", "Q: q1?\n", "<think>s1</think><search>s1</search>", "<documents>Doc 1</documents>"),
        ("q1", "t4", 1, "hotpotqa", "Q: q1?\n<documents>Doc 1</documents>\n", "<think>s2</think><search>noise q</search>", "<documents>Doc Noise</documents>"),
        ("q1", "t4", 2, "hotpotqa", "Q: q1?\n<documents>Doc 1</documents>\n<documents>Doc Noise</documents>\n",
         "<think>No useful info.</think>\n<answer>Random Guess</answer>", ""),
    ]

    inps, attns, resps, rmasks = [], [], [], []
    for _, _, _, _, pr, rs, _ in spec:
        i, a, r, m = _make_row(tok, pr, rs, pw, rw)
        inps.append(i); attns.append(a); resps.append(r); rmasks.append(m)

    B = len(spec)
    old_lp = torch.full((B, rw), -0.5, dtype=torch.float32)
    batch = DataProto.from_dict(
        tensors={
            "input_ids": torch.stack(inps),
            "attention_mask": torch.stack(attns),
            "responses": torch.stack(resps),
            "response_mask": torch.stack(rmasks),
            "old_log_probs": old_lp,
        },
        non_tensors={
            "uid": np.array([x[0] for x in spec], dtype=object),
            "traj_uid": np.array([x[1] for x in spec], dtype=object),
            "turn_step": np.array([x[2] for x in spec], dtype=np.int64),
            "data_source": np.array([x[3] for x in spec], dtype=object),
            "is_action_valid": np.array([True] * B, dtype=bool),
            "search_feedback": np.array([x[6] for x in spec], dtype=object),
        },
    )

    pairs, attempted, src_att = prepare_counterfactual_pairs(batch, tok, enable_k1=False, direct_action=True)
    assert len(pairs) == 4, f"Expected 4 k=2 direct-action pairs, got {len(pairs)}"
    for p in pairs:
        assert p.factual_prompt_ids is not None and p.direct_action_ids is not None
        dec_f = tok.decode(p.factual_prompt_ids, skip_special_tokens=False)
        dec_a = tok.decode(p.ablated_prompt_ids, skip_special_tokens=False)
        dec_act = tok.decode(p.direct_action_ids, skip_special_tokens=False)
        assert dec_f.endswith(shell) and dec_a.endswith(shell)
        assert "<documents></documents>" in dec_a
        assert "<documents>Doc 1</documents>" in dec_a  # earlier k=1 doc preserved!
        assert dec_act.startswith("<answer>") and dec_act.endswith("</answer>")
        assert "Long verbose reasoning" not in dec_act and "According to Doc Poison" not in dec_act

    cf_batch = build_counterfactual_batch(batch, pairs, tok, direct_action=True)
    assert cf_batch is not None
    # Packed as 2 rows per pair (factual + counterfactual)
    assert cf_batch.batch["input_ids"].shape == (8, pw + rw)
    assert cf_batch.batch["responses"].shape == (8, rw)

    u_map = {"t1": 0.80, "t2": 0.05, "t3": 0.85, "t4": 0.05}
    cf_rows = []
    for p in pairs:
        u = u_map[p.traj_uid]
        cf_rows.append(torch.full((rw,), -0.2, dtype=torch.float32))       # factual
        cf_rows.append(torch.full((rw,), -0.2 - u, dtype=torch.float32))   # counterfactual
    cf_lp = torch.stack(cf_rows)

    log_odds, metrics = compute_cf_attr_log_odds(
        batch, pairs, cf_lp, attempted, src_att,
        beta_post=0.45, clip_post=3.0, enable_k1=False, dedup_doc_u=True, direct_action=True,
    )
    assert metrics["post_readiness/cf_direct_action_len_mean"] > 0.0
    assert metrics["post_readiness/cf_i_post_k1_abs_mean"] == 0.0

    # Build GRPO advantages: t1, t2 correct (+1.5), t3, t4 wrong (-1.5)
    adv = torch.zeros((B, rw), dtype=torch.float32)
    adv[0:6] = 1.5
    adv[6:12] = -1.5
    s_lp = torch.zeros((B, rw), dtype=torch.float32)
    t_lp = torch.zeros((B, rw), dtype=torch.float32)  # zero pre gap to isolate signed I_post
    mod_mask = torch.zeros((B, rw), dtype=torch.float32)
    policy = torch.zeros((B, 1), dtype=torch.int8)

    new_adv, _ = apply_evisd_advantage_modulation(
        advantages=adv,
        student_log_probs=s_lp,
        teacher_log_probs=t_lp,
        response_mask=batch.batch["response_mask"].float(),
        modulation_mask=mod_mask,
        beta=5.0,
        evisd_lambda=0.2,
        search_score_policy=policy,
        post_log_odds=log_odds,
        sign_post_by_adv=True,
    )

    p1 = next(p for p in pairs if p.traj_uid == "t1")
    p2 = next(p for p in pairs if p.traj_uid == "t2")
    p3 = next(p for p in pairs if p.traj_uid == "t3")
    p4 = next(p for p in pairs if p.traj_uid == "t4")

    a1 = new_adv[1, p1.search_columns[0]].item()   # Correct + Helpful
    a2 = new_adv[4, p2.search_columns[0]].item()   # Correct + Duplicate
    a3 = new_adv[7, p3.search_columns[0]].item()   # Wrong + Poison
    a4 = new_adv[10, p4.search_columns[0]].item()  # Wrong + Low-impact

    # Exact required causal ordering:
    # Correct+Helpful > +1.5 > Correct+Duplicate >> Wrong+Low-impact > -1.5 > Wrong+Poison!
    assert a1 > 1.5 > a2 > 0.0, f"Expected a1 > 1.5 > a2 > 0, got a1={a1}, a2={a2}"
    assert 0.0 > a4 > -1.5 > a3, f"Expected 0 > a4 > -1.5 > a3 (poison heavily penalized!), got a4={a4}, a3={a3}"
    # Verify k=1 rows untouched
    for k1_row in (0, 3, 6, 9):
        m = batch.batch["response_mask"][k1_row].bool()
        assert torch.allclose(new_adv[k1_row, m], adv[k1_row, m], atol=1e-6)

    # Verify empty_gap (-1) STILL overrides even when sign_post_by_adv=True
    policy_eg = torch.zeros((B, 1), dtype=torch.int8)
    policy_eg[1, 0] = -1  # empty_gap on t1 (correct + helpful)
    new_adv_eg, _ = apply_evisd_advantage_modulation(
        advantages=adv, student_log_probs=s_lp, teacher_log_probs=t_lp,
        response_mask=batch.batch["response_mask"].float(),
        modulation_mask=mod_mask, beta=5.0, evisd_lambda=0.2,
        search_score_policy=policy_eg, post_log_odds=log_odds, sign_post_by_adv=True,
    )
    assert torch.allclose(new_adv_eg[1, p1.search_columns], torch.tensor(1.5 - 0.2 * 1.5), atol=1e-5)


def test_cf_attr_within_outcome_zero_covariance_bias():
    """Verify uid_k_outcome and uid_k_pos_only eliminate the Cov(sign(A), U) > 0 positive bias."""
    tok = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=False)
    pw, rw = 192, 64

    # Strongly outcome-correlated U_direct at k=2 (exact failure mode observed in step_100 NQ groups):
    #   t1, t2 (correct, A=+1.0): U_direct = 0.85, 0.65 (both above mixed mean 0.425!)
    #   t3, t4 (wrong,   A=-1.0): U_direct = 0.15, 0.05 (both below mixed mean 0.425!)
    spec = [
        ("q1", "t1", 0, "nq", "Q: q1?\n", "<think>a</think><search>s1</search>", "<documents>Doc 1</documents>"),
        ("q1", "t1", 1, "nq", "Q: q1?\n<documents>Doc 1</documents>\n", "<think>b</think><search>q good 1</search>", "<documents>Doc G1</documents>"),
        ("q1", "t1", 2, "nq", "Q: q1?\n<documents>Doc 1</documents>\n<documents>Doc G1</documents>\n", "<think>c</think><answer>Ans</answer>", ""),
        ("q1", "t2", 0, "nq", "Q: q1?\n", "<think>a</think><search>s1</search>", "<documents>Doc 1</documents>"),
        ("q1", "t2", 1, "nq", "Q: q1?\n<documents>Doc 1</documents>\n", "<think>b</think><search>q good 2</search>", "<documents>Doc G2</documents>"),
        ("q1", "t2", 2, "nq", "Q: q1?\n<documents>Doc 1</documents>\n<documents>Doc G2</documents>\n", "<think>c</think><answer>Ans</answer>", ""),
        ("q1", "t3", 0, "nq", "Q: q1?\n", "<think>a</think><search>s1</search>", "<documents>Doc 1</documents>"),
        ("q1", "t3", 1, "nq", "Q: q1?\n<documents>Doc 1</documents>\n", "<think>b</think><search>q bad 1</search>", "<documents>Doc B1</documents>"),
        ("q1", "t3", 2, "nq", "Q: q1?\n<documents>Doc 1</documents>\n<documents>Doc B1</documents>\n", "<think>c</think><answer>Wrong1</answer>", ""),
        ("q1", "t4", 0, "nq", "Q: q1?\n", "<think>a</think><search>s1</search>", "<documents>Doc 1</documents>"),
        ("q1", "t4", 1, "nq", "Q: q1?\n<documents>Doc 1</documents>\n", "<think>b</think><search>q bad 2</search>", "<documents>Doc B2</documents>"),
        ("q1", "t4", 2, "nq", "Q: q1?\n<documents>Doc 1</documents>\n<documents>Doc B2</documents>\n", "<think>c</think><answer>Wrong2</answer>", ""),
    ]

    inps, attns, resps, rmasks = [], [], [], []
    for _, _, _, _, pr, rs, _ in spec:
        i, a, r, m = _make_row(tok, pr, rs, pw, rw)
        inps.append(i); attns.append(a); resps.append(r); rmasks.append(m)

    B = len(spec)
    old_lp = torch.full((B, rw), -0.5, dtype=torch.float32)
    batch = DataProto.from_dict(
        tensors={
            "input_ids": torch.stack(inps),
            "attention_mask": torch.stack(attns),
            "responses": torch.stack(resps),
            "response_mask": torch.stack(rmasks),
            "old_log_probs": old_lp,
        },
        non_tensors={
            "uid": np.array([x[0] for x in spec], dtype=object),
            "traj_uid": np.array([x[1] for x in spec], dtype=object),
            "turn_step": np.array([x[2] for x in spec], dtype=np.int64),
            "data_source": np.array([x[3] for x in spec], dtype=object),
            "is_action_valid": np.array([True] * B, dtype=bool),
            "search_feedback": np.array([x[6] for x in spec], dtype=object),
        },
    )

    pairs, attempted, src_att = prepare_counterfactual_pairs(batch, tok, enable_k1=False, direct_action=True)
    u_map = {"t1": 0.85, "t2": 0.65, "t3": 0.15, "t4": 0.05}
    cf_rows = []
    for p in pairs:
        u = u_map[p.traj_uid]
        cf_rows.append(torch.full((rw,), -0.2, dtype=torch.float32))
        cf_rows.append(torch.full((rw,), -0.2 - u, dtype=torch.float32))
    cf_lp = torch.stack(cf_rows)

    adv = torch.zeros((B, rw), dtype=torch.float32)
    adv[0:6] = 1.0
    adv[6:12] = -1.0
    zeros = torch.zeros((B, rw), dtype=torch.float32)

    p1 = next(p for p in pairs if p.traj_uid == "t1")
    p2 = next(p for p in pairs if p.traj_uid == "t2")
    p3 = next(p for p in pairs if p.traj_uid == "t3")
    p4 = next(p for p in pairs if p.traj_uid == "t4")

    # 1) Legacy mixed uid_k: reproduces the exact covariance positive bias (all 4 get positive signed I_post!)
    lo_mix, m_mix = compute_cf_attr_log_odds(
        batch, pairs, cf_lp, attempted, src_att,
        beta_post=0.45, clip_post=3.0, enable_k1=False, dedup_doc_u=True,
        direct_action=True, center_scope="uid_k", advantages=adv,
    )
    assert m_mix["post_readiness/cf_signed_i_post_mean"] > 0.30

    # 2) uid_k_outcome: exact zero signed mean within both A>0 and A<0 subgroups!
    lo_out, m_out = compute_cf_attr_log_odds(
        batch, pairs, cf_lp, attempted, src_att,
        beta_post=0.45, clip_post=3.0, enable_k1=False, dedup_doc_u=True,
        direct_action=True, center_scope="uid_k_outcome", advantages=adv,
    )
    assert abs(m_out["post_readiness/cf_signed_i_post_mean"]) < 1e-6
    assert math.isclose(m_out["post_readiness/cf_pos_subgroup_ratio"], 1.0, rel_tol=1e-6)
    assert math.isclose(m_out["post_readiness/cf_neg_subgroup_ratio"], 1.0, rel_tol=1e-6)
    new_out, _ = apply_evisd_advantage_modulation(
        advantages=adv, student_log_probs=zeros, teacher_log_probs=zeros,
        response_mask=batch.batch["response_mask"].float(), modulation_mask=zeros,
        beta=5.0, evisd_lambda=0.2, post_log_odds=lo_out, sign_post_by_adv=True,
    )
    a1 = new_out[1, p1.search_columns[0]].item()
    a2 = new_out[4, p2.search_columns[0]].item()
    a3 = new_out[7, p3.search_columns[0]].item()
    a4 = new_out[10, p4.search_columns[0]].item()
    assert a1 > 1.0 > a2 > 0.0 and 0.0 > a4 > -1.0 > a3
    assert abs((a1 - 1.0) + (a2 - 1.0)) < 1e-5  # zero-sum within A>0
    assert abs((a3 + 1.0) + (a4 + 1.0)) < 1e-5  # zero-sum within A<0

    # 3) uid_k_pos_only: zero covariance bias AND strictly zero perturbation on A<0 rollouts!
    lo_pos, m_pos = compute_cf_attr_log_odds(
        batch, pairs, cf_lp, attempted, src_att,
        beta_post=0.45, clip_post=3.0, enable_k1=False, dedup_doc_u=True,
        direct_action=True, center_scope="uid_k_pos_only", advantages=adv,
    )
    assert abs(m_pos["post_readiness/cf_signed_i_post_mean"]) < 1e-6
    assert math.isclose(m_pos["post_readiness/cf_pos_subgroup_ratio"], 1.0, rel_tol=1e-6)
    assert m_pos["post_readiness/cf_neg_subgroup_ratio"] == 0.0
    assert torch.all(lo_pos[7] == 0.0) and torch.all(lo_pos[10] == 0.0)
    new_pos, _ = apply_evisd_advantage_modulation(
        advantages=adv, student_log_probs=zeros, teacher_log_probs=zeros,
        response_mask=batch.batch["response_mask"].float(), modulation_mask=zeros,
        beta=5.0, evisd_lambda=0.2, post_log_odds=lo_pos, sign_post_by_adv=True,
    )
    b1 = new_pos[1, p1.search_columns[0]].item()
    b2 = new_pos[4, p2.search_columns[0]].item()
    b3 = new_pos[7, p3.search_columns[0]].item()
    b4 = new_pos[10, p4.search_columns[0]].item()
    assert b1 > 1.0 > b2 > 0.0
    assert abs((b1 - 1.0) + (b2 - 1.0)) < 1e-5
    assert math.isclose(b3, -1.0, abs_tol=1e-6) and math.isclose(b4, -1.0, abs_tol=1e-6)


def test_cf_attr_global_sigma_and_unannotated_only():
    """Verify:
    1) scale_scope='global' eliminates late-turn (k=3) std amplification without hardcoding max_k;
    2) unannotated_only=True skips annotated HotpotQA rows (both via privilege_stats and metadata fallback)
       so ex-ante Frontier and ex-post CF operate on strictly non-overlapping regimes.
    """
    from verl.trainer.ppo.teacher_privilege import Selection

    tok = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=False)
    pw, rw = 192, 64

    # Annotated question q_ann (HotpotQA, 2 winning rollouts at k=2) -> MUST be skipped when unannotated_only=True
    # Unannotated question q_un (NQ, 2 winning rollouts with k=2 large spread + k=3 tiny spread)
    spec = [
        # q_ann, t_a1 (rows 0..2)
        ("q_ann", "t_a1", 0, "hotpotqa", "Q: ann?\n", "<think>a</think><search>s1</search>", "<documents>D1</documents>"),
        ("q_ann", "t_a1", 1, "hotpotqa", "Q: ann?\n<documents>D1</documents>\n", "<think>b</think><search>ann q1</search>", "<documents>DA1</documents>"),
        ("q_ann", "t_a1", 2, "hotpotqa", "Q: ann?\n<documents>D1</documents>\n<documents>DA1</documents>\n", "<think>c</think><answer>A1</answer>", ""),
        # q_ann, t_a2 (rows 3..5)
        ("q_ann", "t_a2", 0, "hotpotqa", "Q: ann?\n", "<think>a</think><search>s1</search>", "<documents>D1</documents>"),
        ("q_ann", "t_a2", 1, "hotpotqa", "Q: ann?\n<documents>D1</documents>\n", "<think>b</think><search>ann q2</search>", "<documents>DA2</documents>"),
        ("q_ann", "t_a2", 2, "hotpotqa", "Q: ann?\n<documents>D1</documents>\n<documents>DA2</documents>\n", "<think>c</think><answer>A1</answer>", ""),
        # q_un, t_u1 (rows 6..9): k=1, k=2 (U=0.90), k=3 (U=0.12), answer
        ("q_un", "t_u1", 0, "nq", "Q: un?\n", "<think>a</think><search>u1</search>", "<documents>U1</documents>"),
        ("q_un", "t_u1", 1, "nq", "Q: un?\n<documents>U1</documents>\n", "<think>b</think><search>u2 good</search>", "<documents>UG2</documents>"),
        ("q_un", "t_u1", 2, "nq", "Q: un?\n<documents>U1</documents>\n<documents>UG2</documents>\n", "<think>c</think><search>u3 tiny hi</search>", "<documents>UT3A</documents>"),
        ("q_un", "t_u1", 3, "nq", "Q: un?\n<documents>U1</documents>\n<documents>UG2</documents>\n<documents>UT3A</documents>\n", "<think>d</think><answer>U</answer>", ""),
        # q_un, t_u2 (rows 10..13): k=1, k=2 (U=0.10), k=3 (U=0.08), answer
        ("q_un", "t_u2", 0, "nq", "Q: un?\n", "<think>a</think><search>u1</search>", "<documents>U1</documents>"),
        ("q_un", "t_u2", 1, "nq", "Q: un?\n<documents>U1</documents>\n", "<think>b</think><search>u2 weak</search>", "<documents>UW2</documents>"),
        ("q_un", "t_u2", 2, "nq", "Q: un?\n<documents>U1</documents>\n<documents>UW2</documents>\n", "<think>c</think><search>u3 tiny lo</search>", "<documents>UT3B</documents>"),
        ("q_un", "t_u2", 3, "nq", "Q: un?\n<documents>U1</documents>\n<documents>UW2</documents>\n<documents>UT3B</documents>\n", "<think>d</think><answer>U</answer>", ""),
    ]

    inps, attns, resps, rmasks = [], [], [], []
    for _, _, _, _, pr, rs, _ in spec:
        i, a, r, m = _make_row(tok, pr, rs, pw, rw)
        inps.append(i); attns.append(a); resps.append(r); rmasks.append(m)

    B = len(spec)
    ann_meta = {
        "supporting_facts": {"title": ["DocA"], "sent_id": [0]},
        "context": {"title": ["DocA"], "sentences": [["DocA is gold."]]},
    }
    metadata = np.array([ann_meta if x[0] == "q_ann" else {} for x in spec], dtype=object)
    batch = DataProto.from_dict(
        tensors={
            "input_ids": torch.stack(inps),
            "attention_mask": torch.stack(attns),
            "responses": torch.stack(resps),
            "response_mask": torch.stack(rmasks),
            "old_log_probs": torch.full((B, rw), -0.5, dtype=torch.float32),
        },
        non_tensors={
            "uid": np.array([x[0] for x in spec], dtype=object),
            "traj_uid": np.array([x[1] for x in spec], dtype=object),
            "turn_step": np.array([x[2] for x in spec], dtype=np.int64),
            "data_source": np.array([x[3] for x in spec], dtype=object),
            "is_action_valid": np.array([True] * B, dtype=bool),
            "search_feedback": np.array([x[6] for x in spec], dtype=object),
            "metadata": metadata,
        },
    )

    # 1) Metadata fallback: unannotated_only=True skips all q_ann rows, keeps only q_un k=2,3 (4 pairs)
    pairs_meta, att_meta, src_meta = prepare_counterfactual_pairs(
        batch, tok, enable_k1=False, direct_action=True, unannotated_only=True,
    )
    assert len(pairs_meta) == 4 and all(p.uid == "q_un" for p in pairs_meta)
    assert att_meta == 4
    assert src_meta["hotpotqa"] == [2, 2] and src_meta["nq"] == [3, 3]

    # 2) Explicit privilege_stats path matches metadata path identically
    priv = [
        Selection("", 1.0, 1.0, 1.0, False, False, False, x[2], has_evidence=(x[0] == "q_ann"))
        for x in spec
    ]
    pairs_priv, att_priv, src_priv = prepare_counterfactual_pairs(
        batch, tok, enable_k1=False, direct_action=True, unannotated_only=True, privilege_stats=priv,
    )
    assert len(pairs_priv) == 4 and all(p.uid == "q_un" for p in pairs_priv)
    assert att_priv == 4

    # Build synthetic direct-action log-probs: k=2 spread 0.80 (0.90 vs 0.10), k=3 spread 0.04 (0.12 vs 0.08)
    u_map = {("t_u1", 2): 0.90, ("t_u2", 2): 0.10, ("t_u1", 3): 0.12, ("t_u2", 3): 0.08}
    cf_rows = []
    for p in pairs_priv:
        u = u_map[(p.traj_uid, p.search_k)]
        cf_rows.append(torch.full((rw,), -0.2, dtype=torch.float32))
        cf_rows.append(torch.full((rw,), -0.2 - u, dtype=torch.float32))
    cf_lp = torch.stack(cf_rows)
    adv = torch.ones((B, rw), dtype=torch.float32)

    # Legacy per_step amplifies tiny k=3 spread (0.04) to exact same magnitude as k=2 spread (0.80)!
    lo_step, m_step = compute_cf_attr_log_odds(
        batch, pairs_priv, cf_lp, att_priv, src_priv,
        beta_post=0.45, clip_post=3.0, enable_k1=False, dedup_doc_u=True,
        direct_action=True, center_scope="uid_k_pos_only", advantages=adv, scale_scope="per_step",
    )
    assert math.isclose(m_step["post_readiness/cf_i_post_k3_abs_mean"], m_step["post_readiness/cf_i_post_k2_abs_mean"], rel_tol=1e-4)

    # Global scale naturally shrinks tiny k=3 spread by 20x (0.04 / 0.80 = 1/20) with ZERO hardcoded max_k!
    lo_glob, m_glob = compute_cf_attr_log_odds(
        batch, pairs_priv, cf_lp, att_priv, src_priv,
        beta_post=0.45, clip_post=3.0, enable_k1=False, dedup_doc_u=True,
        direct_action=True, center_scope="uid_k_pos_only", advantages=adv, scale_scope="global",
    )
    assert m_glob["post_readiness/cf_global_sigma"] > 0.0
    assert abs(m_glob["post_readiness/cf_signed_i_post_mean"]) < 1e-6
    ratio_k3_k2 = m_glob["post_readiness/cf_i_post_k3_abs_mean"] / m_glob["post_readiness/cf_i_post_k2_abs_mean"]
    assert math.isclose(ratio_k3_k2, 0.04 / 0.80, rel_tol=1e-4), f"Expected 1/20 decay, got {ratio_k3_k2}"
    # Annotated HotpotQA rows (0..5) strictly untouched (0.0)
    assert torch.all(lo_glob[0:6] == 0.0)
    assert math.isclose(m_glob["post_readiness/valid_turn_ratio"], 1.0, rel_tol=1e-6)


def test_oracle_silence_gating():
    """Verify closed-form Oracle Silence Gating: s = tanh(a + exp(-|a|/tau) * b)."""
    # 4 tokens on 1 winning trajectory (A = +1.0):
    #   tok 0: unannotated / neutral (delta=0.0 -> a=0.0), b=+0.8 -> gate=1.0 -> tanh(0.8)
    #   tok 1: strong negative oracle (delta=-0.6 -> a=-3.0), b=+1.0 -> gate=exp(-3) -> stays strongly negative!
    #   tok 2: moderate oracle (delta=+0.2 -> a=+1.0), b=-0.5 -> gate=exp(-1) -> a + exp(-1)*(-0.5)
    #   tok 3: empty_gap row override -> strictly -1.0 even with positive b
    adv = torch.tensor([[1.0, 1.0, 1.0], [1.0, 1.0, 1.0]], dtype=torch.float32)
    student_lp = torch.zeros_like(adv)
    teacher_lp = torch.tensor([[0.0, -0.6, 0.2], [0.0, 0.0, 0.0]], dtype=torch.float32)
    resp_mask = torch.ones_like(adv)
    mod_mask = torch.ones_like(adv)
    post_lo = torch.tensor([[0.8, 1.0, -0.5], [1.2, 1.2, 1.2]], dtype=torch.float32)
    policy = torch.tensor([[1], [-1]], dtype=torch.int8)

    # 1) Legacy silence_gate_tau=0.0 matches exact tanh(a + b)
    new_legacy, m_legacy = apply_evisd_advantage_modulation(
        adv, student_lp, teacher_lp, resp_mask, mod_mask,
        beta=5.0, evisd_lambda=0.2, search_score_policy=policy,
        post_log_odds=post_lo, sign_post_by_adv=True, silence_gate_tau=0.0,
    )
    assert "evisd/silence_gate_mean" not in m_legacy
    assert math.isclose(new_legacy[0, 1].item(), 1.0 + 0.2 * math.tanh(-3.0 + 1.0), rel_tol=1e-5)

    # 2) Oracle Silence Gating with tau=1.0
    tau = 1.0
    new_soft, m_soft = apply_evisd_advantage_modulation(
        adv, student_lp, teacher_lp, resp_mask, mod_mask,
        beta=5.0, evisd_lambda=0.2, search_score_policy=policy,
        post_log_odds=post_lo, sign_post_by_adv=True, silence_gate_tau=tau,
    )
    # tok 0: a=0 -> gate=1.0 -> exact pure CF tanh(0.8)
    assert math.isclose(new_soft[0, 0].item(), 1.0 + 0.2 * math.tanh(0.8), rel_tol=1e-5)
    # tok 1: a=-3.0 -> gate=exp(-3) -> zero sign-flip, strictly stronger suppression than ungated
    exp_neg3 = math.exp(-3.0 / tau)
    assert math.isclose(new_soft[0, 1].item(), 1.0 + 0.2 * math.tanh(-3.0 + exp_neg3 * 1.0), rel_tol=1e-5)
    assert new_soft[0, 1].item() < new_legacy[0, 1].item()
    # tok 2: a=+1.0 -> gate=exp(-1) -> damped negative b
    exp_neg1 = math.exp(-1.0 / tau)
    assert math.isclose(new_soft[0, 2].item(), 1.0 + 0.2 * math.tanh(1.0 + exp_neg1 * (-0.5)), rel_tol=1e-5)
    # row 1: empty_gap policy=-1 strictly overrides to -1.0
    assert torch.allclose(new_soft[1], torch.full((3,), 1.0 - 0.2, dtype=torch.float32))
    assert math.isclose(m_soft["evisd/silence_gate_tau"], tau, rel_tol=1e-6)
    assert 0.0 < m_soft["evisd/silence_gate_overlap_mean"] < m_soft["evisd/silence_gate_mean"] <= 1.0

    # 3) Validator rejects negative/non-finite cf_silence_gate_tau
    bad_cfg = OmegaConf.create({
        "algorithm": {"adv_estimator": "grpo", "evisd": {"enable": True, "enable_teacher": True, "lambda": 0.2}},
        "env": {"env_name": "search"},
        "post_readiness": {
            "enable": True, "mode": CF_ATTR_POE_MODE, "beta_post": 0.45, "clip_post": 3.0,
            "cf_center_scope": "uid_k_pos_only", "cf_scale_scope": "global", "cf_silence_gate_tau": -0.5,
        },
    })
    try:
        validate_post_config(bad_cfg)
        raise AssertionError("Expected ValueError for negative cf_silence_gate_tau")
    except ValueError:
        pass


def test_tr_is_trust_region_importance_weighting():
    """Verify tanh-free, beta-free PPO-clipped Self-Interventional Importance Weighting (`tr_is`)."""
    # Rows:
    #   0: A = +1.0 (winning), annotated non-empty (pol=+1)
    #        tok 0: unannotated / neutral (delta=0.0), I_post=+0.5 -> w = exp(0.2*0.5) = exp(0.1)
    #        tok 1: strong negative oracle (delta=-0.6), I_post=+1.0 -> gate=exp(-3), clipped to lo=0.8+1e-6
    #        tok 2: mild positive oracle (delta=+0.1), I_post=0.0 -> w = exp(+0.1)
    #        tok 3: extreme positive outlier (delta=+100.0) -> no overflow, clipped cleanly to hi=1.2
    #   1: A = -1.0 (losing), annotated non-empty (pol=+1)
    #        tok 0: benign unused doc (delta=0.0, I_post=-0.5) -> w = exp(-0.1) < 1 -> softened penalty (> -1.0)
    #        tok 1: poison doc (delta=0.0, I_post=+0.5) -> w = exp(+0.1) > 1 -> stronger penalty (< -1.0)
    #        tok 2: good pre query (delta=+0.1, I_post=0.0) -> sign(A)*delta=-0.1 -> w = exp(-0.1) -> softened
    #        tok 3: bad pre query (delta=-0.1, I_post=0.0) -> sign(A)*delta=+0.1 -> w = exp(+0.1) -> harsher
    #   2: A = 0.0 (ZPD zero-adv group) -> strictly 0.0 everywhere
    #   3: A = +1.0, empty_gap (pol=-1) -> strictly clamped to punitive boundary lo=0.8 even with +delta/+I_post
    #   4: A = -1.0, empty_gap (pol=-1) -> strictly clamped to punitive boundary hi=1.2 -> -1.2
    adv = torch.tensor([
        [1.0, 1.0, 1.0, 1.0],
        [-1.0, -1.0, -1.0, -1.0],
        [0.0, 0.0, 0.0, 0.0],
        [1.0, 1.0, 1.0, 1.0],
        [-1.0, -1.0, -1.0, -1.0],
    ], dtype=torch.float32)
    student_lp = torch.zeros_like(adv)
    teacher_lp = torch.tensor([
        [0.0, -0.6, 0.1, 100.0],
        [0.0, 0.0, 0.1, -0.1],
        [0.5, -0.5, 0.2, -0.2],
        [0.5, 0.5, 0.5, 0.5],
        [0.5, 0.5, 0.5, 0.5],
    ], dtype=torch.float32)
    post_lo = torch.tensor([
        [0.5, 1.0, 0.0, 0.0],
        [-0.5, 0.5, 0.0, 0.0],
        [1.0, -1.0, 0.5, -0.5],
        [1.0, 1.0, 1.0, 1.0],
        [-1.0, -1.0, -1.0, -1.0],
    ], dtype=torch.float32)
    resp_mask = torch.ones_like(adv)
    mod_mask = torch.ones_like(adv)
    policy = torch.tensor([[1], [1], [1], [-1], [-1]], dtype=torch.int8)

    new_adv, metrics, inter = apply_tr_is_advantage_modulation(
        adv, student_lp, teacher_lp, resp_mask, mod_mask,
        evisd_lambda=0.2, return_intermediates=True, search_score_policy=policy,
        post_log_odds=post_lo, sign_post_by_adv=True, silence_gate_tau=0.2,
    )
    assert torch.isfinite(new_adv).all()
    # Row 0 (A=+1)
    assert math.isclose(new_adv[0, 0].item(), math.exp(0.1), rel_tol=1e-5)
    assert math.isclose(new_adv[0, 1].item(), 0.8 + 1e-6, rel_tol=1e-5)
    assert math.isclose(new_adv[0, 2].item(), math.exp(0.1), rel_tol=1e-5)
    assert math.isclose(new_adv[0, 3].item(), 1.2, rel_tol=1e-5)
    # Row 1 (A=-1): 4-quadrant causal ordering verified
    assert math.isclose(new_adv[1, 0].item(), -math.exp(-0.1), rel_tol=1e-5)  # benign -> softened
    assert math.isclose(new_adv[1, 1].item(), -math.exp(0.1), rel_tol=1e-5)   # poison -> harsher
    assert new_adv[1, 0].item() > -1.0 > new_adv[1, 1].item()
    assert math.isclose(new_adv[1, 2].item(), -math.exp(-0.1), rel_tol=1e-5)  # good pre -> softened
    assert math.isclose(new_adv[1, 3].item(), -math.exp(0.1), rel_tol=1e-5)   # bad pre -> harsher
    # Row 2 (A=0): exact ZPD zero-gating
    assert torch.all(new_adv[2] == 0.0)
    # Row 3 & 4: empty_gap overrides to exact trust-region punitive boundaries (0.8 * +1 and 1.2 * -1)
    assert torch.allclose(new_adv[3], torch.full((4,), 0.8))
    assert torch.allclose(new_adv[4], torch.full((4,), -1.2))
    assert 0.8 <= metrics["evisd/tr_is_weight_mean"] <= 1.2
    assert 0.0 < metrics["evisd/tr_is_clip_frac"] <= 1.0
    assert math.isclose(metrics["evisd/silence_gate_tau"], 0.2, rel_tol=1e-6)
    assert set(inter.keys()) == {"delta", "evisd_score", "evisd_bonus", "advantages_before"}

    # Validator accepts valid tr_is and rejects lambda >= 1
    good_cfg = OmegaConf.create({"algorithm": {"evisd": {"pre_injection_mode": "tr_is", "lambda": 0.2}}})
    validate_pre_config(good_cfg)
    bad_cfg = OmegaConf.create({"algorithm": {"evisd": {"pre_injection_mode": "tr_is", "lambda": 1.0}}})
    try:
        validate_pre_config(bad_cfg)
        raise AssertionError("Expected ValueError for tr_is lambda >= 1")
    except ValueError:
        pass


if __name__ == "__main__":
    test_ablate_last_observation()
    test_prepare_build_and_compute_cf_attr()
    test_validate_cf_attr_config()
    test_cf_attr_traj_poe_within_trajectory()
    test_cf_attr_k2p_and_same_doc_dedup()
    test_cf_attr_direct_action_and_outcome_signed()
    test_cf_attr_within_outcome_zero_covariance_bias()
    test_cf_attr_global_sigma_and_unannotated_only()
    test_oracle_silence_gating()
    test_tr_is_trust_region_importance_weighting()
    print("ALL test_cf_attr_poe, signed_direct_action, within_outcome, complementary, silence_gating & tr_is CHECKS PASSED!")
