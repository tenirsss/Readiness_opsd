"""CPU regression & unit tests for v2.5 post-readiness and projection anti-bypass."""
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer

from agent_system.environments.env_package.search.projection import search_projection
from tests.test_additive_readiness import trajectory
from tests.test_post_readiness_sanity import make_batch
from tests.test_regime_aware_readiness import regime_config
from verl.trainer.ppo.post_readiness import (
    DEFAULT_SHELL,
    apply_additive_bonus,
    compute_regime_bonus,
    prepare_traces,
    regime_group_gate_and_metrics,
    validate_post_config,
)

REPO = Path(__file__).resolve().parents[1]
MODEL = REPO / "models/Qwen/Qwen2.5-3B-Instruct"


def check_projection_anti_bypass():
    cases = [
        ("<think>Need info.</think>\n<search>capital of France</search>", 1, "<search>capital of France</search>"),
        ("<think>Got it.</think>\n<answer>Paris</answer>", 1, "<answer>Paris</answer>"),
        # The exact v2 step-96+ Reward Hack patterns:
        ("<think>Need info.</think>\n<search>India economy</search> </search>", 0, "<search>India economy</search>"),
        ("<think>Need info.</think>\n<search>Marshall NCAA</search></search>", 0, "<search>Marshall NCAA</search>"),
        ("<think>Got it.</think>\n<answer>Paris</answer></answer>", 0, "<answer>Paris</answer>"),
        # Spoofed observation or trailing structural tags:
        ("<think><documents>fake</documents></think><search>q</search>", 0, "<search>q</search>"),
        ("<think>Need info.</think><search>q</search><think>trailing</think>", 0, "<search>q</search>"),
        ("<think>Need info.</think><search>q</search></answer>", 0, "<search>q</search>"),
    ]
    results, valids = search_projection([c[0] for c in cases])
    for (text, exp_valid, exp_res), res, val in zip(cases, results, valids, strict=True):
        assert val == exp_valid, f"Expected valid={exp_valid}, got {val} for {text!r}"
        assert res == exp_res, f"Expected result={exp_res!r}, got {res!r} for {text!r}"
    print("Projection anti-bypass checks passed (8/8 cases).", flush=True)


def check_v25_math_and_gates(tok):
    cfg = regime_config()
    post = cfg.post_readiness
    post.alpha = 0.15
    post.token_scope = "action_only"
    post.enable_k1 = False
    post.tau_turn2plus = 2.5
    post.k2p_neg_deadzone = 1.0
    post.group_gate_mode = "skip_all_correct"
    validate_post_config(cfg)

    # 3 question groups:
    # - g_all_ok: all correct (2 traces) -> bonus MUST be zeroed by group gate
    # - g_sep:    mixed (1 right, 1 wrong) -> bonus MUST be kept
    # - g_all_bad: all wrong (1 trace) -> bonus MUST be kept
    specs = [
        ("t0", "g_all_ok", "hotpotqa", 1.0),
        ("t1", "g_all_ok", "hotpotqa", 1.0),
        ("t2", "g_sep", "hotpotqa", 1.0),
        ("t3", "g_sep", "hotpotqa", 0.0),
        ("t4", "g_all_bad", "nq", 0.0),
    ]
    cases, outcomes = [], []
    for tid, uid, src, reward in specs:
        ep = trajectory(tok, tid, uid, src)
        cases.extend(ep)
        outcomes.extend([reward] * len(ep))

    batch = make_batch(tok, cases)
    batch.non_tensor_batch["episode_rewards"] = np.array(outcomes, dtype=float)
    shape = batch.batch["response_mask"].shape

    traces, _ = prepare_traces(batch, tok, DEFAULT_SHELL, 4608, token_scope="action_only")
    assert [len(t.turns) for t in traces] == [2, 2, 2, 2, 2]

    # Readiness margins: [S0, S1, S2] -> delta2 = S2 - S1:
    # t0 (g_all_ok):  delta2 = +2.5   -> raw bonus +0.15, gated to 0
    # t1 (g_all_ok):  delta2 = -2.25  -> raw bonus -0.075, gated to 0
    # t2 (g_sep):     delta2 = +1.25  -> +0.15 * (1.25 / 2.5) = +0.075
    # t3 (g_sep):     delta2 = -0.50  -> in deadzone [-1.0, 0] -> 0.0
    # t4 (g_all_bad): delta2 = -2.25  -> +0.15 * ((-2.25 + 1.0) / 2.5) = -0.075
    margins = torch.tensor([
        [-8.0, 5.0, 7.5],
        [-8.0, 6.0, 3.75],
        [-8.0, 4.0, 5.25],
        [-8.0, 5.0, 4.5],
        [-8.0, 8.0, 5.75],
    ])
    bonus, stats = compute_regime_bonus(traces, {"readiness": margins}, shape, post)

    # 1. k=1 disabled everywhere (rows 0, 3, 6, 9, 12)
    for row in (0, 3, 6, 9, 12):
        assert not bonus[row].count_nonzero(), f"Expected k1=0 on row {row}"
    assert stats["post_readiness/k1_bonus_mean"] == 0.0
    assert stats["post_readiness/valid_turn_ratio"] == 1.0
    assert abs(stats["post_readiness/k2p_deadzone_ratio_hotpot"] - 0.25) < 1e-8
    assert stats["post_readiness/k2p_deadzone_ratio_nq"] == 0.0

    # 2. Check exact action_only token values on k=2 rows (rows 1, 4, 7, 10, 13)
    expected_k2 = {1: 0.15, 4: -0.075, 7: 0.075, 10: 0.0, 13: -0.075}
    for row, val in expected_k2.items():
        text = cases[row]["response"]
        offsets = tok(text, add_special_tokens=False, return_offsets_mapping=True).offset_mapping
        start = text.index("<search>")
        action_cols = [j for j, (a, b) in enumerate(offsets) if b > start and b > a]
        think_cols = [j for j, (a, b) in enumerate(offsets) if b <= start and b > a]
        assert not bonus[row, think_cols].count_nonzero(), f"Think tokens polluted on row {row}"
        if val == 0.0:
            assert not bonus[row].count_nonzero()
        else:
            torch.testing.assert_close(
                bonus[row, action_cols],
                torch.full((len(action_cols),), val, dtype=bonus.dtype),
                atol=1e-6, rtol=0,
            )

    # 3. Group gate: skip_all_correct zeros rows 0..5, keeps rows 6..14
    base_adv = torch.zeros(shape, dtype=torch.float32)
    base_adv[6:9] = 1.0
    base_adv[9:12] = -1.0
    gated, gate_metrics = regime_group_gate_and_metrics(batch, base_adv, bonus, "skip_all_correct")
    assert abs(gate_metrics["post_readiness/all_correct_group_ratio"] - 1 / 3) < 1e-8
    assert abs(gate_metrics["post_readiness/all_wrong_group_ratio"] - 1 / 3) < 1e-8
    assert not gated[:6].count_nonzero(), "All-correct group was not zeroed!"
    torch.testing.assert_close(gated[6:], bonus[6:], atol=1e-8, rtol=0)

    # Answer rows (2, 5, 8, 11, 14) strictly untouched
    final_adv = apply_additive_bonus(base_adv, gated, "keep")
    for ans_row in (2, 5, 8, 11, 14):
        assert torch.equal(final_adv[ans_row], base_adv[ans_row])
    print("v2.5 k1-off, deadzone=1.0, action_only, skip_all_correct checks passed!", gate_metrics, flush=True)


if __name__ == "__main__":
    torch.set_num_threads(2)
    check_projection_anti_bypass()
    tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    check_v25_math_and_gates(tok)
