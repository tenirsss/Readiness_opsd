"""Unit tests for Joint Log-Ratio / PoE Credit Fusion (poe_log_ratio)."""

import math
import torch
from omegaconf import OmegaConf

from verl.trainer.ppo.evisd_utils import apply_evisd_advantage_modulation
from verl.trainer.ppo.post_readiness import (
    POE_MODE,
    Trace,
    Turn,
    compute_poe_log_odds,
    post_enabled,
    validate_post_config,
)


def _cfg(teacher=True):
    return OmegaConf.create({
        "algorithm": {
            "adv_estimator": "grpo",
            "use_kl_in_reward": False,
            "evisd": {
                "enable": teacher,
                "enable_teacher": teacher,
                "pre_injection_mode": "evisd_mult_tanh",
                "action_only": True,
                "include_search": True,
                "include_answer": True,
                "teacher_context": "evisd",
                "lambda": 0.2,
                "beta": 5.0,
            },
        },
        "teacher_privilege": {
            "enable_remaining_mask": teacher,
            "enable_hop_progressive": teacher,
            "coverage_recall_thresh": 0.65,
            "empty_gap_mode": "penalize",
        },
        "post_readiness": {
            "enable": True,
            "mode": POE_MODE,
            "beta_post": 0.8,
            "lambda_post": 0.2,
            "micro_batch_size_per_gpu": 4,
            "empty_think_shell": "<think>\n\n</think>\n<",
        },
        "actor_rollout_ref": {
            "model": {"lora_rank": 0, "use_fused_kernels": False},
            "actor": {"strategy": "fsdp", "use_kl_loss": True, "ulysses_sequence_parallel_size": 1},
            "ref": {"ulysses_sequence_parallel_size": 1},
        },
        "env": {"env_name": "search"},
    })


def test_poe_config():
    for t in (True, False):
        cfg = _cfg(teacher=t)
        validate_post_config(cfg)
        assert post_enabled(cfg) is True


def test_poe_step_aligned_full_group_and_scale_invariance():
    # 4 rollouts of uid="q1", each 2 turns (rows 0..7)
    # Full (uid, k) group is used (NOT split by sign, NOT cross-turn pooled!)
    traces = [
        Trace("q1", "hotpotqa", 2, [0, 1, 2], [0, 1, 2], [Turn([0], [1, 2]), Turn([1], [1, 2])]),
        Trace("q1", "hotpotqa", 2, [0, 1, 2], [0, 1, 2], [Turn([2], [1, 2]), Turn([3], [1, 2])]),
        Trace("q1", "nq", 2, [0, 1, 2], [0, 1, 2], [Turn([4], [1, 2]), Turn([5], [1, 2])]),
        Trace("q1", "nq", 2, [0, 1, 2], [0, 1, 2], [Turn([6], [1, 2]), Turn([7], [1, 2])]),
    ]
    readiness = torch.tensor([
        [-8.0, 8.0, 11.0],  # dS1=+16, dS2=+3
        [-8.0, 4.0, 2.0],   # dS1=+12, dS2=-2
        [-8.0, 7.0, 8.0],   # dS1=+15, dS2=+1
        [-8.0, 5.0, 3.0],   # dS1=+13, dS2=-2
    ], dtype=torch.float32)
    scores = {"readiness": readiness, "boundary_prob": torch.ones_like(readiness)}
    lo, metrics = compute_poe_log_odds(traces, scores, (8, 4), beta_post=0.8)

    # Zero mean within k=1 (rows 0,2,4,6) and within k=2 (rows 1,3,5,7) — ZERO turn-index bias!
    assert abs(lo[[0, 2, 4, 6], 1].mean().item()) < 1e-5
    assert abs(lo[[1, 3, 5, 7], 1].mean().item()) < 1e-5
    # Higher dS gets higher log-odds at both k=1 and k=2
    assert lo[0, 1] > lo[4, 1] > lo[6, 1] > lo[2, 1]
    assert lo[1, 1] > lo[5, 1] > lo[3, 1]
    # Non-query columns untouched
    assert torch.all(lo[:, 0] == 0.0) and torch.all(lo[:, 3] == 0.0)

    # Exact affine (scale + shift) invariance!
    scores_scaled = {"readiness": readiness * 4.5 - 3.0, "boundary_prob": torch.ones_like(readiness)}
    lo_scaled, _ = compute_poe_log_odds(traces, scores_scaled, (8, 4), beta_post=0.8)
    assert torch.allclose(lo, lo_scaled, atol=1e-4)
    assert metrics["post_readiness/poe_active_group_ratio"] == 1.0


def test_poe_fusion_pivot_protection_empty_gap_and_single_budget():
    # Row 0: HP search with pivot token (t=1, d_pre=-0.5) & non-pivot (t=2, d_pre=0.0), conflicting post=+0.8
    # Row 1: HP empty_gap (search_score_policy=-1), conflicting post=+1.2 -> strictly -1.0 (-lambda)
    # Row 2: NQ search (d_pre=0.0, search_score_policy=0), post=+0.8 -> pure post
    # Row 3: Answer turn (post=0.0, d_pre=-0.4) -> identical to frontier alone
    adv = torch.ones((4, 4), dtype=torch.float32)
    resp_mask = torch.ones((4, 4), dtype=torch.float32)
    mod_mask = torch.tensor([
        [0, 1, 1, 0],
        [0, 1, 1, 0],
        [0, 1, 1, 0],
        [0, 1, 1, 0],
    ], dtype=torch.float32)
    student_lp = torch.zeros((4, 4), dtype=torch.float32)
    teacher_lp = torch.tensor([
        [0.0, -0.5, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0],
        [0.0, -0.4, 0.2, 0.0],
    ], dtype=torch.float32)
    post_lo = torch.tensor([
        [0.0, 0.64, 0.64, 0.0],
        [0.0, 1.20, 1.20, 0.0],
        [0.0, 0.64, 0.64, 0.0],
        [0.0, 0.0, 0.0, 0.0],
    ], dtype=torch.float32)
    policy = torch.tensor([[1], [-1], [0], [0]], dtype=torch.int8)

    out, _, inter = apply_evisd_advantage_modulation(
        adv, student_lp, teacher_lp, resp_mask, mod_mask,
        beta=5.0, evisd_lambda=0.2, return_intermediates=True,
        search_score_policy=policy, post_log_odds=post_lo,
    )
    out_front, _ = apply_evisd_advantage_modulation(
        adv, student_lp, teacher_lp, resp_mask, mod_mask,
        beta=5.0, evisd_lambda=0.2, return_intermediates=False,
        search_score_policy=policy, post_log_odds=None,
    )

    # 1) Single budget strictly respected: |out - adv| <= 0.2 * |adv| everywhere!
    assert (out - adv).abs().max().item() <= 0.2 + 1e-6
    # 2) HP pivot token (row 0, col 1): 97% of Frontier's -0.197 preserved (-0.191 vs -0.197)
    assert abs((out[0, 1] - 1.0).item() - 0.2 * math.tanh(-2.5 + 0.64)) < 1e-5
    assert (out[0, 1] - 1.0).item() < -0.19
    # 3) HP non-pivot token (row 0, col 2) & NQ search (row 2, col 1..2): full Post signal!
    expected_post = 0.2 * math.tanh(0.64)
    assert abs((out[0, 2] - 1.0).item() - expected_post) < 1e-5
    assert abs((out[2, 1] - 1.0).item() - expected_post) < 1e-5
    # 4) empty_gap (row 1): strictly -0.200 regardless of conflicting post=+1.20!
    assert abs((out[1, 1] - 1.0).item() - (-0.2)) < 1e-5
    assert abs((out[1, 2] - 1.0).item() - (-0.2)) < 1e-5
    # 5) Answer turn (row 3): bit-for-bit identical to Frontier alone!
    assert torch.allclose(out[3], out_front[3])
    # 6) Non-action tokens (cols 0, 3): strictly untouched
    assert torch.allclose(out[:, 0], adv[:, 0])
    assert torch.allclose(out[:, 3], adv[:, 3])


if __name__ == "__main__":
    test_poe_config()
    test_poe_step_aligned_full_group_and_scale_invariance()
    test_poe_fusion_pivot_protection_empty_gap_and_single_budget()
    print("ALL POE LOG-RATIO FUSION TESTS PASSED!")
