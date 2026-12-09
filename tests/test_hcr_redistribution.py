"""Unit tests for Hierarchical Credit Redistribution (HCR): dual conservation, sign preservation, orthogonality, and scale invariance."""

from types import SimpleNamespace
import math
import torch
from omegaconf import OmegaConf

from verl.trainer.ppo.evisd_utils import (
    HCR_PRE_MODE,
    apply_hcr_pre_modulation,
    validate_pre_config,
)
from verl.trainer.ppo.post_readiness import (
    HCR_POST_MODE,
    Trace,
    Turn,
    apply_hcr_post_reweight,
    compute_hcr_turn_weights,
    post_enabled,
    teacher_enabled,
    validate_post_config,
)


def _base_cfg():
    return OmegaConf.create({
        "algorithm": {
            "adv_estimator": "grpo",
            "use_kl_in_reward": False,
            "evisd": {
                "enable": True,
                "enable_teacher": True,
                "pre_injection_mode": HCR_PRE_MODE,
                "hcr_eta_pre": 0.25,
                "hcr_clip_pre": 2.0,
                "action_only": True,
                "include_search": True,
                "include_answer": True,
                "teacher_context": "evisd",
                "lambda": 0.2,
                "beta": 5.0,
            },
        },
        "teacher_privilege": {
            "enable_remaining_mask": True,
            "enable_hop_progressive": True,
            "coverage_recall_thresh": 0.65,
            "empty_gap_mode": "penalize",
        },
        "post_readiness": {
            "enable": True,
            "mode": HCR_POST_MODE,
            "eta_post": 0.5,
            "clip_post": 3.0,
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


def test_hcr_config_validation():
    cfg = _base_cfg()
    validate_pre_config(cfg)
    validate_post_config(cfg)
    assert teacher_enabled(cfg) is True
    assert post_enabled(cfg) is True

    cfg_zero = _base_cfg()
    cfg_zero.algorithm.evisd.hcr_eta_pre = 0.0
    cfg_zero.post_readiness.eta_post = 0.0
    assert teacher_enabled(cfg_zero) is False
    assert post_enabled(cfg_zero) is False


def test_hcr_pre_token_conservation_and_sign_symmetry():
    # Row 0: winning (+1.5), 4 action tokens with varying delta
    # Row 1: losing (-1.2), 4 action tokens with varying delta
    # Row 2: zero advantage (0.0) -> strictly unchanged
    # Row 3: single action token -> strictly unchanged (w=1.0)
    # Row 4: unannotated (all delta=0) -> strictly unchanged (w=1.0)
    adv = torch.tensor([
        [1.5, 1.5, 1.5, 1.5, 1.5, 1.5],
        [-1.2, -1.2, -1.2, -1.2, -1.2, -1.2],
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.8, 0.8, 0.8, 0.8, 0.0, 0.0],
        [1.0, 1.0, 1.0, 1.0, 1.0, 0.0],
    ], dtype=torch.float32)
    resp_mask = torch.tensor([
        [1, 1, 1, 1, 1, 1],
        [1, 1, 1, 1, 1, 1],
        [1, 1, 1, 1, 1, 1],
        [1, 1, 1, 1, 0, 0],
        [1, 1, 1, 1, 1, 0],
    ], dtype=torch.float32)
    action_mask = torch.tensor([
        [0, 1, 1, 1, 1, 0],
        [0, 1, 1, 1, 1, 0],
        [0, 1, 1, 1, 1, 0],
        [0, 0, 1, 0, 0, 0],
        [0, 1, 1, 1, 1, 0],
    ], dtype=torch.float32)
    student_lp = torch.zeros_like(adv)
    teacher_lp = torch.tensor([
        [0.0, 1.5, 0.5, -0.5, -1.5, 0.0],
        [0.0, 1.5, 0.5, -0.5, -1.5, 0.0],
        [0.0, 1.5, 0.5, -0.5, -1.5, 0.0],
        [0.0, 0.0, 2.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    ], dtype=torch.float32)

    out, metrics, inter = apply_hcr_pre_modulation(
        adv, student_lp, teacher_lp, resp_mask, action_mask,
        eta_pre=0.25, clip_pre=2.0, return_intermediates=True,
    )

    # Non-action tokens are strictly untouched
    assert torch.allclose(out[:, 0], adv[:, 0])
    assert torch.allclose(out[:, 5], adv[:, 5])

    # Row 0 (winning): mean over action tokens strictly conserved == 1.5; higher delta gets larger weight
    assert abs(out[0, 1:5].mean().item() - 1.5) < 1e-5
    assert out[0, 1] > out[0, 2] > out[0, 3] > out[0, 4] > 0.0

    # Row 1 (losing): mean over action tokens strictly conserved == -1.2; LOWER delta gets MORE negative blame
    assert abs(out[1, 1:5].mean().item() - (-1.2)) < 1e-5
    assert out[1, 4] < out[1, 3] < out[1, 2] < out[1, 1] < 0.0

    # Row 2 (zero adv): strictly 0
    assert torch.all(out[2] == 0.0)
    # Row 3 (single action token): untouched
    assert torch.allclose(out[3], adv[3])
    # Row 4 (zero delta): untouched
    assert torch.allclose(out[4], adv[4])

    # Intermediates contract for case_study
    for k in ("delta", "evisd_score", "evisd_bonus", "advantages_before"):
        assert k in inter
    assert metrics["hcr_pre/w_tok_max_mean"] > 1.0


def test_hcr_post_turn_conservation_orthogonality_and_scale_invariance():
    # 4 rollouts of same question uid="q1":
    #   rollout 0 (win, A=+1.0): k=1 high S1 (+8), k=2 high dS2 (+3)
    #   rollout 1 (win, A=+1.0): k=1 low  S1 (+4), k=2 low  dS2 (-2)
    #   rollout 2 (lose, A=-1.0): k=1 high S1 (+7), k=2 high dS2 (+2)
    #   rollout 3 (lose, A=-1.0): k=1 low  S1 (+3), k=2 low  dS2 (-3)
    # 8 rows total (2 turns per rollout), seq len 6, query cols [1,2,3,4]
    B, T = 8, 6
    base_adv = torch.zeros((B, T), dtype=torch.float32)
    for r in (0, 1, 2, 3):
        base_adv[r] = 1.0
    for r in (4, 5, 6, 7):
        base_adv[r] = -1.0
    resp_mask = torch.ones((B, T), dtype=torch.float32)

    traces = [
        Trace("q1", "hotpotqa", 2, [0, 1, 2], [0, 1, 2], [Turn([0], [1, 2, 3, 4]), Turn([1], [1, 2, 3, 4])]),
        Trace("q1", "hotpotqa", 2, [0, 1, 2], [0, 1, 2], [Turn([2], [1, 2, 3, 4]), Turn([3], [1, 2, 3, 4])]),
        Trace("q1", "hotpotqa", 2, [0, 1, 2], [0, 1, 2], [Turn([4], [1, 2, 3, 4]), Turn([5], [1, 2, 3, 4])]),
        Trace("q1", "hotpotqa", 2, [0, 1, 2], [0, 1, 2], [Turn([6], [1, 2, 3, 4]), Turn([7], [1, 2, 3, 4])]),
    ]
    readiness = torch.tensor([
        [-8.0, 8.0, 11.0],  # dS1=+16, dS2=+3
        [-8.0, 4.0, 2.0],   # dS1=+12, dS2=-2
        [-8.0, 7.0, 9.0],   # dS1=+15, dS2=+2
        [-8.0, 3.0, 0.0],   # dS1=+11, dS2=-3
    ], dtype=torch.float32)
    bprob = torch.ones_like(readiness)
    scores = {"readiness": readiness, "boundary_prob": bprob}
    post_cfg = {"eta_post": 0.5, "clip_post": 3.0}

    w, metrics = compute_hcr_turn_weights(traces, scores, base_adv, resp_mask, post_cfg)

    # Non-query tokens strictly 1.0
    assert torch.allclose(w[:, 0], torch.ones(B))
    assert torch.allclose(w[:, 5], torch.ones(B))

    # Exact group conservation within each (uid, k, sign):
    # Winning k=1 (rows 0, 2)
    assert abs((w[0, 1] + w[2, 1]).item() / 2.0 - 1.0) < 1e-5
    assert w[0, 1] > 1.0 > w[2, 1] > 0.0  # higher S1 gets larger share of +1.0
    # Winning k=2 (rows 1, 3)
    assert abs((w[1, 1] + w[3, 1]).item() / 2.0 - 1.0) < 1e-5
    assert w[1, 1] > 1.0 > w[3, 1] > 0.0  # higher dS2 gets larger share of +1.0
    # Losing k=1 (rows 4, 6)
    assert abs((w[4, 1] + w[6, 1]).item() / 2.0 - 1.0) < 1e-5
    assert w[6, 1] > 1.0 > w[4, 1] > 0.0  # lower S1 gets larger share of -1.0 blame
    # Losing k=2 (rows 5, 7)
    assert abs((w[5, 1] + w[7, 1]).item() / 2.0 - 1.0) < 1e-5
    assert w[7, 1] > 1.0 > w[5, 1] > 0.0  # lower dS2 gets larger share of -1.0 blame

    # Scale invariance: multiplying ALL readiness logits by 3.7x (e.g. Qwen3.5 logit scale) gives IDENTICAL weights!
    scores_scaled = {"readiness": readiness * 3.7 + 4.2, "boundary_prob": bprob}
    w_scaled, _ = compute_hcr_turn_weights(traces, scores_scaled, base_adv, resp_mask, post_cfg)
    assert torch.allclose(w, w_scaled, atol=1e-5)

    # Exact Dual Orthogonality: combine Pre (w^tok) and Post (w^turn)
    action_mask = torch.zeros_like(base_adv)
    action_mask[:, 1:5] = 1.0
    student_lp = torch.zeros_like(base_adv)
    teacher_lp = torch.tensor([
        [0, 1.2, 0.3, -0.4, -1.1, 0],
        [0, 0.8, -0.2, 0.1, -0.7, 0],
        [0, -0.5, 0.9, 0.2, -0.6, 0],
        [0, 0.1, 0.2, 0.3, 0.4, 0],
        [0, 1.0, -1.0, 0.5, -0.5, 0],
        [0, 0.0, 0.0, 0.0, 0.0, 0],
        [0, -1.5, 0.2, 0.3, 1.0, 0],
        [0, 0.4, -0.4, 0.2, -0.2, 0],
    ], dtype=torch.float32)

    pre_adv, _ = apply_hcr_pre_modulation(base_adv, student_lp, teacher_lp, resp_mask, action_mask, eta_pre=0.25)
    final_adv = apply_hcr_post_reweight(pre_adv, w)

    # Check exact dual conservation:
    # 1) Turn mean of final_adv == base_adv * w_turn (100% controlled by Post)
    for r in range(B):
        expected_mean = (base_adv[r, 1] * w[r, 1]).item()
        actual_mean = final_adv[r, 1:5].mean().item()
        assert abs(actual_mean - expected_mean) < 1e-5, f"row {r}: {actual_mean} vs {expected_mean}"
    # 2) Group mean across same-sign rollouts at step k == exact base GRPO advantage (0 drift!)
    for step_rows, target in [((0, 2), 1.0), ((1, 3), 1.0), ((4, 6), -1.0), ((5, 7), -1.0)]:
        grp_mean = sum(final_adv[r, 1:5].mean().item() for r in step_rows) / len(step_rows)
        assert abs(grp_mean - target) < 1e-5
    # 3) Overall group sum across win + lose == 0.0 (exact GRPO zero-mean!)
    assert abs(final_adv[[0, 2, 4, 6], 1:5].mean().item()) < 1e-5
    assert abs(final_adv[[1, 3, 5, 7], 1:5].mean().item()) < 1e-5


if __name__ == "__main__":
    test_hcr_config_validation()
    test_hcr_pre_token_conservation_and_sign_symmetry()
    test_hcr_post_turn_conservation_orthogonality_and_scale_invariance()
    print("ALL HCR TESTS PASSED!")
