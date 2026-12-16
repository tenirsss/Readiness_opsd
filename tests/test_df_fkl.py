"""CPU-only unit tests for Dynamic Frontier Top-K Forward-KL Self-Distillation (DF-FKL)."""

from __future__ import annotations

import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from verl import DataProto
from verl.trainer.ppo.df_fkl_utils import (
    DF_FKL_PRE_MODE,
    build_df_fkl_mask,
    compute_onpolicy_reverse_kl_loss,
    compute_topk_forward_kl_loss,
    extract_topk_teacher_dist,
)
from verl.trainer.ppo.evisd_teacher import build_evisd_teacher_batch
from verl.trainer.ppo.evisd_utils import validate_pre_config
from verl.trainer.ppo.post_readiness import teacher_enabled, validate_post_config
from verl.trainer.ppo.teacher_privilege import Selection


class _CharPieceTokenizer:
    """Minimal deterministic tokenizer for CPU action-span / empty_gap tests."""

    def __init__(self):
        self.vocab = [
            "<pad>", "<eos>", "<think>", "</think>", "<search>", "</search>",
            "<answer>", "</answer>", "<documents>", "</documents>", "\n", " ",
            "who", "directed", "film", "Film", "Doc", "1:", "by", ".", "A", "B", "?",
            "[Privileged", "Hint]", "Golden", "Evidence:", "Answers:", "All", "supporting",
            "evidence", "is", "already", "present", "Stop", "searching", "output", "final",
        ]
        self.tok2id = {t: i for i, t in enumerate(self.vocab)}
        self.pad_token_id = 0
        self.eos_token_id = 1

    def __len__(self):
        return len(self.vocab)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        ids = []
        i = 0
        # Greedy longest-token match
        sorted_toks = sorted(self.vocab[2:], key=len, reverse=True)
        while i < len(text):
            matched = False
            for t in sorted_toks:
                if text.startswith(t, i):
                    ids.append(self.tok2id[t])
                    i += len(t)
                    matched = True
                    break
            if not matched:
                ids.append(self.tok2id["A"])
                i += 1
        return ids

    def decode(self, ids, skip_special_tokens: bool = False) -> str:
        if isinstance(ids, torch.Tensor):
            ids = ids.tolist()
        out = []
        for i in ids:
            t = self.vocab[int(i)]
            if skip_special_tokens and t in ("<pad>", "<eos>"):
                continue
            out.append(t)
        return "".join(out)


def test_topk_fkl_exact_math_and_autograd():
    torch.manual_seed(42)
    B, T, V, K = 3, 6, 40, 8
    teacher_logits = torch.randn(B, T, V)
    student_logits = torch.randn(B, T, V, requires_grad=True)
    student_logits_ref = student_logits.detach().clone().requires_grad_(True)

    topk_ids, topk_probs = extract_topk_teacher_dist(teacher_logits, topk=K)
    assert topk_ids.shape == (B, T, K) and topk_ids.dtype == torch.int32
    assert topk_probs.shape == (B, T, K) and topk_probs.dtype == torch.bfloat16
    assert torch.allclose(topk_probs.float().sum(dim=-1), torch.ones(B, T), atol=1e-2)

    response_mask = torch.tensor(
        [
            [1, 1, 1, 1, 0, 0],
            [1, 1, 1, 1, 1, 1],
            [1, 1, 1, 0, 0, 0],
        ],
        dtype=torch.float32,
    )
    fkl_mask = torch.tensor(
        [
            [0, 1, 1, 0, 0, 0],
            [0, 0, 1, 1, 1, 0],
            [0, 0, 0, 0, 0, 0],
        ],
        dtype=torch.float32,
    )

    loss, metrics = compute_topk_forward_kl_loss(
        student_logits, topk_ids, topk_probs, fkl_mask, response_mask, max_kl_per_token=100.0
    )
    loss.backward()

    # Exact reference full-vocab KL against renormalized top-K teacher distribution
    ref_logp = F.log_softmax(student_logits_ref, dim=-1)
    p_t = topk_probs.float()
    p_t = p_t / p_t.sum(dim=-1, keepdim=True)
    gathered_ref = torch.gather(ref_logp, dim=-1, index=topk_ids.long())
    kl_mat = (p_t * (torch.log(p_t.clamp_min(1e-12)) - gathered_ref)).sum(dim=-1)
    eff = fkl_mask * response_mask
    ref_loss = (kl_mat * eff).sum() / response_mask.sum()
    ref_loss.backward()

    assert loss.item() >= 0.0
    assert math.isclose(loss.item(), ref_loss.item(), abs_tol=1e-5), f"{loss.item()} vs {ref_loss.item()}"
    assert torch.allclose(student_logits.grad, student_logits_ref.grad, atol=1e-5)
    assert math.isclose(metrics["df_fkl/active_token_ratio"], 5.0 / 13.0, abs_tol=1e-6)


def test_rmpad_and_dense_equivalence():
    torch.manual_seed(7)
    B, P, R, V, K = 3, 5, 4, 32, 6
    S = P + R
    # Left-padded prompts + right-padded responses (exact veRL layout)
    attention_mask = torch.tensor(
        [
            [0, 0, 1, 1, 1, 1, 1, 1, 0],
            [0, 1, 1, 1, 1, 1, 1, 1, 1],
            [1, 1, 1, 1, 1, 1, 1, 0, 0],
        ],
        dtype=torch.long,
    )
    response_mask = attention_mask[:, -R:].float()
    fkl_mask = torch.tensor(
        [
            [1, 1, 0, 0],
            [0, 1, 1, 1],
            [1, 0, 0, 0],
        ],
        dtype=torch.float32,
    )

    full_logits_dense = torch.randn(B, S, V, requires_grad=True)
    teacher_logits = torch.randn(B, R, V)
    topk_ids, topk_probs = extract_topk_teacher_dist(teacher_logits, topk=K)

    # Dense path slices logits[:, -R-1:-1, :]
    resp_logits = full_logits_dense[:, -R - 1 : -1, :]
    loss_dense, m_dense = compute_topk_forward_kl_loss(
        resp_logits, topk_ids, topk_probs, fkl_mask, response_mask, max_kl_per_token=100.0
    )
    loss_dense.backward()

    # Packed rmpad path (flatten active tokens via indices)
    full_logits_rmpad_src = full_logits_dense.detach().clone().requires_grad_(True)
    indices = attention_mask.reshape(-1).nonzero(as_tuple=True)[0]
    logits_rmpad = full_logits_rmpad_src.reshape(-1, V)[indices]
    loss_rmpad, m_rmpad = compute_topk_forward_kl_loss(
        logits_rmpad,
        topk_ids,
        topk_probs,
        fkl_mask,
        response_mask,
        indices=indices,
        batch_size=B,
        seqlen=S,
        max_kl_per_token=100.0,
    )
    loss_rmpad.backward()

    assert math.isclose(loss_dense.item(), loss_rmpad.item(), abs_tol=1e-6)
    assert math.isclose(m_dense["df_fkl/token_kl_mean"], m_rmpad["df_fkl/token_kl_mean"], abs_tol=1e-6)
    assert torch.allclose(full_logits_dense.grad, full_logits_rmpad_src.grad, atol=1e-5)


def test_zero_active_mask_safe_backward():
    logits = torch.randn(2, 4, 16, requires_grad=True)
    topk_ids = torch.zeros(2, 4, 4, dtype=torch.int32)
    topk_probs = torch.full((2, 4, 4), 0.25, dtype=torch.bfloat16)
    fkl_mask = torch.zeros(2, 4)
    resp_mask = torch.ones(2, 4)

    loss, m = compute_topk_forward_kl_loss(logits, topk_ids, topk_probs, fkl_mask, resp_mask)
    assert loss.item() == 0.0 and m["df_fkl/loss"] == 0.0
    loss.backward()
    assert logits.grad is not None and torch.all(logits.grad == 0.0)


def test_build_df_fkl_mask_routing_and_empty_gap_cue():
    tok = _CharPieceTokenizer()
    seqs = [
        "<think>A</think>\n<search>who directed A</search>",  # row 0: annotated search (remaining frontier)
        "<think>A</think>\n<search>who directed B</search>",  # row 1: empty_gap search (all gold covered)
        "<think>A</think>\n<search>film A</search>",          # row 2: unannotated search (NQ)
        "<think>A</think>\n<answer>B</answer>",               # row 3: answer turn
    ]
    prompt_ids = torch.tensor(tok.encode("who directed film A?"), dtype=torch.long)
    enc = [tok.encode(s) for s in seqs]
    max_r = max(len(x) for x in enc)
    max_p = len(prompt_ids)

    resp_t = torch.zeros((4, max_r), dtype=torch.long)
    resp_m = torch.zeros((4, max_r), dtype=torch.long)
    inp_t = torch.zeros((4, max_p + max_r), dtype=torch.long)
    att_t = torch.zeros((4, max_p + max_r), dtype=torch.long)
    for i, r in enumerate(enc):
        resp_t[i, : len(r)] = torch.tensor(r)
        resp_m[i, : len(r)] = 1
        inp_t[i, :max_p] = prompt_ids
        inp_t[i, max_p : max_p + len(r)] = torch.tensor(r)
        att_t[i, : max_p + len(r)] = 1

    batch = DataProto.from_dict(
        tensors={
            "input_ids": inp_t,
            "attention_mask": att_t,
            "responses": resp_t,
            "response_mask": resp_m,
        },
        non_tensors={
            "env_kwargs": np.array([{"ground_truth": {"target": ["B"]}}] * 4, dtype=object),
            "metadata": np.array(
                [
                    {"supporting_facts": {"title": ["Film A"], "sent_id": [0]}, "context": {"title": ["Film A"], "sentences": [["Film A directed by B."]]}},
                    {"supporting_facts": {"title": ["Film A"], "sent_id": [0]}, "context": {"title": ["Film A"], "sentences": [["Film A directed by B."]]}},
                    {},
                    {},
                ],
                dtype=object,
            ),
            "data_source": np.array(["hotpotqa", "hotpotqa", "nq", "nq"], dtype=object),
        },
    )

    priv_stats = [
        Selection("- Film A: Film A directed by B.", 1.0, 1.0, 1.0, False, False, False, 0, has_evidence=True),
        Selection("", 0.0, 0.0, 0.0, True, False, False, 1, has_evidence=True),
        Selection("", 0.0, 0.0, 0.0, False, False, False, 0, has_evidence=False),
        None,
    ]
    fkl_mask, metrics = build_df_fkl_mask(batch, tok, resp_m, priv_stats, empty_gap_decision_only=True)

    # Row 0 (annotated search): full <search>...</search> active (>1 token)
    assert fkl_mask[0].sum().item() > 1
    # Row 1 (empty_gap search): ONLY the `<search>` opening decision token active (exact 1 token in our vocab!)
    assert fkl_mask[1].sum().item() == 1
    dec_idx = fkl_mask[1].nonzero(as_tuple=True)[0].item()
    assert tok.decode([resp_t[1, dec_idx].item()]) == "<search>"
    # Row 2 (unannotated NQ search): strictly 0 (handled by cf_comp!)
    assert fkl_mask[2].sum().item() == 0
    # Row 3 (answer): content token(s) inside <answer>B</answer> active (build_evisd_action_mask masks content)
    assert fkl_mask[3].sum().item() >= 1
    ans_idx = fkl_mask[3].nonzero(as_tuple=True)[0][0].item()
    assert tok.decode([resp_t[3, ans_idx].item()]) == "B"
    assert metrics["df_fkl/annotated_search_rows"] == 1.0
    assert metrics["df_fkl/empty_gap_rows"] == 1.0
    assert metrics["df_fkl/unannotated_search_rows"] == 1.0
    assert metrics["df_fkl/answer_rows"] == 1.0

    # Verify empty_gap_answer_cue injects stop-and-answer cue into teacher prompt on empty_gap row
    # Put retrieved doc matching Film A into row 1's prompt so select_evidence marks all_gold_covered=True
    doc_prompt = "who directed film A?\n<documents>\nDoc 1: Film A\nFilm A directed by B.\n</documents>"
    dp_ids = torch.tensor(tok.encode(doc_prompt), dtype=torch.long)
    max_p2 = len(dp_ids)
    inp2 = torch.zeros((1, max_p2 + max_r), dtype=torch.long)
    att2 = torch.zeros((1, max_p2 + max_r), dtype=torch.long)
    inp2[0, :max_p2] = dp_ids
    inp2[0, max_p2 : max_p2 + len(enc[1])] = torch.tensor(enc[1])
    att2[0, : max_p2 + len(enc[1])] = 1
    b_eg = DataProto.from_dict(
        tensors={"input_ids": inp2, "attention_mask": att2, "responses": resp_t[1:2]},
        non_tensors={
            "env_kwargs": np.array([{"ground_truth": {"target": ["B"]}}], dtype=object),
            "metadata": np.array(
                [{"supporting_facts": {"title": ["Film A"], "sent_id": [0]}, "context": {"title": ["Film A"], "sentences": [["Film A directed by B."]]}}],
                dtype=object,
            ),
            "data_source": np.array(["hotpotqa"], dtype=object),
        },
    )
    t_info_cue = []
    priv_out = []
    build_evisd_teacher_batch(
        b_eg,
        tok,
        max_prompt_length=max_p2 + 64,
        privilege_config={"enable_remaining_mask": True, "enable_hop_progressive": True, "coverage_recall_thresh": 0.5, "empty_gap_mode": "penalize"},
        teacher_info_out=t_info_cue,
        privilege_stats_out=priv_out,
        empty_gap_answer_cue=True,
    )
    assert priv_out[0].empty_gap is True
    assert "Stop searching" in t_info_cue[0]["privileged_prefix"]
    assert "Golden Answers:" in t_info_cue[0]["privileged_prefix"]


def test_all_wrong_zero_adv_still_gets_constructive_fkl_gradient():
    """Core DF-FKL thesis: even when GRPO advantage == 0 (all-wrong group), DF-FKL updates actor toward teacher."""
    torch.manual_seed(0)
    V, D = 24, 16

    class TinyLM(nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = nn.Embedding(V, D)
            self.head = nn.Linear(D, V)

        def forward(self, input_ids, **kwargs):
            return SimpleNamespace(logits=self.head(self.emb(input_ids)))

    model = TinyLM()
    opt = torch.optim.SGD(model.parameters(), lr=0.5)

    # Target teacher distribution peaks sharply on token 7 (e.g., `<answer>` or next-hop entity)
    B, P, R = 2, 3, 4
    input_ids = torch.randint(0, V, (B, P + R))
    resp_mask = torch.ones((B, R))
    fkl_mask = torch.tensor([[1, 1, 0, 0], [1, 0, 0, 0]], dtype=torch.float32)
    teacher_logits = torch.full((B, R, V), -4.0)
    teacher_logits[:, :, 7] = 5.0
    topk_ids, topk_probs = extract_topk_teacher_dist(teacher_logits, topk=6)

    # Step 0 KL
    logits0 = model(input_ids).logits[:, -R - 1 : -1, :]
    loss0, _ = compute_topk_forward_kl_loss(logits0, topk_ids, topk_probs, fkl_mask, resp_mask)
    p7_before = F.softmax(logits0[0, 0], dim=-1)[7].item()

    # Pure DF-FKL update when GRPO advantage == 0 (pg_loss == 0)
    opt.zero_grad()
    loss0.backward()
    grad_norm = sum(p.grad.norm().item() for p in model.parameters() if p.grad is not None)
    assert grad_norm > 0.0, "All-wrong group must still receive non-zero constructive DF-FKL gradient!"
    opt.step()

    logits1 = model(input_ids).logits[:, -R - 1 : -1, :]
    loss1, _ = compute_topk_forward_kl_loss(logits1, topk_ids, topk_probs, fkl_mask, resp_mask)
    p7_after = F.softmax(logits1[0, 0], dim=-1)[7].item()
    assert loss1.item() < loss0.item(), f"Expected KL to decrease: {loss0.item()} -> {loss1.item()}"
    assert p7_after > p7_before, f"Expected p(target_token=7) to increase: {p7_before} -> {p7_after}"


def test_config_validation_df_fkl_and_cf_comp():
    from omegaconf import OmegaConf

    cfg = OmegaConf.load(Path(__file__).resolve().parents[1] / "verl/trainer/config/ppo_trainer.yaml")
    cfg.algorithm.adv_estimator = "grpo"
    cfg.env.env_name = "search"
    cfg.algorithm.evisd.enable = True
    cfg.algorithm.evisd.pre_injection_mode = DF_FKL_PRE_MODE
    cfg.algorithm.evisd["lambda"] = 0.0
    cfg.actor_rollout_ref.actor.use_df_fkl_loss = True
    cfg.actor_rollout_ref.actor.df_fkl_coef = 0.25
    cfg.post_readiness.enable = True
    cfg.post_readiness.mode = "cf_attr_poe"
    cfg.post_readiness.cf_center_scope = "uid_k_pos_only"
    cfg.post_readiness.cf_scale_scope = "global"
    cfg.post_readiness.cf_unannotated_only = True

    validate_pre_config(cfg)
    validate_post_config(cfg)
    assert teacher_enabled(cfg) is True

    # Also verify rkl mode validation
    cfg.actor_rollout_ref.actor.df_fkl_mode = "rkl"
    cfg.actor_rollout_ref.actor.df_fkl_coef = 0.05
    validate_pre_config(cfg)
    validate_post_config(cfg)


def test_onpolicy_reverse_kl_direction_bounds_and_rkl_actor():
    # Token 0: teacher (-0.2) > student (-2.0) -> gradient descent must INCREASE student_lp
    # Token 1: teacher (-3.0) < student (-0.5) -> gradient descent must DECREASE student_lp
    # Token 2: extreme gap (-50 vs -0.1) -> gradient magnitude strictly capped at max_gap=5.0 / resp_denom
    s_lp = torch.tensor([[-2.0, -0.5, -0.1, -1.0]], requires_grad=True)
    t_lp = torch.tensor([[-0.2, -3.0, -50.0, -1.0]])
    fkl_m = torch.tensor([[1.0, 1.0, 1.0, 0.0]])
    resp_m = torch.ones((1, 4))

    loss, metrics = compute_onpolicy_reverse_kl_loss(s_lp, t_lp, fkl_m, resp_m, max_gap=5.0)
    loss.backward()
    g = s_lp.grad[0]
    # Descent moves in -g direction:
    assert g[0].item() < 0.0, f"Expected negative grad (push UP) when teacher > student, got {g[0].item()}"
    assert g[1].item() > 0.0, f"Expected positive grad (push DOWN) when teacher < student, got {g[1].item()}"
    assert math.isclose(g[2].item(), 5.0 / 4.0, abs_tol=1e-6), f"Expected capped grad 5/4, got {g[2].item()}"
    assert g[3].item() == 0.0, "Masked-out token must have exact zero grad"
    assert math.isclose(metrics["df_fkl/active_token_ratio"], 0.75, abs_tol=1e-6)

    # Zero active mask safety
    s_z = torch.randn(2, 3, requires_grad=True)
    loss_z, m_z = compute_onpolicy_reverse_kl_loss(s_z, torch.zeros(2, 3), torch.zeros(2, 3), torch.ones(2, 3))
    loss_z.backward()
    assert loss_z.item() == 0.0 and torch.all(s_z.grad == 0.0) and m_z["df_fkl/loss"] == 0.0


def test_positive_only_mask_gating_keeps_empty_gap():
    tok = _CharPieceTokenizer()
    seqs = [
        "<think>A</think>\n<search>who directed A</search>",  # row 0: EM=1 annotated search -> KEEP
        "<think>A</think>\n<search>who directed A</search>",  # row 1: EM=0 annotated search -> SKIP
        "<think>A</think>\n<search>who directed B</search>",  # row 2: EM=0 empty_gap search -> KEEP decision token!
        "<think>A</think>\n<answer>B</answer>",               # row 3: EM=1 answer -> KEEP
        "<think>A</think>\n<answer>A</answer>",               # row 4: EM=0 answer -> SKIP (no prefix clash!)
    ]
    enc = [tok.encode(s) for s in seqs]
    max_r = max(len(x) for x in enc)
    resp_t = torch.zeros((5, max_r), dtype=torch.long)
    resp_m = torch.zeros((5, max_r), dtype=torch.long)
    for i, r in enumerate(enc):
        resp_t[i, : len(r)] = torch.tensor(r)
        resp_m[i, : len(r)] = 1

    batch = DataProto.from_dict(
        tensors={"responses": resp_t, "response_mask": resp_m},
        non_tensors={"episode_rewards": np.array([1.0, 0.0, 0.0, 1.0, 0.0], dtype=object)},
    )
    priv = [
        Selection("- Film A", 1.0, 1.0, 1.0, False, False, False, 0, has_evidence=True),
        Selection("- Film A", 1.0, 1.0, 1.0, False, False, False, 0, has_evidence=True),
        Selection("", 0.0, 0.0, 0.0, True, False, False, 1, has_evidence=True),
        None,
        None,
    ]
    fkl_m, metrics = build_df_fkl_mask(batch, tok, resp_m, priv, empty_gap_decision_only=True, positive_only=True)
    assert fkl_m[0].sum().item() > 1
    assert fkl_m[1].sum().item() == 0
    assert fkl_m[2].sum().item() == 1
    assert fkl_m[3].sum().item() >= 1
    assert fkl_m[4].sum().item() == 0
    assert metrics["df_fkl/skipped_neg_rows"] == 2.0
    assert metrics["df_fkl/empty_gap_rows"] == 1.0


if __name__ == "__main__":
    test_topk_fkl_exact_math_and_autograd()
    test_rmpad_and_dense_equivalence()
    test_zero_active_mask_safe_backward()
    test_build_df_fkl_mask_routing_and_empty_gap_cue()
    test_all_wrong_zero_adv_still_gets_constructive_fkl_gradient()
    test_config_validation_df_fkl_and_cf_comp()
    test_onpolicy_reverse_kl_direction_bounds_and_rkl_actor()
    test_positive_only_mask_gating_keeps_empty_gap()
    print("ALL test_df_fkl CHECKS PASSED!")
