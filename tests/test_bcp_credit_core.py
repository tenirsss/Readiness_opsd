"""CPU-only unit tests for `scripts/bcp/bcp_credit_core.py` (BrowseComp-Plus OPSD + CDE CF).

All test cases use purely synthetic fictional entities (ZERO BrowseComp-Plus plaintext data).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import tempfile

import torch

from scripts.bcp.bcp_credit_core import (
    BCPEvidenceUnit,
    BCPQuestionEvidence,
    DIRECT_ACT_SHELL,
    apply_bcp_dual_modulation,
    apply_bcp_hindsight_ns_advantages,
    compute_bcp_cf_log_odds,
    compute_bcp_hindsight_ns_modulation,
    extract_visited_docids,
    load_compressed_evidence,
    parse_single_sequence_trajectory,
    prepare_bcp_cf_pairs,
    prepare_bcp_hindsight_ns,
    select_bcp_frontier,
)


class _WhitespaceTokenizer:
    """Deterministic offset-aware synthetic tokenizer for CPU unit tests (no HF download needed)."""

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [abs(hash(tok)) % 50000 + 1 for tok in text.split()]

    def __call__(self, text: str, add_special_tokens: bool = False, return_offsets_mapping: bool = False):
        ids = []
        offsets = []
        pos = 0
        for tok in text.split():
            start = text.index(tok, pos)
            end = start + len(tok)
            pos = end
            ids.append(abs(hash(tok)) % 50000 + 1)
            offsets.append((start, end))
        out = {"input_ids": ids}
        if return_offsets_mapping:
            out["offset_mapping"] = offsets
        return out


def _make_synthetic_question_ev() -> BCPQuestionEvidence:
    u1 = BCPEvidenceUnit(
        docid="D101",
        title_or_entity="Valoria Tower",
        key_facts=("Valoria Tower was designed by architect Henrik Solberg in 1924.",),
        anchor_entities=("Valoria Tower", "Henrik Solberg"),
        contains_answer=False,
        serialized="- [docid=D101] Valoria Tower: Designed by architect Henrik Solberg in 1924.",
        is_gold=True,
    )
    u2 = BCPEvidenceUnit(
        docid="D202",
        title_or_entity="Henrik Solberg",
        key_facts=("Henrik Solberg was born in the coastal town of Kestrel Bay.",),
        anchor_entities=("Henrik Solberg", "Kestrel Bay"),
        contains_answer=True,
        serialized="- [docid=D202] Henrik Solberg: Born in Kestrel Bay.",
        is_gold=True,
    )
    u3 = BCPEvidenceUnit(
        docid="D303",
        title_or_entity="Kestrel Bay Museum",
        key_facts=("Kestrel Bay Museum archives maritime blueprints.",),
        anchor_entities=("Kestrel Bay Museum", "Kestrel Bay"),
        contains_answer=False,
        serialized="- [docid=D303] Kestrel Bay Museum: Archives maritime blueprints.",
        is_gold=False,
    )
    return BCPQuestionEvidence(
        query_id="syn_q1",
        gold_docids=("D101", "D202"),
        evidence_docids=("D101", "D202", "D303"),
        units=(u1, u2, u3),
    )


def test_extract_visited_docids_formats():
    tr_json = '<tool_response>[{"docid": "D101", "snippet": "alpha"}, {"doc_id": 202}]</tool_response>'
    tr_txt = "<tool_response>[docid=D303] text here\ndocid: D404\nDocument ID: D101</tool_response>"
    tr_malformed = "<tool_response>{broken json 'docid': 'D505'}</tool_response>"
    got = extract_visited_docids(tr_json + "\n" + tr_txt + "\n" + tr_malformed)
    assert got == ("D101", "202", "D303", "D404", "D505"), f"unexpected docids: {got}"


def test_dynamic_frontier_remaining_hop_and_empty_gap():
    qev = _make_synthetic_question_ev()
    q_text = "Where was the architect of Valoria Tower born?"

    # Turn 0: no tool responses yet -> only D101 (Valoria Tower) is hop-reachable!
    sel0 = select_bcp_frontier(qev, q_text, [])
    assert sel0.has_evidence is True
    assert sel0.empty_gap is False
    assert sel0.fallback is False
    assert sel0.selected_docids == ("D101",), f"expected only hop-1 D101, got {sel0.selected_docids}"
    assert "D202" not in sel0.text

    # Turn 1: agent retrieved D101 mentioning Henrik Solberg -> D101 masked out, D202 becomes reachable!
    tr1 = '<tool_response>{"docid": "D101", "text": "Valoria Tower was built by Henrik Solberg."}</tool_response>'
    sel1 = select_bcp_frontier(qev, q_text, [tr1])
    assert sel1.empty_gap is False
    assert sel1.visited_docids == ("D101",)
    assert "D101" not in sel1.remaining_docids
    assert sel1.selected_docids == ("D202",), f"expected hop-2 D202, got {sel1.selected_docids}"

    # Turn 2: agent retrieved both gold docs D101 and D202 -> empty_gap=True even though non-gold D303 unvisited!
    tr2 = '<tool_response>{"docid": "D202", "text": "Henrik Solberg was born in Kestrel Bay."}</tool_response>'
    sel2 = select_bcp_frontier(qev, q_text, [tr1, tr2], empty_gap_mode="penalize")
    assert sel2.empty_gap is True
    assert sel2.text == ""
    assert sel2.suppress is False

    # Fallback when remaining units have no anchor overlap in question/docs
    sel_fb = select_bcp_frontier(qev, "Completely unrelated prompt tokens", [])
    assert sel_fb.fallback is True
    assert set(sel_fb.selected_docids) == {"D101", "D202", "D303"}

    # Zero-leak loader filter by allowed_qids
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "ev.jsonl"
        rows = [
            {
                "query_id": "train_1",
                "gold_docids": ["D101"],
                "evidence_docids": ["D101"],
                "evidence_units": [
                    {
                        "docid": "D101",
                        "is_gold": True,
                        "title_or_entity": "Valoria Tower",
                        "key_facts": ["Fact A."],
                        "anchor_entities": ["Valoria Tower"],
                        "contains_answer": True,
                        "serialized": "- [docid=D101] Valoria Tower: Fact A.",
                    }
                ],
            },
            {
                "query_id": "test_secret_999",
                "gold_docids": ["D999"],
                "evidence_docids": ["D999"],
                "evidence_units": [],
            },
        ]
        p.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
        loaded = load_compressed_evidence(p, allowed_qids=["train_1"])
        assert list(loaded.keys()) == ["train_1"]


def _build_chatml_traj(q: str, doc1: tuple[str, str], doc2: tuple[str, str], final_ans: str, doc3: tuple[str, str] | None = None) -> str:
    parts = [
        "<|im_start|>system\nYou are a search agent.<|im_end|>",
        f"<|im_start|>user\n{q}<|im_end|>",
        '<|im_start|>assistant\n<think>First hop reasoning</think>\n<tool_call>{"name": "search", "arguments": {"query": "first hop"}}</tool_call><|im_end|>',
        f'<|im_start|>user\n<tool_response>{{"docid": "{doc1[0]}", "text": "{doc1[1]}"}}</tool_response><|im_end|>',
        '<|im_start|>assistant\n<think>Second hop reasoning</think>\n<tool_call>{"name": "search", "arguments": {"query": "second hop"}}</tool_call><|im_end|>',
        f'<|im_start|>user\n<tool_response>{{"docid": "{doc2[0]}", "text": "{doc2[1]}"}}</tool_response><|im_end|>',
    ]
    if doc3 is not None:
        parts.extend([
            '<|im_start|>assistant\n<think>Third hop reasoning</think>\n<tool_call>{"name": "search", "arguments": {"query": "third hop"}}</tool_call><|im_end|>',
            f'<|im_start|>user\n<tool_response>{{"docid": "{doc3[0]}", "text": "{doc3[1]}"}}</tool_response><|im_end|>',
        ])
    parts.append(f"<|im_start|>assistant\n<think>Final synthesis</think>\nExact Answer: {final_ans}<|im_end|>")
    return "\n".join(parts)


def test_single_sequence_parser_and_cf_pairs():
    tok = _WhitespaceTokenizer()
    seq_unann = _build_chatml_traj(
        "Where was the architect born?",
        ("D1", "Valoria Tower architect Henrik Solberg"),
        ("D2", "Henrik Solberg born Kestrel Bay"),
        "Kestrel Bay",
    )
    turns = parse_single_sequence_trajectory(seq_unann)
    assert len(turns) == 3
    assert [t.action_type for t in turns] == ["tool_call", "tool_call", "answer"]
    assert [t.search_k for t in turns] == [1, 2, 0]
    assert turns[1].tool_response_docids == ("D2",)
    assert turns[2].action_text == "Exact Answer: Kestrel Bay"

    # unannotated_only=True skips has_evidence=True; enable_k1=False skips k=1!
    trajs = [
        {"uid": "q_unann", "text": seq_unann, "has_evidence": False},
        {"uid": "q_ann", "text": seq_unann, "has_evidence": True},
    ]
    pairs, stats = prepare_bcp_cf_pairs(trajs, tokenizer=tok, enable_k1=False, unannotated_only=True)
    assert len(pairs) == 1
    assert stats["bcp_cf/skipped_annotated_trajs"] == 1.0
    p = pairs[0]
    assert p.uid == "q_unann" and p.search_k == 2
    assert p.factual_prompt.endswith(DIRECT_ACT_SHELL)
    assert p.ablated_prompt.endswith(DIRECT_ACT_SHELL)
    assert "Henrik Solberg born Kestrel Bay" in p.factual_prompt
    assert "Henrik Solberg born Kestrel Bay" not in p.ablated_prompt
    assert "<tool_response></tool_response>" in p.ablated_prompt
    # Turn 1 observation D1 must remain untouched in ablated_prompt!
    assert "Valoria Tower architect Henrik Solberg" in p.ablated_prompt
    assert p.direct_action_text == "Exact Answer: Kestrel Bay"
    assert len(p.action_token_indices) > 0


def test_wave3_zero_bias_dedup_global_sigma_and_empty_gap_override():
    tok = _WhitespaceTokenizer()
    # 4 rollouts for same unannotated uid:
    # - 0 (A>0, doc D_good, high U=2.0)
    # - 1 (A>0, doc D_dup, U=0.4)   \ same obs_key D_dup -> dedup pooled to 0.3!
    # - 2 (A>0, doc D_dup, U=0.2)   /
    # - 3 (A<0, doc D_bad, U=5.0)   -> must be STRICTLY 0.0 under uid_k_pos_only!
    # Plus a k=3 pair on traj 0 and 1 with tiny 20x weaker U difference (0.05 vs 0.00)
    # to verify global_std attenuates weak k=3 noise instead of amplifying it!
    t0 = _build_chatml_traj("Q", ("D0", "ctx0"), ("D_good", "good doc"), "Ans", doc3=("D3a", "tiny a"))
    t1 = _build_chatml_traj("Q", ("D0", "ctx0"), ("D_dup", "dup doc"), "Ans", doc3=("D3b", "tiny b"))
    t2 = _build_chatml_traj("Q", ("D0", "ctx0"), ("D_dup", "dup doc"), "Ans")
    t3 = _build_chatml_traj("Q", ("D0", "ctx0"), ("D_bad", "poison doc"), "Wrong")

    trajs = [
        {"uid": "u1", "text": t0, "has_evidence": False},
        {"uid": "u1", "text": t1, "has_evidence": False},
        {"uid": "u1", "text": t2, "has_evidence": False},
        {"uid": "u1", "text": t3, "has_evidence": False},
    ]
    pairs, _ = prepare_bcp_cf_pairs(trajs, tokenizer=tok, enable_k1=False, unannotated_only=True)
    # Expect: (traj0,k2), (traj0,k3), (traj1,k2), (traj1,k3), (traj2,k2), (traj3,k2) -> 6 pairs
    assert len(pairs) == 6

    u_map = {
        (0, 2): 2.0,
        (0, 3): 0.05,
        (1, 2): 0.4,
        (1, 3): 0.00,
        (2, 2): 0.2,
        (3, 2): 5.0,
    }
    flps = [torch.full((len(p.direct_action_ids),), u_map[(p.traj_index, p.search_k)]) for p in pairs]
    alps = [torch.zeros((len(p.direct_action_ids),)) for p in pairs]

    max_len = max(len(tok.encode(tr["text"])) for tr in trajs) + 4
    adv = torch.zeros((4, max_len), dtype=torch.float32)
    adv[0] = 1.0
    adv[1] = 1.0
    adv[2] = 1.0
    adv[3] = -1.0

    log_odds, metrics = compute_bcp_cf_log_odds(
        pairs,
        flps,
        alps,
        seq_shape=(4, max_len),
        advantages=adv,
        beta_post=0.45,
        clip_post=3.0,
        dedup_doc_u=True,
        center_scope="uid_k_pos_only",
        scale_scope="global",
    )

    # 1. Exact zero covariance bias: E[sign(A) * I_post] == 0
    assert abs(metrics["post_readiness/cf_signed_i_post_mean"]) < 1e-6
    # 2. Negative-advantage traj 3 strictly gets 0.0 under uid_k_pos_only
    assert torch.all(log_odds[3] == 0.0)
    # 3. Same-doc pooling: traj 1 and traj 2 (both D_dup at k=2) receive IDENTICAL log_odds!
    p1_k2 = next(p for p in pairs if p.traj_index == 1 and p.search_k == 2)
    p2_k2 = next(p for p in pairs if p.traj_index == 2 and p.search_k == 2)
    p0_k2 = next(p for p in pairs if p.traj_index == 0 and p.search_k == 2)
    v0_k2 = log_odds[0, p0_k2.action_token_indices[0]].item()
    v1_k2 = log_odds[1, p1_k2.action_token_indices[0]].item()
    v2_k2 = log_odds[2, p2_k2.action_token_indices[0]].item()
    assert math.isclose(v1_k2, v2_k2, abs_tol=1e-6), f"dedup failed: {v1_k2} vs {v2_k2}"
    assert v0_k2 > 0.0 > v1_k2
    assert math.isclose(v0_k2 + v1_k2 + v2_k2, 0.0, abs_tol=1e-5)
    # 4. Global sigma attenuation: weak k=3 diff (0.05) stays >>10x smaller than strong k=2 diff (1.7)!
    assert metrics["post_readiness/cf_i_post_k3_abs_mean"] < 0.05 * metrics["post_readiness/cf_i_post_k2_abs_mean"]

    # 5. Dual modulation: union mask preserves unannotated CF credit & empty_gap strictly overrides to -1.0!
    student_lp = torch.zeros((4, max_len))
    teacher_lp = torch.zeros((4, max_len))
    resp_mask = torch.ones((4, max_len))
    # Empty ex-ante action_mask on traj 0 (unannotated) -> union mask must still apply post_log_odds!
    action_mask = torch.zeros((4, max_len))
    policy = torch.zeros((4, max_len), dtype=torch.int8)
    # Force empty_gap=-1 on traj 0's k=2 tool_call tokens -> must override positive v0_k2 to -1.0!
    new_adv_normal, _ = apply_bcp_dual_modulation(
        adv, student_lp, teacher_lp, resp_mask, action_mask=action_mask, post_log_odds=log_odds, sign_post_by_adv=True
    )
    assert new_adv_normal[0, p0_k2.action_token_indices[0]].item() > 1.0

    policy[0, list(p0_k2.action_token_indices)] = -1
    new_adv_empty, _ = apply_bcp_dual_modulation(
        adv,
        student_lp,
        teacher_lp,
        resp_mask,
        action_mask=action_mask,
        post_log_odds=log_odds,
        search_score_policy=policy,
        sign_post_by_adv=True,
    )
    assert math.isclose(new_adv_empty[0, p0_k2.action_token_indices[0]].item(), 0.8, abs_tol=1e-5)


def test_ablate_preserves_budget_countdown_line():
    traj = (
        "<|im_start|>system\nYou are a search agent.<|im_end|>\n"
        "<|im_start|>user\nWho built Valoria Tower?<|im_end|>\n"
        '<|im_start|>assistant\n<think>First</think>\n<tool_call>{"name":"search","arguments":{"query":"q1"}}</tool_call><|im_end|>\n'
        "<|im_start|>user\n<tool_response>[docid=D1] First doc.\n[Budget: 13/14 turns remaining]</tool_response><|im_end|>\n"
        '<|im_start|>assistant\n<think>Second</think>\n<tool_call>{"name":"search","arguments":{"query":"q2"}}</tool_call><|im_end|>\n'
        "<|im_start|>user\n<tool_response>[docid=D2] Secret doc content.\n[Budget: 12/14 turns remaining]</tool_response><|im_end|>\n"
        "<|im_start|>assistant\n<think>Done</think>\nExact Answer: Henrik Solberg<|im_end|>"
    )
    pairs, _ = prepare_bcp_cf_pairs(
        [{"uid": "q_budget", "text": traj, "has_evidence": False}],
        tokenizer=_WhitespaceTokenizer(),
        enable_k1=False,
        unannotated_only=True,
    )
    assert len(pairs) == 1
    p = pairs[0]
    assert "Secret doc content." in p.factual_prompt
    assert "Secret doc content." not in p.ablated_prompt
    assert "[Budget: 12/14 turns remaining]" in p.ablated_prompt
    assert "[Budget: 13/14 turns remaining]" in p.ablated_prompt
    assert "<tool_response>\n[Budget: 12/14 turns remaining]\n</tool_response>" in p.ablated_prompt


def test_bcp_hindsight_ns_od_free_and_budget_preservation():
    tok = _WhitespaceTokenizer()
    # Traj 0 (A=+1, K=3): hop1 + hop2 + redundant hop3 (with [Budget: ...] notices)
    t0 = (
        "<|im_start|>system\nYou are a search agent.<|im_end|>\n"
        "<|im_start|>user\nWhere was Henrik born?<|im_end|>\n"
        '<|im_start|>assistant\n<think>H1</think>\n<tool_call>{"name":"search","arguments":{"query":"valoria"}}</tool_call><|im_end|>\n'
        "<|im_start|>user\n<tool_response>[docid=D1] Valoria architect Henrik.\n[Budget: 13/14 turns remaining]</tool_response><|im_end|>\n"
        '<|im_start|>assistant\n<think>H2</think>\n<tool_call>{"name":"search","arguments":{"query":"henrik"}}</tool_call><|im_end|>\n'
        "<|im_start|>user\n<tool_response>[docid=D2] Henrik born Kestrel Bay.\n[Budget: 12/14 turns remaining]</tool_response><|im_end|>\n"
        '<|im_start|>assistant\n<think>H3</think>\n<tool_call>{"name":"search","arguments":{"query":"henrik bay"}}</tool_call><|im_end|>\n'
        "<|im_start|>user\n<tool_response>[docid=D3] Henrik from Kestrel Bay.\n[Budget: 11/14 turns remaining]</tool_response><|im_end|>\n"
        "<|im_start|>assistant\n<think>Done</think>\nExact Answer: Kestrel Bay<|im_end|>"
    )
    # Traj 1 (A=+1, K=2): Turn 1 alone nailed it (k*=1!), Turn 2 duplicated it (overdetermination!)
    t1 = (
        "<|im_start|>system\nYou are a search agent.<|im_end|>\n"
        "<|im_start|>user\nWhere was Henrik born?<|im_end|>\n"
        '<|im_start|>assistant\n<think>H1</think>\n<tool_call>{"name":"search","arguments":{"query":"valoria henrik"}}</tool_call><|im_end|>\n'
        "<|im_start|>user\n<tool_response>[docid=D12] Valoria architect Henrik born Kestrel Bay.\n[Budget: 13/14 turns remaining]</tool_response><|im_end|>\n"
        '<|im_start|>assistant\n<think>H2</think>\n<tool_call>{"name":"search","arguments":{"query":"kestrel"}}</tool_call><|im_end|>\n'
        "<|im_start|>user\n<tool_response>[docid=D2] Henrik born Kestrel Bay.\n[Budget: 12/14 turns remaining]</tool_response><|im_end|>\n"
        "<|im_start|>assistant\n<think>Done</think>\nExact Answer: Kestrel Bay<|im_end|>"
    )
    # Traj 2 (A=-1, K=2): losing trajectory -> must be pre-filtered out!
    t2 = t1.replace("Kestrel Bay<|im_end|>", "Wrong City<|im_end|>")
    trajs = [
        {"uid": "q_bcp", "text": t0},
        {"uid": "q_bcp", "text": t1},
        {"uid": "q_bcp", "text": t2},
    ]
    max_len = max(len(tok.encode(tr["text"])) for tr in trajs) + 4
    adv = torch.zeros((3, max_len), dtype=torch.float32)
    adv[0] = 1.0
    adv[1] = 1.0
    adv[2] = -1.0

    hs_trajs, queries, p_stats = prepare_bcp_hindsight_ns(
        trajs, adv, tokenizer=tok, nec_mode="dual_max", enable_k1=True,
        enable_necessity=True, enable_sufficiency=True, od_free=True, preserve_budget_line=True,
    )
    assert len(hs_trajs) == 2 and p_stats["bcp_hs/winning_multi_trajs"] == 2.0
    # Verify [Budget: ...] preserved inside LOO ablated prompts while doc text is removed!
    loo_t0_k2 = next(q for q in queries if q.traj_slot == 0 and q.kind == "loo" and q.search_k == 2)
    assert "Henrik born Kestrel Bay." not in loo_t0_k2.prompt_text
    assert "[Budget: 12/14 turns remaining]" in loo_t0_k2.prompt_text
    assert "Valoria architect Henrik." in loo_t0_k2.prompt_text

    lp_vals = {
        # slot 0 (K=3, k*=2)
        (0, "term_f", 0): -0.20, (0, "base", 0): -2.80,
        (0, "loo", 1): -0.90,
        (0, "loo", 2): -0.25, (0, "br_f", 2): -0.20, (0, "br_a", 2): -0.25,
        (0, "suf", 2): -1.60,
        (0, "loo", 3): -0.22, (0, "suf", 3): -0.23,
        # slot 1 (K=2, k*=1)
        (1, "term_f", 0): -0.20, (1, "base", 0): -2.80,
        (1, "loo", 1): -0.23,
        (1, "loo", 2): -0.22, (1, "suf", 2): -0.22,
    }
    qlps = [torch.full((len(q.target_action_ids),), lp_vals[(q.traj_slot, q.kind, q.search_k)]) for q in queries]
    mod, m = compute_bcp_hindsight_ns_modulation(
        hs_trajs, queries, qlps, seq_shape=(3, max_len),
        lambda_post=0.2, beta_post=0.45, clip_post=3.0,
        enable_k1=True, enable_necessity=True, enable_sufficiency=True,
        suf_thresh=0.15, od_free=True, dedup_doc_u=True, scale_scope="global",
    )
    assert abs(m["bcp_hs/signed_i_nec_mean"]) < 1e-6
    assert m["bcp_hs/od_demasked_count"] == 2.0
    assert m["bcp_hs/suf_penalized_count"] == 2.0
    # Traj 1's de-masked k=1 gets positive boost; Traj 1's redundant k=2 gets -0.2; losing Traj 2 untouched!
    t1_k1_cols = list(hs_trajs[1].turns[0].action_token_indices)
    t1_k2_cols = list(hs_trajs[1].turns[1].action_token_indices)
    t0_k3_cols = list(hs_trajs[0].turns[2].action_token_indices)
    assert mod[1, t1_k1_cols].mean().item() > 0.0
    assert torch.allclose(mod[1, t1_k2_cols], torch.full((len(t1_k2_cols),), -0.2))
    assert torch.allclose(mod[0, t0_k3_cols], torch.full((len(t0_k3_cols),), -0.2))
    assert torch.all(mod[2] == 0.0)
    new_adv = apply_bcp_hindsight_ns_advantages(adv, mod, torch.ones_like(adv))
    assert new_adv[1, t1_k1_cols[0]].item() > 1.0
    assert math.isclose(new_adv[1, t1_k2_cols[0]].item(), 0.8, abs_tol=1e-5)
    assert torch.allclose(new_adv[2], adv[2])


if __name__ == "__main__":
    test_extract_visited_docids_formats()
    test_dynamic_frontier_remaining_hop_and_empty_gap()
    test_single_sequence_parser_and_cf_pairs()
    test_wave3_zero_bias_dedup_global_sigma_and_empty_gap_override()
    test_ablate_preserves_budget_countdown_line()
    test_bcp_hindsight_ns_od_free_and_budget_preservation()
    print("ALL test_bcp_credit_core CHECKS PASSED!")
