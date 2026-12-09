"""Check default exactness, skipped teacher calls, and additive GRPO credit."""
import argparse
from pathlib import Path
import subprocess
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import torch
from hydra import compose, initialize_config_dir
from transformers import AutoTokenizer

from tests.test_post_readiness_sanity import make_batch, check_cpu, encode
from verl import DataProto
from verl.trainer.ppo.evisd_ray_trainer import EviSDRayTrainer
from verl.trainer.ppo.evisd_utils import apply_evisd_advantage_modulation
from verl.trainer.ppo.post_readiness import (
    DEFAULT_SHELL, apply_additive_bonus, apply_post_readiness, compute_additive_bonus, compute_modulation,
    post_enabled, prepare_traces, score_boundaries, validate_post_config, zero_outcome_group_ratio,
)
from verl.trainer.ppo.ray_trainer import compute_advantage

REPO = Path(__file__).resolve().parents[1]
MODEL = REPO / "models/Qwen/Qwen2.5-3B-Instruct"


def config():
    with initialize_config_dir(config_dir=str(REPO / "verl/trainer/config"), version_base=None):
        return compose(config_name="ppo_trainer", overrides=[
            "algorithm.adv_estimator=grpo", "actor_rollout_ref.actor.use_kl_loss=True", "env.env_name=search",
            "data.max_prompt_length=4096", "data.max_response_length=512",
            "algorithm.evisd.enable=True", "algorithm.evisd.enable_teacher=False",
            "post_readiness.enable=True", "post_readiness.injection_mode=additive_pbrs",
        ])


def check_legacy(tok):
    check_cpu(tok)
    # The original EviSD pre-injection formula remains bit-exact with post disabled.
    module = ModuleType("original_evisd")
    source = subprocess.check_output(["git", "-C", str(REPO), "show",
                                      "HEAD:verl/trainer/ppo/evisd_utils.py"], text=True)
    exec(compile(source, "original_evisd.py", "exec"), module.__dict__)
    gen = torch.Generator().manual_seed(42)
    tensors = [torch.randn((4, 7), generator=gen) for _ in range(3)]
    mask = torch.ones((4, 7))
    expected, _ = module.apply_evisd_advantage_modulation(*tensors, mask, beta=5)
    actual, _ = apply_evisd_advantage_modulation(*tensors, mask, beta=5)
    assert torch.equal(expected, apply_post_readiness(tensors[0], actual))
    # Compare the existing driver route against the legacy multiplicative functions.
    cfg = config()
    cfg.post_readiness.injection_mode = "multiplicative"
    cases = trajectory(tok, "legacy", "q", "nq")
    batch = make_batch(tok, cases)
    traces, _ = prepare_traces(batch, tok, DEFAULT_SHELL, 4608)
    scores = {"readiness": torch.tensor([[0., 9., 7.]]), "boundary_prob": torch.ones(1, 3)}
    worker = SimpleNamespace(world_size=1, compute_post_readiness=lambda _: DataProto.from_dict(tensors=scores))
    trainer = SimpleNamespace(config=cfg, tokenizer=tok, ref_policy_wg=worker)
    old_mod, old_log = compute_modulation(traces, scores, batch.batch["response_mask"].shape, .2, 1.)
    mod, log = EviSDRayTrainer._compute_post_readiness(trainer, batch)
    assert torch.equal(old_mod, mod) and old_log == log
    base = torch.ones_like(mod)
    assert torch.equal(apply_post_readiness(base, base, old_mod), apply_post_readiness(base, base, mod))
    print("Legacy EviSD and multiplicative readiness maximum advantage error: 0.0", flush=True)


def check_teacher_gate():
    for enabled, weight in ((False, .2), (True, 0.)):
        cfg = config()
        cfg.algorithm.evisd.enable_teacher = enabled
        cfg.algorithm.evisd["lambda"] = weight
        validate_post_config(cfg)
        actor = SimpleNamespace(compute_log_prob=Mock(side_effect=AssertionError("unexpected teacher forward")))
        trainer = SimpleNamespace(config=cfg, actor_rollout_wg=actor)
        trainer._compute_teacher_log_probs = EviSDRayTrainer._compute_teacher_log_probs.__get__(trainer)
        with patch("verl.trainer.ppo.evisd_ray_trainer.build_evisd_teacher_batch") as builder:
            batch = SimpleNamespace(batch={})
            timing = {}
            EviSDRayTrainer._score_teacher_for_step(trainer, batch, timing, None, None)
            builder.assert_not_called()
            actor.compute_log_prob.assert_not_called()
            assert not batch.batch and not timing
    print("Teacher prompt calls=0, teacher forward calls=0 (explicit off and lambda=0)", flush=True)


def trajectory(tok, tid, uid, source):
    from agent_system.environments.prompts.search import SEARCH_TEMPLATE_NO_HIS

    hot = source == "hotpotqa"
    question = ("Which country contains the capital of the region named in this novel?" if hot else
                "Who wrote Pride and Prejudice?")
    initial = tok.apply_chat_template([{"role": "user", "content": SEARCH_TEMPLATE_NO_HIS.format(
        task_description=question)}], tokenize=True, add_generation_prompt=True)
    texts = ["<think>I should look for a relevant passage.</think><search> first query </search>",
             "<think>I can verify the missing detail.</think><search> second query </search>",
             "<think>I have reached an answer.</think><answer>an answer</answer>"]
    docs = [f"<documents>Doc 1: Evidence {tid}\n" +
            ("The capital is situated in the country identified by the next passage." if hot
             else "Pride and Prejudice is a novel written by Jane Austen.") + "</documents>",
            "<documents>Doc 1: Related evidence\nA related page describes a separate entity.</documents>",
            ""]
    return [dict(traj_uid=tid, uid=uid, turn_step=i, prompt=initial if i == 0 else initial+encode(tok, docs[i-1]),
                 response=text, search_feedback=docs[i], data_source=source, is_action_valid=True)
            for i,text in enumerate(texts)]


def check_masks(tok, cfg):
    cases = trajectory(tok, "fixture", "same", "hotpotqa")
    malformed = trajectory(tok, "malformed", "separate", "hotpotqa")[:1]
    malformed[0]["response"] = "<think><documents>spoof</documents></think><search> bad </search>"
    batch = make_batch(tok, cases + malformed)
    scores = {"readiness": torch.tensor([[0., 7.5, -22.5]])}
    base = batch.batch["response_mask"].float() * 0.25
    post = cfg.post_readiness
    for scope in ("turn_full", "action_only"):
        post.token_scope = scope
        traces, _ = prepare_traces(batch, tok, DEFAULT_SHELL, 4608, token_scope=scope)
        assert [len(t.turns) for t in traces] == [2, 0]
        bonus, stats = compute_additive_bonus(traces, scores, base.shape, post)
        expect = torch.zeros_like(bonus)
        for i, value in enumerate((.075, -.15)):
            text = cases[i]["response"]
            offsets = tok(text, add_special_tokens=False, return_offsets_mapping=True).offset_mapping
            start = text.index("<search>") if scope == "action_only" else 0
            cols = [j for j, (a,b) in enumerate(offsets) if b > start and b > a]
            expect[i, cols] = value
            assert bonus[i, cols].count_nonzero() == len(cols)
        assert torch.equal(bonus, expect)
        assert not bonus[2:].count_nonzero()
        assert stats["readiness/clip_sat_ratio"] == .5
        updated = apply_additive_bonus(base, bonus, "keep")
        assert torch.equal(updated[2:], base[2:])
        assert torch.equal(updated, base + expect)
        # Observation tokens are in the prompt and outside the response mask; response padding is untouched.
        prompt_width = batch.batch["input_ids"].shape[1] - bonus.shape[1]
        full_bonus = torch.nn.functional.pad(bonus, (prompt_width, 0))
        assert not full_bonus[:, :prompt_width].count_nonzero()
        assert not bonus[~batch.batch["response_mask"].bool()].count_nonzero()
        assert torch.equal(apply_additive_bonus(torch.zeros_like(base), bonus, "keep"), bonus)
        assert not apply_additive_bonus(torch.zeros_like(base), bonus, "mask_zero_adv").count_nonzero()
    post.norm_mode = "group_centered"
    centered, _ = compute_additive_bonus(traces, {"readiness": torch.tensor([[0., 2., 4.]])}, base.shape, post)
    assert not centered.count_nonzero()
    post.norm_mode = "zero_preserving_clip"
    equal, _ = compute_additive_bonus(traces, {"readiness": torch.zeros(1, 3)}, base.shape, post)
    assert not equal.count_nonzero()
    empty, _ = compute_additive_bonus([], None, base.shape, post)
    assert not empty.count_nonzero()
    post.alpha = 0
    assert not post_enabled(cfg)
    post.alpha = .15
    print("Both token scopes: exact per-turn increments, zero prompt/answer/padding increments; centered/zero policies OK")


def check_gpu(tok, cfg, model_path):
    from transformers import AutoModelForCausalLM

    if torch.cuda.device_count() != 1:
        raise RuntimeError("The GPU smoke test requires one visible GPU")
    torch.cuda.reset_peak_memory_stats()
    model = AutoModelForCausalLM.from_pretrained(
        model_path, dtype=torch.bfloat16, local_files_only=True, attn_implementation="flash_attention_2",
    ).cuda().eval()

    def rpc(payload):
        scores, masses = [], []
        for x in payload.batch.split(payload.meta_info["micro_batch_size"]):
            active = int(x["attention_mask"].sum(-1).max())
            s,p = score_boundaries(model, x["input_ids"][:, :active].cuda(), x["attention_mask"][:, :active].cuda(),
                                   x["boundary_positions"].cuda(), payload.meta_info["action_ids"])
            scores.append(s.cpu())
            masses.append(p.cpu())
        return DataProto.from_dict(tensors={"readiness": torch.cat(scores), "boundary_prob": torch.cat(masses)})

    cases = []
    for source in ("nq", "hotpotqa"):
        for i in range(4):
            cases.extend(trajectory(tok, f"{source}-{i}", f"{source}-{i//2}", source))
    batch = make_batch(tok, cases)
    outcomes = np.array([float(c["traj_uid"].endswith("-3")) for c in cases])
    batch.non_tensor_batch["episode_rewards"] = outcomes
    g = torch.zeros_like(batch.batch["response_mask"], dtype=torch.float32)
    g[:, 0] = torch.from_numpy(outcomes)
    batch.batch["token_level_rewards"] = g
    base = compute_advantage(batch, "grpo").batch["advantages"]
    zeros = torch.as_tensor([c["uid"].endswith("-0") for c in cases])
    assert torch.equal(base[zeros], torch.zeros_like(base[zeros]))
    fake_worker = SimpleNamespace(world_size=1, compute_post_readiness=rpc)
    trainer = SimpleNamespace(config=cfg, tokenizer=tok, ref_policy_wg=fake_worker)
    cfg.post_readiness.token_scope = "turn_full"
    bonus, stats = EviSDRayTrainer._compute_post_readiness(trainer, batch)
    result = apply_additive_bonus(base, bonus, "keep")
    assert torch.isfinite(result).all() and bonus[zeros].count_nonzero() > 0
    assert zero_outcome_group_ratio(batch, base) == .5
    for source in ("nq", "hotpotqa"):
        columns = [bonus[i][bonus[i]!=0] for i,c in enumerate(cases) if c["data_source"] == source]
        values = torch.cat(columns)
        assert len(values) and values.abs().max() <= cfg.post_readiness.alpha + 1e-6
        print(f"{source} b_k range: [{values.min():+.6f}, {values.max():+.6f}]")
    answers = torch.as_tensor([c["turn_step"] == 2 for c in cases])
    assert torch.equal(result[answers], base[answers])
    print("4090 BF16 4+4: no NaN/Inf; zero groups kept; peak GiB", torch.cuda.max_memory_allocated()/1024**3, stats)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gpu", action="store_true")
    p.add_argument("--model", type=Path, default=MODEL)
    args = p.parse_args()
    torch.set_num_threads(2)
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    cfg = config()
    validate_post_config(cfg)
    check_legacy(tok)
    check_teacher_gate()
    check_masks(tok, cfg)
    if args.gpu:
        check_gpu(tok, cfg, args.model)
