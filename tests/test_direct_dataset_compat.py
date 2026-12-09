"""Scan the direct corpus and exercise mixed-source EviSD credit on one node."""

import argparse
from collections import Counter
import json
from pathlib import Path
import subprocess
from types import ModuleType, SimpleNamespace

import numpy as np
import pyarrow.parquet as pq
import torch
from transformers import AutoTokenizer

from tests.test_dyn_frontier_sanity import (
    DEFAULT_MODEL, DISABLED, ENABLED, PRIOR_FALSE_POSITIVES, PROMPT_LIMIT, REPO,
    example, load_cases, make_batch, parquet_rows,
)
from verl import DataProto
from verl.trainer.ppo.evisd_ray_trainer import EviSDRayTrainer
from verl.trainer.ppo.evisd_teacher import (
    _extract_supporting_evidence, build_evisd_action_mask, build_evisd_teacher_batch,
)
from verl.trainer.ppo.evisd_utils import apply_evisd_advantage_modulation
from verl.trainer.ppo.post_readiness import apply_post_readiness
from verl.trainer.ppo.ray_trainer import compute_advantage
from verl.trainer.ppo.teacher_privilege import (
    Document, evidence_units, modulation_and_metrics, select_evidence, supporting_sentences,
)


def scan_direct(path):
    counts = Counter()
    nq_rows = []
    columns = ["data_source", "metadata", "env_kwargs", "reward_model", "extra_info"]
    for arrow_batch in pq.ParquetFile(path).iter_batches(batch_size=512, columns=columns):
        for row in arrow_batch.to_pylist():
            source = row["data_source"]
            counts[source] += 1
            metadata = row["metadata"]
            kwargs = row["env_kwargs"]
            truth = kwargs["ground_truth"]
            assert truth == row["reward_model"]["ground_truth"]
            assert truth == row["extra_info"]["tools_kwargs"]["search"]["create_kwargs"]["ground_truth"]
            assert truth["target"] and all(isinstance(a, str) and a.strip() for a in truth["target"])

            batch = SimpleNamespace(non_tensor_batch={"metadata": [metadata]})
            text = _extract_supporting_evidence(batch, 0)
            units = evidence_units(text, metadata)
            if source == "nq":
                assert not units and text == "None provided"
                counts["no_evidence"] += 1
                if len(nq_rows) < 4:
                    nq_rows.append(row)
                    if len(nq_rows) <= 3:
                        print(json.dumps({"source": source, "row": row["extra_info"]["index"],
                                          "question": kwargs["question"], "answers": truth["target"],
                                          "metadata": metadata}, ensure_ascii=False))
                continue

            assert source == "hotpotqa" and units
            counts["with_units"] += 1
            counts["with_valid_sentences"] += any(u.sentences for u in units)
            counts["all_teacher_units_verified"] += all(u.coverage_verifiable for u in units)
            ctx = metadata["context"]
            paragraphs = dict(zip(ctx["title"], ctx["sentences"], strict=True))
            facts = metadata["supporting_facts"]
            invalid = [(t, i, len(paragraphs.get(t) or []))
                       for t, i in zip(facts["title"], facts["sent_id"], strict=True)
                       if not 0 <= i < len(paragraphs.get(t) or [])]
            if invalid:
                counts["invalid_annotation_rows"] += 1
                counts["invalid_annotation_slots"] += len(invalid)
                if counts["invalid_annotation_rows"] <= 3:
                    print(json.dumps({"source": source, "row": row["extra_info"]["index"],
                                      "question": kwargs["question"], "answers": truth["target"],
                                      "invalid": invalid, "teacher": text}, ensure_ascii=False))
    assert counts["nq"] == 79168 and counts["hotpotqa"] == 90447
    assert counts["no_evidence"] == 79168 and counts["invalid_annotation_rows"] == 22
    print("Full direct scan:", json.dumps(dict(counts)), flush=True)
    return nq_rows


def check_malformed():
    # A valid sentence alongside an invalid slot cannot certify full coverage.
    meta = {"supporting_facts": {"title": ["Title", "Title", "Empty", " ", None], "sent_id": [0, -1, 0, 0, 0]},
            "context": {"title": ["Title", "Empty", None], "sentences": [["Unique verified fact."], None, []]}}
    assert supporting_sentences(meta) == {"Title": ["Unique verified fact.", None], "Empty": [None]}
    units = evidence_units("- Title\n- Empty", meta)
    selection = select_evidence(units, "Title?", [Document("Title", "Unique verified fact.")], ENABLED)
    assert selection.has_evidence and not selection.empty_gap and not selection.suppress


def legacy_teacher():
    legacy = ModuleType("evisd_teacher_upstream")
    source = subprocess.check_output(
        ["git", "-C", str(REPO), "show", "HEAD:verl/trainer/ppo/evisd_teacher.py"], text=True,
    )
    exec(compile(source, "HEAD:evisd_teacher.py", "exec"), legacy.__dict__)
    return legacy


def check_historical_coverage(tok):
    cases, count, _ = load_cases(tok)
    selections = []
    build_evisd_teacher_batch(make_batch(tok, cases), tok, PROMPT_LIMIT,
                              privilege_config=ENABLED, privilege_stats_out=selections)
    second = [(row["id"], selection) for row, selection in zip(cases, selections, strict=True)
              if row["category"] == "second_complete"]
    assert len(second) == 28 and PRIOR_FALSE_POSITIVES <= {key for key, _ in second}
    assert not any(selection.empty_gap for _, selection in second)
    redundant = [selection for row, selection in zip(cases, selections, strict=True)
                 if row["category"] == "redundant_after_full"]
    assert any(selection.empty_gap for selection in redundant)
    print(f"Historical replay: {count} trajectories, premature coverage 0/{len(second)}, "
          f"confirmed redundant {sum(s.empty_gap for s in redundant)}/{len(redundant)}", flush=True)


def check_mixed(tok, nq_rows, rpc):
    hp_rows = [row for _, row in list(parquet_rows())[:2]]
    # Two questions per source and two independent rollouts per question.
    rows = [row for pair in zip(hp_rows, nq_rows[:2], strict=True) for row in pair * 2]
    cases, sources, feedback, trajectories, groups = [], [], [], [], []
    for i, row in enumerate(rows):
        docs = ["<documents>Doc 1: General entry\nRetrieved observation about the topic.</documents>"]
        if row["env_kwargs"]["data_source"] == "hotpotqa":
            fact_groups = supporting_sentences(row["metadata"], max_docs=2)
            docs[0] = "<documents>" + "\n".join(
                f"Doc {j}: {title}\n{' '.join(sentences)}"
                for j, (title, sentences) in enumerate(fact_groups.items(), 1)
            ) + "</documents>"
        docs.append("<documents>Doc 1: Intermediate entry\nAdditional retrieved context.</documents>")
        history = []
        for k, obs in enumerate(docs):
            action = f"<search>bridge entity {i} round {k}</search>"
            cases.append(example(tok, row, k, history, "<think>Check evidence.</think>" + action))
            sources.append(row["env_kwargs"]["data_source"])
            feedback.append(obs)
            trajectories.append(f"trajectory-{i}")
            groups.append(f"question-{i // 4}-{i % 2}")
            history.append((action, obs))

    batch = make_batch(tok, cases)
    batch.non_tensor_batch.update(
        data_source=np.array(sources, dtype=object), search_feedback=np.array(feedback, dtype=object),
        traj_uid=np.array(trajectories, dtype=object), uid=np.array(groups, dtype=object),
        is_action_valid=np.ones(len(cases), dtype=bool),
    )
    # Scatter second turns ahead of first turns as sequence balancing may do.
    batch.reorder(torch.tensor(list(range(15, 0, -2)) + list(range(0, 16, 2))))
    response_mask = batch.batch["attention_mask"][:, PROMPT_LIMIT:]
    batch.batch["response_mask"] = response_mask
    turns = torch.as_tensor(batch.non_tensor_batch["turn_step"].astype(int))
    nq = torch.as_tensor(batch.non_tensor_batch["data_source"] == "nq")
    legacy = legacy_teacher()
    prefix_orig, prefix_off, prefix_dyn, selections = [], [], [], []
    orig = legacy.build_evisd_teacher_batch(batch, tok, PROMPT_LIMIT, teacher_info_out=prefix_orig)
    off = build_evisd_teacher_batch(batch, tok, PROMPT_LIMIT, teacher_info_out=prefix_off, privilege_config=DISABLED)
    dynamic = build_evisd_teacher_batch(batch, tok, PROMPT_LIMIT, teacher_info_out=prefix_dyn,
                                        privilege_config=ENABLED, privilege_stats_out=selections)
    assert prefix_orig == prefix_off
    for key in orig.batch.keys():
        assert torch.equal(orig.batch[key], off.batch[key]), key
        assert torch.equal(orig.batch[key][nq], dynamic.batch[key][nq]), key
    for i in nq.nonzero().flatten().tolist():
        assert prefix_orig[i] == prefix_dyn[i] == {"action_type": "search", "privileged_prefix": ""}
        assert not selections[i].has_evidence and not selections[i].empty_gap

    for row in (nq_rows[0], hp_rows[0]):
        answer_batch = make_batch(tok, [example(tok, row, 0, [], "<answer>sample</answer>")])
        info, selected = [], []
        build_evisd_teacher_batch(answer_batch, tok, PROMPT_LIMIT, teacher_info_out=info,
                                  privilege_config=ENABLED, privilege_stats_out=selected)
        assert info[0]["privileged_prefix"].startswith("[Privileged Hint]\nGolden Answers:\n- ")
        assert all(f"- {a}" in info[0]["privileged_prefix"] for a in row["env_kwargs"]["ground_truth"]["target"])
        assert selected == [None]

    teacher_lp = torch.where(nq[:, None], 0.0, 0.12).expand_as(response_mask)
    student_lp = torch.zeros_like(teacher_lp)
    action_mask = build_evisd_action_mask(batch, tok, response_mask)
    masked, _, policy = modulation_and_metrics(selections, action_mask, teacher_lp, student_lp)
    assert (policy[nq] == 0).all()
    assert (policy[~nq & (turns == 0)] == 1).all()
    assert (policy[~nq & (turns == 1)] == -1).all()
    rewards = torch.zeros_like(teacher_lp)
    rewards[:, 0] = torch.tensor([
        int(key.rsplit("-", 1)[1]) % 4 // 2 for key in batch.non_tensor_batch["traj_uid"]
    ])
    batch.batch["token_level_rewards"] = rewards
    base = compute_advantage(batch, "grpo").batch["advantages"]
    assert (base > 0).any() and (base < 0).any()
    pre, _, audit = apply_evisd_advantage_modulation(
        base, student_lp, teacher_lp, response_mask, masked, beta=5, evisd_lambda=0.2,
        return_intermediates=True, search_score_policy=policy,
    )
    assert torch.equal(pre[nq], base[nq])
    redundant = (~nq & (turns == 1))[:, None] & masked.bool()
    assert torch.equal(audit["evisd_bonus"][redundant], -0.2 * base[redundant].abs())

    config = SimpleNamespace(
        data=SimpleNamespace(max_prompt_length=PROMPT_LIMIT, max_response_length=512),
        post_readiness=SimpleNamespace(empty_think_shell="<think>\n\n</think>\n<",
                                      micro_batch_size_per_gpu=2, lambda_post=0.2, beta_post=1.0),
    )
    trainer = SimpleNamespace(config=config, tokenizer=tok,
                              ref_policy_wg=SimpleNamespace(world_size=1, compute_post_readiness=rpc))
    post, metrics = EviSDRayTrainer._compute_post_readiness(trainer, batch)
    assert metrics["post_readiness/valid_turns"] == 16, metrics
    assert post[nq].abs().sum() > 0 and post[~nq].abs().sum() > 0
    assert not (post[~action_mask.bool()] != 0).any()
    updated = apply_post_readiness(base, pre, post)
    assert torch.isfinite(updated).all() and torch.equal(updated.sign(), base.sign())
    assert torch.equal(updated, pre + base.abs() * post)
    print(f"Mixed 4 HotpotQA + 4 NQ, 16 turns: aligned masks, -0.2 only for verified full coverage, "
          f"finite and sign-safe; nonzero post tokens NQ={post[nq].count_nonzero()} "
          f"HotpotQA={post[~nq].count_nonzero()}", flush=True)


def fixture_rpc(payload):
    boundaries = payload.batch["boundary_positions"]
    assert boundaries.shape == (8, 3)
    margins = torch.tensor([[0.0, 0.25, 1.5]]).expand_as(boundaries)
    return DataProto.from_dict(tensors={"readiness": margins, "boundary_prob": torch.full_like(margins, 0.8)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=REPO / "data/searchR1_processed_direct/train.parquet")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--gpu", action="store_true", help="Also exercise boundary scoring on a single GPU")
    args = parser.parse_args()
    torch.set_num_threads(2)
    nq_rows = scan_direct(args.train)
    check_malformed()
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    check_historical_coverage(tok)
    check_mixed(tok, nq_rows, fixture_rpc)
    if args.gpu:
        from transformers import AutoModelForCausalLM
        from verl.trainer.ppo.post_readiness import score_boundaries

        assert torch.cuda.device_count() == 1
        torch.cuda.reset_peak_memory_stats()
        model = AutoModelForCausalLM.from_pretrained(
            args.model, local_files_only=True, torch_dtype=torch.bfloat16,
            attn_implementation="flash_attention_2",
        ).to("cuda").eval()

        @torch.inference_mode()
        def gpu_rpc(payload):
            batch = payload.batch
            margins, probabilities = [], []
            for start in range(0, len(batch), 2):
                micro = batch[start:start + 2].to("cuda")
                margin, probability = score_boundaries(
                    model, micro["input_ids"], micro["attention_mask"], micro["boundary_positions"],
                    payload.meta_info["action_ids"],
                )
                margins.append(margin.cpu())
                probabilities.append(probability.cpu())
            return DataProto.from_dict(tensors={"readiness": torch.cat(margins),
                                                "boundary_prob": torch.cat(probabilities)})

        check_mixed(tok, nq_rows, gpu_rpc)
        print(f"4090 BF16 boundary forward peak allocated {torch.cuda.max_memory_allocated() / 1024**3:.2f} GiB")


if __name__ == "__main__":
    main()
