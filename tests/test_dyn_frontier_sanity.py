"""Offline prompt parity, evidence audits, and optional CUDA polarity scoring."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import random
import re
import subprocess
import time
import types
from unittest.mock import patch

import numpy as np
import pyarrow.parquet as pq
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from agent_system.environments.env_package.search.projection import search_projection
from agent_system.environments.env_package.search.third_party.skyrl_gym.envs.base_text_env import BaseTextEnv
from agent_system.environments.env_package.search.third_party.skyrl_gym.envs.search.env import SearchEnv
from agent_system.environments.env_package.search.third_party.skyrl_gym.tools.search import _passages2string
from agent_system.environments.prompts.search import SEARCH_TEMPLATE, SEARCH_TEMPLATE_NO_HIS
from agent_system.memory import SearchMemory
from verl import DataProto
from verl.trainer.ppo.evisd_teacher import (
    _extract_supporting_evidence,
    build_evisd_action_mask,
    build_evisd_teacher_batch,
)
from verl.trainer.ppo.evisd_utils import apply_evisd_advantage_modulation, evisd_scores
from verl.trainer.ppo.teacher_privilege import (
    Document, Evidence, evidence_units, modulation_and_metrics, select_evidence, visible_documents,
)

REPO = Path(__file__).resolve().parents[1]
WORKSPACE = REPO.parent
PROMPT_LIMIT = 4096
DEFAULT_MODEL = REPO / "models/Qwen/Qwen2.5-3B-Instruct"
PARQUET = REPO / "data/searchR1_processed_evidence/train.parquet"
POOL = WORKSPACE / "probe_exp_step2b_7b_multihop/multihop_pool.jsonl"
DISABLED = {"enable_remaining_mask": False, "enable_hop_progressive": False}
ENABLED = {"enable_remaining_mask": True, "enable_hop_progressive": True,
           "coverage_recall_thresh": 0.65, "empty_gap_mode": "penalize"}
CATEGORIES = ("first_hit", "second_complete", "redundant_after_full")
PRIOR_FALSE_POSITIVES = {"dev_3686", "dev_6622", "dev_4110"}


def prompt(tok, question, past):
    memory = SearchMemory()
    memory.reset(1)
    for action, docs in past:
        memory.store({"search": [action], "information": [docs]})
    if past:
        history, _ = memory.fetch(4, obs_key="information", action_key="search")
        content = SEARCH_TEMPLATE.format(task_description=question, memory_context=history[0], step_count=len(past))
    else:
        content = SEARCH_TEMPLATE_NO_HIS.format(task_description=question)
    return tok.apply_chat_template([{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True)


def make_batch(tok, examples):
    prompts = [tok.encode(e["prompt"], add_special_tokens=False)[-PROMPT_LIMIT:] for e in examples]
    responses = [tok.encode(e["response"], add_special_tokens=False)[:512] for e in examples]
    response_width = max(map(len, responses))
    p = [[tok.pad_token_id] * (PROMPT_LIMIT - len(ids)) + ids for ids in prompts]
    r = [ids + [tok.pad_token_id] * (response_width - len(ids)) for ids in responses]
    mask = [[0] * (PROMPT_LIMIT - len(pi)) + [1] * (len(pi) + len(ri)) + [0] * (response_width - len(ri))
            for pi, ri in zip(prompts, responses, strict=True)]
    return DataProto.from_dict(
        {"input_ids": torch.cat((torch.tensor(p), torch.tensor(r)), dim=1),
         "responses": torch.tensor(r), "attention_mask": torch.tensor(mask)},
        {"metadata": np.array([e["metadata"] for e in examples], dtype=object),
         "env_kwargs": np.array([{"question": e["question"], "ground_truth": {"target": e["answers"]}}
                                 for e in examples], dtype=object),
         "turn_step": np.array([e["turn"] for e in examples], dtype=object)},
    )


def test_filter():
    first = Evidence("Alicia Byrne", ("Alicia Byrne manages the fictional Zircon Observatory.",), "- Alicia Byrne: first")
    second = Evidence("Zircon Observatory", ("Zircon Observatory is located in Fennel Bay.",), "- Zircon Observatory: second")
    units = [first, second]
    question = "Where does Alicia Byrne manage an observatory?"
    first_doc = Document(first.title, first.sentences[0])
    second_doc = Document(second.title, second.sentences[0])
    assert select_evidence(units, question, [], ENABLED).text == first.serialized
    assert select_evidence(units, question, [first_doc], ENABLED).text == second.serialized
    assert select_evidence(units, question, [first_doc, second_doc], ENABLED).empty_gap
    wrong_title = Document("Related Observatory", second.sentences[0])
    assert not select_evidence(units, question, [first_doc, wrong_title], ENABLED).empty_gap
    title_only = Document(second.title, "A different unrelated passage.")
    assert not select_evidence(units, question, [first_doc, title_only], ENABLED).empty_gap
    assert select_evidence(units, question, [first_doc, second_doc],
                           {**ENABLED, "empty_gap_mode": "zero_mod"}).suppress
    no_privilege = select_evidence(units, question, [first_doc, second_doc],
                                   {**ENABLED, "empty_gap_mode": "no_privilege"})
    assert no_privilege.empty_gap and not no_privilege.suppress and not no_privilege.text
    comparison = "Which came first, Alicia Byrne or Zircon Observatory?"
    assert select_evidence(units, comparison, [], ENABLED).reachable_ratio == 1
    assert select_evidence(units, "Where was she born?", [], ENABLED).fallback
    assert not select_evidence([], question, [], ENABLED).suppress
    assert select_evidence(units, question, [first_doc], {**ENABLED, "enable_hop_progressive": False}).text == second.serialized
    assert select_evidence(units, question, [first_doc], {**ENABLED, "enable_remaining_mask": False}).remaining_ratio == 1
    assert visible_documents("<documents> </documents><documents>Doc 1: abc\nfirst\nDoc 2: def\nsecond</documents>"
                             "<documents>unfinished") == [Document("abc", "first"), Document("def", "second")]
    scores = 0.2 * evisd_scores(torch.full((2, 1), -1000.0), 5, torch.tensor([[-1], [1]]))
    assert scores[0].item() == torch.tensor(-0.2).item()
    assert (1 + scores[0]) < (1 + scores[1])


def test_online_three_documents():
    expected = [
        Document('"Aberdeen Regional Airport"', "First paragraph.\nSecond line of the same passage."),
        Document("Dies Irae (anime)", "Second Wikipedia passage."),
        Document("Manchester, New Hampshire", "Third Wikipedia passage."),
    ]
    hits = [{"document": {"contents": f"{d.title}\n{d.text}"}} for d in expected]
    tool_result = json.dumps({"result": _passages2string(hits)})
    with patch.object(BaseTextEnv, "_execute_tool", return_value=tool_result):
        observation = object.__new__(SearchEnv)._execute_tool("SearchToolGroup", "search", ["test"])
    assert observation.startswith('\n<documents>Doc 1: "Aberdeen Regional Airport"\n')
    memory = SearchMemory()
    memory.reset(1)
    memory.store({"search": ["<search>test</search>"], "information": [observation.strip()]})
    history, _ = memory.fetch(4, obs_key="information", action_key="search")
    assert visible_documents(history[0]) == expected
    print("Online three-document format and complete parsing OK", flush=True)


def replay_observation(observation):
    text = observation.replace("<information>", "<documents>").replace("</information>", "</documents>")
    return re.sub(r'(?m)(?:^|(?<=<documents>))Doc (\d+)\(Title: ("[^\n]*?"|[^\n]*?)\)[ \t]+',
                  lambda m: f'Doc {m[1]}: {m[2].strip(chr(34))}\n', text).strip()


def test_replay_three_documents():
    observation = ('\n\n<information>Doc 1(Title: "Aberdeen Regional Airport") First passage.\n'
                   'Doc 2(Title: "Dies Irae (anime)") Second passage.\n'
                   'Doc 3(Title: Manchester, New Hampshire) Third passage.</information>\n\n')
    assert visible_documents(replay_observation(observation)) == [
        Document("Aberdeen Regional Airport", "First passage."),
        Document("Dies Irae (anime)", "Second passage."),
        Document("Manchester, New Hampshire", "Third passage."),
    ]
    print("Offline replay three-document format and complete parsing OK", flush=True)


def parquet_rows():
    batch = next(pq.ParquetFile(PARQUET).iter_batches(batch_size=200, columns=["metadata", "env_kwargs"]))
    counts = Counter()
    for index, row in enumerate(batch.to_pylist()):
        kind = row["metadata"]["type"]
        if kind in ("bridge", "comparison") and counts[kind] < 5:
            counts[kind] += 1
            yield index, row
        if sum(counts.values()) == 10:
            return


def example(tok, row, turn, past, response="<think>Check evidence.</think><search>sample search</search>"):
    metadata, kwargs = row["metadata"], row["env_kwargs"]
    question = kwargs["question"]
    return {"metadata": metadata, "question": question, "answers": kwargs["ground_truth"]["target"],
            "prompt": prompt(tok, question, past), "response": response, "turn": turn}


def audit_and_regress(tok, out):
    examples = []
    rows = list(parquet_rows())
    assert len(rows) == 10
    for _, row in rows:
        stub = make_batch(tok, [example(tok, row, 0, [])])
        units = evidence_units(_extract_supporting_evidence(stub, 0), row["metadata"])
        ordered = sorted(units, key=lambda unit: len(unit.title), reverse=True)
        cfg = row["env_kwargs"]
        direct = select_evidence(units, cfg["question"], [], ENABLED)
        if direct.text:
            ordered.sort(key=lambda unit: unit.serialized not in direct.text)
        ctx = row["metadata"]["context"]
        paragraphs = dict(zip(ctx["title"], ctx["sentences"], strict=True))
        observations = [("<search>" + u.title + "</search>",
                         "<documents>Doc 1: " + u.title + "\n" +
                         " ".join(paragraphs[u.title]) + "</documents>") for u in ordered]
        for step in range(3):
            examples.append(example(tok, row, step, observations[:step]))
    # A terminal answer on a fully covered history must preserve answer privilege.
    full_case = examples[-1]
    examples.append({**full_case, "response": "<think>Ready.</think><answer>yes</answer>"})
    batch = make_batch(tok, examples)
    legacy = types.ModuleType("evisd_teacher_legacy")
    source = subprocess.check_output(["git", "-C", str(REPO), "show", "HEAD:verl/trainer/ppo/evisd_teacher.py"], text=True)
    exec(compile(source, "HEAD:evisd_teacher.py", "exec"), legacy.__dict__)
    legacy_utils = types.ModuleType("evisd_utils_legacy")
    source = subprocess.check_output(["git", "-C", str(REPO), "show", "HEAD:verl/trainer/ppo/evisd_utils.py"], text=True)
    exec(compile(source, "HEAD:evisd_utils.py", "exec"), legacy_utils.__dict__)
    legacy_info, current_info, dynamic_info, selections = [], [], [], []
    old = legacy.build_evisd_teacher_batch(batch, tok, PROMPT_LIMIT, teacher_info_out=legacy_info)
    off = build_evisd_teacher_batch(batch, tok, PROMPT_LIMIT, teacher_info_out=current_info, privilege_config=DISABLED)
    on = build_evisd_teacher_batch(batch, tok, PROMPT_LIMIT, teacher_info_out=dynamic_info,
                                   privilege_config=ENABLED, privilege_stats_out=selections)
    assert legacy_info == current_info
    for name in old.batch.keys():
        assert torch.equal(old.batch[name], off.batch[name]), name
        assert torch.equal(old.batch[name][-1], on.batch[name][-1]), name
    assert dynamic_info[-1] == legacy_info[-1] and selections[-1] is None
    response_mask = batch.batch["attention_mask"][:, PROMPT_LIMIT:]
    legacy_mask = legacy.build_evisd_action_mask(batch, tok, response_mask)
    current_mask = build_evisd_action_mask(batch, tok, response_mask)
    gen = torch.Generator().manual_seed(42)
    advantage, student, teacher = [torch.randn(response_mask.shape, generator=gen) for _ in range(3)]
    options = {"advantages": advantage, "student_log_probs": student, "teacher_log_probs": teacher,
               "response_mask": response_mask, "beta": 5.0, "evisd_lambda": 0.2}
    prev_adv, _ = legacy_utils.apply_evisd_advantage_modulation(**options, modulation_mask=legacy_mask)
    off_adv, _ = apply_evisd_advantage_modulation(**options, modulation_mask=current_mask)
    assert torch.equal(prev_adv, off_adv)
    masked, metrics, policy = modulation_and_metrics(selections, current_mask, teacher, student)
    on_adv, _, internals = apply_evisd_advantage_modulation(
        **options, modulation_mask=masked, search_score_policy=policy, return_intermediates=True,
    )
    assert torch.equal(masked[-1], current_mask[-1])
    assert torch.equal(on_adv[-1], off_adv[-1])
    for i, selection in enumerate(selections[:-1]):
        if selection.empty_gap:
            assert policy[i].item() == -1
            assert torch.equal(internals["evisd_bonus"][i], -0.2 * advantage[i].abs() * masked[i])
    assert torch.equal(on_adv.sign(), (advantage * response_mask).sign())
    result = []
    for row_index, (index, row) in enumerate(rows):
        selected = selections[row_index * 3:row_index * 3 + 3]
        meta = row["metadata"]
        record = {"row": index, "type": meta["type"], "question": row["env_kwargs"]["question"],
                  "supporting_facts": meta["supporting_facts"],
                  "turns": [dict(turn=i, **{k: v for k, v in s.__dict__.items() if k != "turn"})
                            for i, s in enumerate(selected)]}
        result.append(record)
        print(json.dumps(record, ensure_ascii=False), flush=True)
    (out / "evidence_audit.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print("Zero regression: prompt metadata equal, input/attention/position IDs equal, max advantage error 0.0")
    print(json.dumps(metrics))


def metadata_from_facts(facts):
    grouped = defaultdict(dict)
    for f in facts:
        grouped[f["title"]][f["sent_id"]] = f["text"]
    return {"supporting_facts": {"title": [f["title"] for f in facts], "sent_id": [f["sent_id"] for f in facts]},
            "context": {"title": list(grouped), "sentences": [
                [group.get(i, "") for i in range(max(group) + 1)] for group in grouped.values()]}}


def category(hop):
    event = hop["event"]
    kind = hop["turn_type"]
    if event == 0 and kind in {"new_hit_partial", "complete_hit"}:
        return "first_hit"
    if event == 1 and kind == "complete_hit":
        return "second_complete"
    if event < 3 and kind == "redundant_after_full":
        return "redundant_after_full"
    return None


def load_cases(tok):
    rows = [json.loads(line) for line in POOL.open()]
    rows = [r for r in rows if any(category(h) for h in r["hops"])]
    rare = [r for r in rows if any(category(h) == "redundant_after_full" for h in r["hops"])]
    others = [r for r in rows if r not in rare]
    selected = rare + random.Random(42).sample(others, 50 - len(rare))
    cases = []
    for row in selected:
        metadata = metadata_from_facts(row["gold_facts"])
        past = []
        labels = {h["event"]: category(h) for h in row["hops"]}
        for i, event in enumerate(row["raw_events"][:3]):
            if labels.get(i):
                cases.append({"id": row["id"], "category": labels[i], "metadata": metadata,
                              "question": row["question"], "answers": row["gold_answers"],
                              "prompt": prompt(tok, row["question"], past), "response": event["output"], "turn": i})
            action, _ = search_projection([event["output"]])
            docs = replay_observation(event.get("visible_observation") or "")
            past.append((action[0], docs))
    return cases, len(selected), len(rare)


@torch.inference_mode()
def score_unique(model, specs, pad_token_id):
    outputs = {}
    unique = sorted(set(specs), key=lambda item: len(item[0]))
    cursor = 0
    while cursor < len(unique):
        end = cursor + 1
        while end < len(unique) and (end - cursor + 1) * len(unique[end][0]) <= 8192 and end - cursor < 15:
            end += 1
        group = unique[cursor:end]
        width = len(group[-1][0])
        ids = torch.full((len(group), width), pad_token_id, dtype=torch.long)
        mask = torch.zeros_like(ids)
        row_idx, token_idx, target_ids = [], [], []
        for i, (seq, indices, targets) in enumerate(group):
            pad = width - len(seq)
            ids[i, pad:] = torch.tensor(seq)
            mask[i, pad:] = 1
            row_idx.extend([i] * len(indices))
            token_idx.extend(j + pad for j in indices)
            target_ids.extend(targets)
        ids, mask = ids.cuda(), mask.cuda()
        positions = (mask.cumsum(dim=-1) - 1).clamp_min(0)
        hidden = model.model(input_ids=ids, attention_mask=mask, position_ids=positions, use_cache=False).last_hidden_state
        logits = model.lm_head(hidden[row_idx, token_idx]).float()
        targets = torch.tensor(target_ids, device=logits.device)
        logps = (logits.gather(1, targets[:, None]).squeeze(1) - logits.logsumexp(dim=-1)).cpu()
        offset = 0
        for spec in group:
            count = len(spec[1])
            outputs[spec] = logps[offset:offset + count]
            offset += count
        cursor = end
    return [outputs[spec] for spec in specs]


def diagnose(tok, path, out):
    start = time.monotonic()
    cases, count, rare = load_cases(tok)
    batch = make_batch(tok, cases)
    stats = []
    static = build_evisd_teacher_batch(batch, tok, PROMPT_LIMIT)
    dynamic = build_evisd_teacher_batch(batch, tok, PROMPT_LIMIT, privilege_config=ENABLED, privilege_stats_out=stats)
    mask = build_evisd_action_mask(batch, tok, batch.batch["attention_mask"][:, PROMPT_LIMIT:], include_answer=False).bool()
    assert mask.any(dim=1).all()
    specs = []
    for variant in (batch, static, dynamic):
        for i in range(len(cases)):
            active = variant.batch["attention_mask"][i].bool()
            ids = variant.batch["input_ids"][i][active].tolist()
            prefix_len = int(active[:PROMPT_LIMIT].sum())
            target_indices = [prefix_len + p for p in mask[i].nonzero().flatten().tolist()]
            specs.append((tuple(ids[:target_indices[-1]]), tuple(p - 1 for p in target_indices),
                          tuple(ids[p] for p in target_indices)))
    model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16, local_files_only=True,
                                                 attn_implementation="flash_attention_2").cuda().eval()
    values = score_unique(model, specs, tok.pad_token_id)
    n = len(cases)
    details = defaultdict(list)
    for i, (case, selection) in enumerate(zip(cases, stats, strict=True)):
        static_delta = values[n + i] - values[i]
        dynamic_delta = values[2 * n + i] - values[i]
        policy = torch.tensor(-1 if selection.empty_gap else 1)
        details[case["category"]].append({
            "id": case["id"], "turn": case["turn"], "static": static_delta.mean().item(),
            "dynamic": dynamic_delta.mean().item(), "empty_gap": selection.empty_gap,
            "fallback": selection.fallback,
            "static_mod": (0.2 * evisd_scores(static_delta, 5)).mean().item(),
            "dynamic_mod": (0.2 * evisd_scores(dynamic_delta, 5, policy)).mean().item(),
        })
    second = details["second_complete"]
    assert PRIOR_FALSE_POSITIVES <= {r["id"] for r in second}
    premature = sum(r["empty_gap"] for r in second)
    assert premature == 0, [r for r in second if r["empty_gap"]]
    confirmed_redundant = [r for r in details["redundant_after_full"] if r["empty_gap"]]
    assert confirmed_redundant
    assert all(1 + r["dynamic_mod"] > 0.8 for key in CATEGORIES[:2] for r in details[key])
    summary = {}
    for key in CATEGORIES:
        group = details[key]
        result = {"n": len(group), "empty_gap": sum(r["empty_gap"] for r in group),
                  "fallback": sum(r["fallback"] for r in group)}
        for metric in ("static", "dynamic", "static_mod", "dynamic_mod"):
            result[metric] = {"mean": sum(r[metric] for r in group) / len(group),
                              "positive_ratio": sum(r[metric] > 0 for r in group) / len(group)} if group else None
        summary[key] = result
    summary["confirmed_redundant"] = {"n": len(confirmed_redundant)}
    for metric in ("static", "dynamic", "static_mod", "dynamic_mod"):
        summary["confirmed_redundant"][metric] = {
            "mean": sum(r[metric] for r in confirmed_redundant) / len(confirmed_redundant),
            "positive_ratio": sum(r[metric] > 0 for r in confirmed_redundant) / len(confirmed_redundant),
        }
    result = {"model": str(path), "trajectories": count, "redundant_enriched_trajectories": rare,
              "seconds": time.monotonic() - start, "peak_gpu_gib": torch.cuda.max_memory_allocated() / 2**30,
              "premature_second_hop_coverage": premature,
              "categories": summary, "details": details}
    (out / "polarity.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "details"}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--diagnose", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    test_filter()
    test_online_three_documents()
    test_replay_three_documents()
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    audit_and_regress(tok, args.output)
    if args.diagnose:
        diagnose(tok, args.model, args.output)
