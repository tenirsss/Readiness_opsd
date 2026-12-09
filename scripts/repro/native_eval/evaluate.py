"""Evaluate a merged EviSD actor through the released native search rollout."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import random
import sys

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))

import numpy as np
from omegaconf import OmegaConf
import pyarrow.parquet as pq
import torch
from vllm import LLM, SamplingParams

from agent_system.environments.env_manager import SearchEnvironmentManager
from agent_system.environments.env_package.search import build_search_envs, search_projection
from agent_system.environments.env_package.search.third_party.skyrl_gym.envs.search.utils import (
    compute_score,
    extract_solution,
)
from agent_system.multi_turn_rollout.rollout_loop import TrajectoryCollector
from verl import DataProto
from verl.utils import hf_tokenizer
from verl.utils.torch_functional import get_response_mask

NATIVE_PROMPT_LIMIT = 4096
NATIVE_RESPONSE_LIMIT = 512
NATIVE_STEPS = 4
DEFAULT_DATASET = REPO_ROOT / "data/nq_hotpotqa_train/test.parquet"
METRIC_FIELDS = ("row", "source", "em", "has_valid_answer", "num_searches",
                 "num_turns", "stop_reason", "searchr1_em")


class LocalWorker:
    """Replace the distributed generation worker while preserving its token interface."""

    world_size = 1

    def __init__(self, model, pad_id, batch_size):
        self.pad_id = pad_id
        self.engine = LLM(
            model=str(model), tokenizer=str(model), dtype="bfloat16",
            tensor_parallel_size=1,
            max_model_len=NATIVE_PROMPT_LIMIT + NATIVE_RESPONSE_LIMIT,
            max_num_seqs=batch_size, max_num_batched_tokens=32768,
            enable_chunked_prefill=True, enable_prefix_caching=True,
            gpu_memory_utilization=0.6, enforce_eager=True, disable_log_stats=True,
        )
        self.params = SamplingParams(
            n=1, temperature=0, top_p=1, top_k=-1, min_p=0,
            max_tokens=NATIVE_RESPONSE_LIMIT, detokenize=False,
        )

    def generate_sequences(self, batch):
        prompts = [{"prompt_token_ids": list(ids)} for ids in batch.non_tensor_batch["raw_prompt_ids"]]
        outputs = self.engine.generate(prompts, sampling_params=self.params, use_tqdm=False)
        responses = torch.full((len(prompts), NATIVE_RESPONSE_LIMIT), self.pad_id, dtype=torch.long)
        finishes = []
        for index, output in enumerate(outputs):
            sample = output.outputs[0]
            responses[index, :len(sample.token_ids)] = torch.tensor(sample.token_ids, dtype=torch.long)
            finishes.append(sample.finish_reason)
        input_ids = batch.batch["input_ids"]
        mask = batch.batch["attention_mask"]
        positions = batch.batch["position_ids"]
        response_mask = get_response_mask(
            response_id=responses, eos_token=batch.meta_info["eos_token_id"], dtype=mask.dtype)
        response_positions = positions[:, -1:] + torch.arange(1, NATIVE_RESPONSE_LIMIT + 1)
        return DataProto.from_dict(
            {"prompts": input_ids, "responses": responses,
             "input_ids": torch.cat((input_ids, responses), dim=-1),
             "attention_mask": torch.cat((mask, response_mask), dim=-1),
             "position_ids": torch.cat((positions, response_positions), dim=-1)},
            {"generation_finish": np.array(finishes, dtype=object)},
        )


class AuditedSearchEnvironment(SearchEnvironmentManager):
    """Record the native environment's inputs and outputs without changing them."""

    def reset(self, kwargs):
        observations, infos = super().reset(kwargs)
        self.audit = [[] for _ in infos]
        self.done = [False] * len(infos)
        self.solutions = [None] * len(infos)
        return observations, infos

    def step(self, text_actions):
        observations, rewards, dones, infos = super().step(text_actions)
        for i, (text, done, info) in enumerate(zip(text_actions, dones, infos, strict=True)):
            if self.done[i]:
                continue
            tool_input = info.get("tool_input") or [None]
            actual_search = bool(info["tool_calling"] and tool_input[0] is not None)
            self.audit[i].append({
                "response": text,
                "action": info["postprocessed_action"],
                "observation": observations["anchor"][i],
                "valid_action": bool(info["is_action_valid"]),
                "searched": actual_search,
                "query": tool_input[0] if actual_search else None,
            })
            self.done[i] = bool(done)
            if done:
                history = self.envs.envs[i].chat_history
                self.solutions[i] = "".join(message["content"] for message in history)
        return observations, rewards, dones, infos


def config_for(url):
    return OmegaConf.create({
        "data": {"max_prompt_length": NATIVE_PROMPT_LIMIT, "truncation": "left", "return_raw_chat": True},
        "env": {"max_steps": NATIVE_STEPS, "history_length": 4, "rollout": {"n": 8},
                "search": {"search_url": url, "topk": 3, "timeout": 60, "log_requests": False}},
    })


def select_rows(path, mode, seed):
    columns = ["question", "data_source", "reward_model", "prompt"]
    rows = pq.read_table(path, columns=columns).to_pylist()
    if mode == "full":
        return list(enumerate(rows))
    rng = random.Random(seed)
    selected = []
    for source in ("nq", "hotpotqa"):
        ids = [i for i, row in enumerate(rows) if row["data_source"] == source]
        selected.extend(sorted(rng.sample(ids, 100)))
    return [(i, rows[i]) for i in selected]


def atomic_json(path, obj):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n")
    temp.replace(path)


def summarise(records, total):
    groups = defaultdict(list)
    for record in records:
        groups[record["source"]].append(record)
    metrics = {}
    for source, group in groups.items():
        n = len(group)
        stats = {
            "n": n, "em": sum(r["em"] for r in group) / n,
            "valid_answer_rate": sum(r["has_valid_answer"] for r in group) / n,
            "mean_searches": sum(r["num_searches"] for r in group) / n,
            "mean_turns": sum(r["num_turns"] for r in group) / n,
            "stop_reasons": dict(Counter(r["stop_reason"] for r in group)),
        }
        paired = [r for r in group if r["searchr1_em"] is not None]
        if paired:
            stats["paired_n"] = len(paired)
            stats["paired_searchr1_em"] = sum(r["searchr1_em"] for r in paired) / len(paired)
            stats["paired_native_em"] = sum(r["em"] for r in paired) / len(paired)
            stats["paired_gains"] = sum(r["em"] > r["searchr1_em"] for r in paired)
            stats["paired_losses"] = sum(r["em"] < r["searchr1_em"] for r in paired)
        metrics[source] = stats
    return {"completed": len(records), "expected": total, "by_source": metrics,
            "macro_em": sum(v["em"] for v in metrics.values()) / len(metrics) if metrics else None}


def metric_record(record):
    return {key: record[key] for key in METRIC_FIELDS}


def run_batch(items, collector, worker, env, tokenizer, old):
    rows = [row for _, row in items]
    originals = [{"ground_truth": row["reward_model"]["ground_truth"],
                  "question": row["question"], "data_source": row["data_source"]} for row in rows]
    batch = DataProto.from_dict(
        {"input_ids": torch.empty((len(rows), 0), dtype=torch.long)},
        {"env_kwargs": np.array(originals, dtype=object),
         "raw_prompt": np.array([r["prompt"] for r in rows], dtype=object),
         "data_source": np.array([r["data_source"] for r in rows], dtype=object)},
        {"eos_token_id": tokenizer.eos_token_id, "pad_token_id": tokenizer.pad_token_id,
         "do_sample": False, "validate": True, "recompute_log_prob": False},
    )
    trajectories, rewards, lengths, success, _, _ = collector.vanilla_multi_turn_loop(batch, worker, env)
    for i, (row_id, row) in enumerate(items):
        solution = env.solutions[i]
        if solution is None:
            raise RuntimeError(f"Native environment did not terminate at row {row_id}")
        pred = extract_solution(solution)
        em = int(compute_score(solution, originals[i]["ground_truth"]))
        if not (em == rewards[i] == success["success_rate"][i] and len(env.audit[i]) == lengths[i]):
            raise RuntimeError(f"Native scoring or turn counter disagrees at row {row_id}")
        for turn, entry in zip(env.audit[i], trajectories[i][:len(env.audit[i])], strict=True):
            turn["generation_finish"] = entry["generation_finish"]
        has_answer = bool(pred)
        stop = "answer" if has_answer else "max_steps_no_answer" if pred is None else "empty_answer"
        yield {
            "row": row_id, "source": row["data_source"], "question": row["question"],
            "golden_answers": originals[i]["ground_truth"]["target"],
            "pred_answer": pred, "em": em, "has_valid_answer": has_answer,
            "num_turns": len(env.audit[i]), "num_searches": sum(t["searched"] for t in env.audit[i]),
            "stop_reason": stop, "turns": env.audit[i], "searchr1_em": old.get(row_id),
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--searchr1-predictions", type=Path, default=None)
    parser.add_argument("--no-searchr1-comparison", action="store_const", const=None, dest="searchr1_predictions")
    parser.add_argument("--mode", choices=("pilot", "full"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--search-url", default="http://127.0.0.1:8015/retrieve")
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if not 0 <= args.shard_index < args.num_shards:
        parser.error("--shard-index must be between 0 and --num-shards - 1")
    args.out.mkdir(parents=True, exist_ok=True)
    selected = select_rows(args.data, args.mode, args.seed)
    selected = selected[args.shard_index::args.num_shards]
    ident = {"model": str(args.model.resolve()), "dataset": str(args.data.resolve()),
             "mode": args.mode, "seed": args.seed, "batch_size": args.batch_size,
             "search_url": args.search_url, "rows": len(selected),
             "protocol": {"topk": 3, "temperature": 0, "top_p": 1, "max_steps": NATIVE_STEPS,
                          "max_prompt_tokens": NATIVE_PROMPT_LIMIT, "prompt_truncation": "left",
                          "max_response_tokens": NATIVE_RESPONSE_LIMIT},
             "searchr1_predictions": str(args.searchr1_predictions.resolve()) if args.searchr1_predictions else None}
    if args.num_shards > 1:
        ident.update(shard_index=args.shard_index, num_shards=args.num_shards)
    config_path = args.out / "config.json"
    predictions = args.out / "predictions.jsonl"
    if config_path.exists() and json.loads(config_path.read_text()) != ident:
        raise SystemExit("Output directory already belongs to a different evaluation")
    if not config_path.exists():
        atomic_json(config_path, ident)
    records = []
    if predictions.exists():
        with predictions.open() as stream:
            records = [metric_record(json.loads(line)) for line in stream]
        if [r["row"] for r in records] != [i for i, _ in selected[:len(records)]]:
            raise SystemExit("Saved predictions do not match the requested row order")
    progress = args.out / "progress.json"
    if len(records) == len(selected):
        atomic_json(progress, summarise(records, len(selected)))
        return
    old = {}
    if args.searchr1_predictions:
        with args.searchr1_predictions.open() as stream:
            old = {r["row"]: r["em"] for r in map(json.loads, stream)}
    tokenizer = hf_tokenizer(str(args.model), local_files_only=True)
    worker = LocalWorker(args.model, tokenizer.pad_token_id, args.batch_size)
    cfg = config_for(args.search_url)
    collector = TrajectoryCollector(cfg, tokenizer)
    native_envs = build_search_envs(
        seed=1000, env_num=args.batch_size, group_n=1, is_train=False, env_config=cfg.env)
    env = AuditedSearchEnvironment(native_envs, search_projection, cfg)
    try:
        with predictions.open("a", encoding="utf-8") as stream:
            for start in range(len(records), len(selected), args.batch_size):
                results = list(run_batch(selected[start:start + args.batch_size], collector, worker, env, tokenizer, old))
                for result in results:
                    stream.write(json.dumps(result, ensure_ascii=False) + "\n")
                stream.flush()
                records.extend(map(metric_record, results))
                stats = summarise(records, len(selected))
                atomic_json(progress, stats)
                print(json.dumps(stats, ensure_ascii=False), flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    main()
