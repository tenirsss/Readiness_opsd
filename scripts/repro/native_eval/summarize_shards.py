"""Validate native-eval shards and build per-checkpoint and combined reports."""

import argparse
from collections import defaultdict
from contextlib import ExitStack
import heapq
import json
from pathlib import Path

import pyarrow.parquet as pq

SOURCES = ("nq", "triviaqa", "popqa", "hotpotqa", "2wikimultihopqa", "musique", "bamboogle")


def write_atomic(path, content):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(content, encoding="utf-8")
    temporary.replace(path)


def summarize(result_dir, checkpoint, shard_count, data):
    checkpoint_dir = result_dir / checkpoint
    dataset_sources = pq.read_table(data, columns=["data_source"]).column(0).to_pylist()
    totals = defaultdict(lambda: [0, 0, 0, 0, 0])
    with ExitStack() as stack:
        shards = []
        for index in range(shard_count):
            shard_dir = checkpoint_dir / f"shard_{index:02d}"
            progress = json.loads((shard_dir / "progress.json").read_text())
            expected = len(range(index, len(dataset_sources), shard_count))
            if progress["completed"] != progress["expected"] or progress["completed"] != expected:
                raise ValueError(f"Incomplete shard: {shard_dir}")
            stream = stack.enter_context((shard_dir / "predictions.jsonl").open(encoding="utf-8"))
            shards.append(map(json.loads, stream))
        ordered = heapq.merge(*shards, key=lambda record: record["row"])
        for index, (record, source) in enumerate(zip(ordered, dataset_sources, strict=True)):
            if record["row"] != index or record["source"] != source:
                raise ValueError(f"Wrong row order or source at dataset index {index}")
            acc = totals[source]
            acc[0] += 1
            acc[1] += record["em"]
            acc[2] += record["has_valid_answer"]
            acc[3] += record["num_searches"]
            acc[4] += record["num_turns"]
    if set(totals) != set(SOURCES):
        raise ValueError(f"Expected seven domains. Observed {sorted(totals)}")
    domains = {
        source: {"n": n, "em": correct / n, "valid_answer_rate": valid / n,
                 "mean_searches": searches / n, "mean_turns": turns / n}
        for source, (n, correct, valid, searches, turns) in totals.items()
    }
    macro_em = sum(stats["em"] for stats in domains.values()) / len(domains)
    report = {"checkpoint": checkpoint, "rows": len(dataset_sources), "macro_em": macro_em, "by_source": domains}
    write_atomic(checkpoint_dir / "summary.json", json.dumps(report, indent=2) + "\n")
    print(f"{checkpoint} | {len(dataset_sources):,} rows | macro EM {macro_em:.2%}", flush=True)


def write_comparison(result_dir, checkpoints):
    reports = [json.loads((result_dir / name / "summary.json").read_text())
               for name in checkpoints if (result_dir / name / "summary.json").is_file()]
    if not reports:
        return
    lines = ["# EviSD 原生七域评测", "",
             "| 数据集 | " + " | ".join(report["checkpoint"] for report in reports) + " |",
             "|---|" + "---:|" * len(reports)]
    for source in SOURCES:
        scores = " | ".join(f"{report['by_source'][source]['em']:.2%}" for report in reports)
        lines.append(f"| {source} | {scores} |")
    scores = " | ".join(f"{report['macro_em']:.2%}" for report in reports)
    lines.append(f"| **七域宏平均 EM** | {scores} |")
    lines.extend(["", "逐题轨迹与进度见各 checkpoint 下的分片目录。"
                  "各域作答率和检索轮次见各 checkpoint 的 summary.json。"])
    write_atomic(result_dir / "summary_report.md", "\n".join(lines) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result-dir", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--shards", type=int, required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("checkpoints", nargs="+")
    args = parser.parse_args()
    summarize(args.result_dir, args.checkpoint, args.shards, args.data)
    write_comparison(args.result_dir, args.checkpoints)
