"""Audit the fields consumed by EviSD and optionally write an evidence-complete subset."""

import argparse
import random
import tempfile
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import pyarrow.parquet as pq

from verl.trainer.ppo.evisd_teacher import _extract_answer_aliases, _extract_supporting_evidence


def has_supporting_evidence(metadata):
    metadata = metadata or {}
    facts = metadata.get("supporting_facts") or {}
    context = metadata.get("context") or {}
    titles = facts.get("title") or []
    sentence_ids = facts.get("sent_id") or []
    context_titles = context.get("title") or []
    sentences = context.get("sentences") or []
    if not titles or len(titles) != len(sentence_ids) or len(context_titles) != len(sentences):
        return False
    paragraphs = dict(zip(context_titles, sentences))
    return all(
        title and title in paragraphs and paragraphs[title] and isinstance(sentence_id, int)
        and 0 <= sentence_id < len(paragraphs[title])
        and isinstance(paragraphs[title][sentence_id], str)
        and paragraphs[title][sentence_id].strip()
        for title, sentence_id in zip(titles, sentence_ids)
    )


def check_answers(row):
    env_truth = row["env_kwargs"]["ground_truth"]
    reward_truth = row["reward_model"]["ground_truth"]
    tool_truth = row["extra_info"]["tools_kwargs"]["search"]["create_kwargs"]["ground_truth"]
    answers = env_truth.get("target") or []
    if not answers or not all(isinstance(answer, str) and answer.strip() for answer in answers):
        raise ValueError("Empty golden answer in env_kwargs.ground_truth.target")
    if env_truth != reward_truth or env_truth != tool_truth:
        raise ValueError("Golden answer differs between env_kwargs, reward_model and tools_kwargs")


def audit_split(path, filtered_path, allow_missing):
    source = pq.ParquetFile(path)
    columns = ["data_source", "metadata", "env_kwargs", "reward_model", "extra_info"]
    counts = Counter()
    eligible = Counter()
    sample = []
    rng = random.Random(42)
    kept = 0

    def scan(writer):
        nonlocal kept
        for batch in source.iter_batches(batch_size=2048):
            selected = []
            batch_data = batch.select(columns).to_pylist()
            for index, row in enumerate(batch_data):
                check_answers(row)
                name = row["data_source"]
                counts[name] += 1
                if not has_supporting_evidence(row["metadata"]):
                    continue
                eligible[name] += 1
                selected.append(index)
                kept += 1
                # Reservoir sampling gives each eligible row the same chance to be checked.
                if kept <= 64:
                    sample.append(row)
                else:
                    slot = rng.randrange(kept)
                    if slot < len(sample):
                        sample[slot] = row
            if writer is not None and selected:
                writer.write_batch(batch.take(selected))

    if filtered_path is None:
        scan(None)
    else:
        with pq.ParquetWriter(filtered_path, source.schema_arrow) as writer:
            scan(writer)

    for row in sample:
        batch = SimpleNamespace(non_tensor_batch={key: [value] for key, value in row.items()})
        evidence = _extract_supporting_evidence(batch, 0)
        answers = _extract_answer_aliases(batch, 0)
        if not evidence or evidence == "None provided" or not answers or answers == "- None provided":
            raise ValueError(f"Teacher extraction failed for {path}")
    total = sum(counts.values())
    print(f"{path.name}: answers={total}/{total}, evidence={kept}/{total}, teacher sample={len(sample)}/{len(sample)}")
    for name, count in sorted(counts.items()):
        print(f"  {name}: evidence={eligible[name]}/{count}")
    if not kept or (not allow_missing and kept != total):
        raise ValueError(f"Evidence coverage check failed for {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_dir", type=Path)
    parser.add_argument("--write-evidence-subset", type=Path)
    parser.add_argument("--report-only", action="store_true", help="Allow missing support in a mixed dataset.")
    args = parser.parse_args()
    splits = ("train.parquet", "test.parquet")

    if args.write_evidence_subset is None:
        for split in splits:
            audit_split(args.input_dir / split, None, args.report_only)
        return

    output = args.write_evidence_subset
    if output.exists():
        parser.error(f"Output already exists: {output}")
    with tempfile.TemporaryDirectory(dir=output.parent) as staging:
        staging = Path(staging)
        result = staging / "evidence"
        result.mkdir()
        for split in splits:
            audit_split(args.input_dir / split, result / split, allow_missing=True)
        result.rename(output)


if __name__ == "__main__":
    main()
