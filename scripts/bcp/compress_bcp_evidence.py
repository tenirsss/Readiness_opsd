#!/usr/bin/env python3
"""Offline Qwen3-32B evidence compression for BrowseComp-Plus Dynamic Frontier OPSD.

Compresses each (query_id, evidence_doc) pair into a compact, structured evidence unit
with smart anchor-window pre-extraction, JSON schema parsing with extractive fallback,
checkpointed resume by (query_id, docid), strict per-doc/per-question character caps,
and automated audit reporting.

WARNING: BrowseComp-Plus plaintext data and compressed outputs must remain in private
storage and MUST NEVER be committed to a public Git repository.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
import os
from pathlib import Path
import re
import sys
import time
from typing import Any
from urllib.parse import unquote, urlparse

import numpy as np


STOPWORDS = frozenset(
    "a an the and or but if then else when where while who whom whose which what why how "
    "is are was were be been being have has had do does did will would shall should can could "
    "may might must to of in on at by for with about against between into through during before "
    "after above below from up down out off over under again further once here there all any both "
    "each few more most other some such no nor not only own same so than too very s t just don "
    "now this that these those it its he him his she her hers they them their we us our you your "
    "as also one two three first second third known called named".split()
)

WORD_RE = re.compile(r"[^\W_]+", re.UNICODE)
ENTITY_RE = re.compile(r"\b[A-Z][A-Za-z0-9'’-]*(?:\s+[A-Z][A-Za-z0-9'’-]*){0,4}\b")
SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")
THINK_RE = re.compile(r"<think>.*?</think>", re.I | re.S)
FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.I | re.S)


SYSTEM_PROMPT = (
    "You are an expert multi-hop evidence distiller. Given a research question, its verified "
    "final answer, and an excerpt from a supporting webpage, extract ONLY the compact factual "
    "evidence from the excerpt that helps satisfy the question's constraints or bridge to the "
    "next hop. Respond with a single valid JSON object and nothing else."
)

USER_PROMPT_TEMPLATE = """Question: {query}
Verified Answer (for offline evidence selection only): {answer}
Document ID: {docid}
Document URL: {url}

Document Excerpt:
{excerpt}

Return ONLY one JSON object with these exact keys:
{{
  "title_or_entity": "Core page title or main entity name (<= 15 words)",
  "key_facts": [
    "2 to 3 concise factual sentences from this document directly tying to question constraints, bridge entities, or the answer."
  ],
  "anchor_entities": ["2 to 5 short entity/title phrases present in this document for multi-hop hop-reachability matching"],
  "contains_answer": true or false
}}

Rules:
- Ground every fact strictly in the excerpt; do not invent facts.
- Keep total JSON concise so all key_facts together are <= 700 characters.
- Set contains_answer to true iff the excerpt states or directly entails the verified answer.
- Output ONLY valid JSON (no markdown fences, no commentary)."""


def _clean_whitespace(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def _extract_keywords(query: str, answer: str) -> tuple[list[str], list[str]]:
    """Extract normalized answer phrases and salient query keywords/entities."""
    ans_clean = _clean_whitespace(answer)
    ans_phrases: list[str] = []
    if len(ans_clean) >= 2:
        ans_phrases.append(ans_clean.casefold())
        for part in re.split(r"[,;/|()]+", ans_clean):
            p = part.strip().casefold()
            if len(p) >= 3 and p not in STOPWORDS and p not in ans_phrases:
                ans_phrases.append(p)

    q_terms: list[str] = []
    seen = set()
    # Preserve multi-word capitalized phrases and numbers first
    for m in ENTITY_RE.findall(query or ""):
        phrase = m.strip().casefold()
        words = [w for w in WORD_RE.findall(phrase) if w not in STOPWORDS]
        if len(words) >= 2 and phrase not in seen:
            seen.add(phrase)
            q_terms.append(phrase)
    for w in WORD_RE.findall((query or "").casefold()):
        if len(w) >= 3 and w not in STOPWORDS and w not in seen:
            seen.add(w)
            q_terms.append(w)
    return ans_phrases, q_terms


def build_smart_window(
    text: str,
    query: str,
    answer: str,
    head_chars: int = 2000,
    window_radius: int = 4000,
    max_chars: int = 16000,
) -> str:
    """Preserve document head + 1-2 highest-relevance keyword/answer hit windows (<= max_chars)."""
    text = text or ""
    if len(text) <= max_chars:
        return text

    head_len = min(head_chars, max_chars)
    head = text[:head_len]
    tail = text[head_len:]
    if not tail:
        return head

    ans_phrases, q_terms = _extract_keywords(query, answer)
    tail_lower = tail.casefold()

    stride = 250
    block = 500
    n_tail = len(tail_lower)
    scored: list[tuple[float, int]] = []
    for pos in range(0, n_tail, stride):
        chunk = tail_lower[pos : pos + block]
        score = 0.0
        for idx, ap in enumerate(ans_phrases):
            if ap and ap in chunk:
                score += 25.0 if idx == 0 else 8.0
        for kw in q_terms:
            if kw in chunk:
                if " " in kw or any(ch.isdigit() for ch in kw):
                    score += 3.5
                else:
                    score += 1.2
        if score > 0.0:
            scored.append((score, pos + min(block, n_tail - pos) // 2))

    # Select up to 2 well-separated peak centers
    scored.sort(key=lambda x: (-x[0], x[1]))
    centers: list[int] = []
    min_sep = max(window_radius, 1500)
    for _, center in scored:
        if all(abs(center - c) >= min_sep for c in centers):
            centers.append(center)
            if len(centers) >= 2:
                break

    if not centers:
        # Fallback: take head + middle + tail slices cleanly within budget
        rem = max_chars - head_len - 16
        if rem <= 0:
            return head[:max_chars]
        mid_start = max(0, (n_tail - rem) // 2)
        return head + "\n[...]\n" + tail[mid_start : mid_start + rem]

    # Budget available for hit windows after head and separators
    sep = "\n[...]\n"
    budget = max_chars - head_len - len(sep) * (len(centers) + 1)
    if budget <= 0:
        return head[:max_chars]

    eff_radius = min(window_radius, max(500, budget // (2 * len(centers))))
    intervals: list[tuple[int, int]] = []
    for c in sorted(centers):
        lo = max(0, c - eff_radius)
        hi = min(n_tail, c + eff_radius)
        if intervals and lo <= intervals[-1][1]:
            intervals[-1] = (intervals[-1][0], max(intervals[-1][1], hi))
        else:
            intervals.append((lo, hi))

    parts = [head]
    for lo, hi in intervals:
        parts.append(tail[lo:hi])
    joined = sep.join(parts)
    if len(joined) > max_chars:
        joined = joined[:max_chars]
    return joined


def _title_from_url_or_text(url: str, text: str) -> str:
    for line in (text or "").splitlines()[:8]:
        s = _clean_whitespace(line)
        if 3 <= len(s) <= 120:
            words = s.split()
            return " ".join(words[:15])
    if url:
        parsed = urlparse(url)
        seg = unquote(parsed.path.rstrip("/").split("/")[-1])
        seg = re.sub(r"[-_]+", " ", seg).strip()
        if seg:
            return " ".join(seg.split()[:15])
        if parsed.netloc:
            return parsed.netloc
    return "Untitled Document"


def _extract_balanced_json(raw: str) -> str | None:
    s = THINK_RE.sub("", raw or "").strip()
    m = FENCE_RE.search(s)
    if m:
        s = m.group(1).strip()
    start = s.find("{")
    if start < 0:
        return None
    depth = 0
    in_str = False
    esc = False
    for i in range(start, len(s)):
        ch = s[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
        else:
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return s[start : i + 1]
    return None


def _contains_answer_text(text: str, answer: str) -> bool:
    ans = _clean_whitespace(answer).casefold()
    if len(ans) < 2:
        return False
    return ans in _clean_whitespace(text).casefold()


def fallback_extract_unit(
    excerpt: str,
    query: str,
    answer: str,
    url: str,
) -> dict[str, Any]:
    """Zero-crash keyword-scored extractive fallback when LLM JSON output fails."""
    title = _title_from_url_or_text(url, excerpt)
    ans_phrases, q_terms = _extract_keywords(query, answer)
    sentences = [_clean_whitespace(s) for s in SENT_SPLIT_RE.split(excerpt or "")]
    sentences = [s for s in sentences if len(s) >= 20]

    scored: list[tuple[float, int, str]] = []
    for idx, sent in enumerate(sentences):
        low = sent.casefold()
        sc = 0.0
        for a_idx, ap in enumerate(ans_phrases):
            if ap and ap in low:
                sc += 20.0 if a_idx == 0 else 6.0
        for kw in q_terms:
            if kw in low:
                sc += 3.0 if (" " in kw or any(c.isdigit() for c in kw)) else 1.0
        if idx < 3:
            sc += 0.5
        scored.append((sc, idx, sent))

    scored.sort(key=lambda x: (-x[0], x[1]))
    chosen = sorted(scored[:3], key=lambda x: x[1])
    key_facts = [s[:240] for _, _, s in chosen]
    if not key_facts:
        key_facts = [_clean_whitespace(excerpt)[:240] or title]

    anchors: list[str] = []
    seen_a = set()
    if title and title.casefold() not in seen_a:
        anchors.append(title)
        seen_a.add(title.casefold())
    for fact in key_facts:
        for ent in ENTITY_RE.findall(fact):
            e = _clean_whitespace(ent)
            if len(e) >= 3 and e.casefold() not in STOPWORDS and e.casefold() not in seen_a:
                seen_a.add(e.casefold())
                anchors.append(e)
                if len(anchors) >= 5:
                    break
        if len(anchors) >= 5:
            break
    if len(anchors) < 2:
        for kw in q_terms:
            if kw not in seen_a:
                seen_a.add(kw)
                anchors.append(kw)
                if len(anchors) >= 2:
                    break

    return {
        "title_or_entity": " ".join(title.split()[:15]),
        "key_facts": key_facts[:3],
        "anchor_entities": anchors[:5],
        "contains_answer": _contains_answer_text(" ".join(key_facts), answer),
        "parse_mode": "fallback",
    }


def parse_compressed_json(
    raw_output: str,
    excerpt: str,
    query: str,
    answer: str,
    url: str,
) -> dict[str, Any]:
    """Parse structured JSON response, falling back cleanly on malformed output."""
    candidate = _extract_balanced_json(raw_output)
    parsed = None
    if candidate:
        for text_try in (candidate, re.sub(r",\s*([}\]])", r"\1", candidate)):
            try:
                obj = json.loads(text_try)
                if isinstance(obj, dict):
                    parsed = obj
                    break
            except json.JSONDecodeError:
                continue

    if not isinstance(parsed, dict):
        return fallback_extract_unit(excerpt, query, answer, url)

    title = _clean_whitespace(str(parsed.get("title_or_entity", "")))
    if not title:
        title = _title_from_url_or_text(url, excerpt)
    title = " ".join(title.split()[:15])

    raw_facts = parsed.get("key_facts", [])
    if isinstance(raw_facts, str):
        raw_facts = [raw_facts]
    key_facts = [_clean_whitespace(str(f)) for f in raw_facts if _clean_whitespace(str(f))]
    if not key_facts:
        return fallback_extract_unit(excerpt, query, answer, url)
    key_facts = key_facts[:3]

    raw_anchors = parsed.get("anchor_entities", [])
    if isinstance(raw_anchors, str):
        raw_anchors = [raw_anchors]
    anchors: list[str] = []
    seen = set()
    for a in raw_anchors:
        s = _clean_whitespace(str(a))
        if s and s.casefold() not in seen:
            seen.add(s.casefold())
            anchors.append(s[:80])
            if len(anchors) >= 5:
                break
    if not anchors:
        anchors = [title]

    ca = parsed.get("contains_answer", False)
    if isinstance(ca, str):
        ca_bool = ca.strip().lower() in {"true", "yes", "1"}
    else:
        ca_bool = bool(ca)

    return {
        "title_or_entity": title,
        "key_facts": key_facts,
        "anchor_entities": anchors,
        "contains_answer": ca_bool,
        "parse_mode": "json",
    }


def serialize_unit(docid: str, unit: dict[str, Any], max_chars: int = 900) -> str:
    """Serialize a compressed evidence unit with a strict <= max_chars ceiling."""
    title = _clean_whitespace(unit["title_or_entity"])
    facts = " ".join(_clean_whitespace(f) for f in unit["key_facts"])
    anchors = "; ".join(_clean_whitespace(a) for a in unit["anchor_entities"][:5])
    prefix = f"- [docid={docid}] {title}: "
    suffix = f" (Anchors: {anchors})" if anchors else ""

    full = prefix + facts + suffix
    if len(full) <= max_chars:
        return full

    # Try trimming facts while keeping prefix + suffix
    avail_facts = max_chars - len(prefix) - len(suffix)
    if avail_facts >= 80:
        trimmed = facts[: avail_facts - 3].rsplit(" ", 1)[0].rstrip(" ,;:") + "..."
        out = prefix + trimmed + suffix
        if len(out) <= max_chars:
            return out

    # Drop suffix if needed and hard-cap cleanly
    out = (prefix + facts)[: max_chars - 3].rsplit(" ", 1)[0].rstrip(" ,;:") + "..."
    return out[:max_chars]


def enforce_question_budget(
    units: list[dict[str, Any]],
    max_unit_chars: int = 900,
    max_question_chars: int = 6000,
) -> list[dict[str, Any]]:
    """Enforce per-unit (<=900 chars) and per-question (<=6000 chars) serialized limits."""
    # First ensure every unit respects max_unit_chars
    for u in units:
        u["serialized"] = serialize_unit(u["docid"], u, max_chars=max_unit_chars)

    total = sum(len(u["serialized"]) for u in units)
    if total <= max_question_chars or not units:
        return units

    gold_units = [u for u in units if u.get("is_gold")]
    other_units = [u for u in units if not u.get("is_gold")]

    # First trim non-gold units to protect gold evidence fidelity
    gold_total = sum(len(u["serialized"]) for u in gold_units)
    if other_units and gold_total < max_question_chars:
        rem_budget = max_question_chars - gold_total
        per_other = max(120, rem_budget // len(other_units))
        for u in other_units:
            u["serialized"] = serialize_unit(u["docid"], u, max_chars=min(max_unit_chars, per_other))

    total = sum(len(u["serialized"]) for u in units)
    if total <= max_question_chars:
        return units

    # Proportional cap across all units if still over budget
    per_unit = max(100, max_question_chars // len(units))
    for u in units:
        u["serialized"] = serialize_unit(u["docid"], u, max_chars=min(max_unit_chars, per_unit))

    # Final exact-budget guard (handles rounding remainder)
    overflow = sum(len(u["serialized"]) for u in units) - max_question_chars
    if overflow > 0:
        for u in reversed(units):
            if overflow <= 0:
                break
            cur = u["serialized"]
            cut = min(overflow, max(0, len(cur) - 40))
            if cut > 0:
                u["serialized"] = cur[: len(cur) - cut]
                overflow -= cut
    return units


def build_chat_prompt(tokenizer, query: str, answer: str, docid: str, url: str, excerpt: str) -> str:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": USER_PROMPT_TEMPLATE.format(
                query=_clean_whitespace(query),
                answer=_clean_whitespace(answer),
                docid=str(docid),
                url=str(url or ""),
                excerpt=excerpt,
            ),
        },
    ]
    try:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    except TypeError:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )


def _percentiles(values: list[int | float]) -> dict[str, float]:
    if not values:
        return {"count": 0, "mean": 0.0, "p50": 0.0, "p90": 0.0, "max": 0.0}
    arr = np.asarray(values, dtype=np.float64)
    return {
        "count": int(arr.size),
        "mean": round(float(arr.mean()), 2),
        "p50": round(float(np.percentile(arr, 50)), 2),
        "p90": round(float(np.percentile(arr, 90)), 2),
        "max": round(float(arr.max()), 2),
    }


def _load_existing_pairs(pairs_cache_path: Path) -> dict[tuple[str, str], dict[str, Any]]:
    done: dict[tuple[str, str], dict[str, Any]] = {}
    if not pairs_cache_path.exists():
        return done
    with open(pairs_cache_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                key = (str(rec["query_id"]), str(rec["docid"]))
                done[key] = rec
            except Exception:
                continue
    return done


def run_self_test() -> None:
    """CPU-only self-test verifying windowing, JSON parsing, fallback, and strict caps."""
    # 1. Smart windowing on 200k-char document with late answer & keywords
    filler = ("Unrelated background paragraph about generic history and geography. " * 2500)
    needle = "In 1987, the fictional Ardentia Observatory discovered Comet Halcyon-9 near Mount Vespera."
    big_doc = "Ardentia Observatory Overview\nFirst paragraph header.\n" + filler + needle + filler[:30000]
    win = build_smart_window(
        big_doc,
        query="Which observatory discovered Comet Halcyon-9 near Mount Vespera?",
        answer="Ardentia Observatory",
        head_chars=2000,
        window_radius=4000,
        max_chars=16000,
    )
    assert len(win) <= 16000, f"window exceeded cap: {len(win)}"
    assert "Ardentia Observatory Overview" in win
    assert "Comet Halcyon-9" in win

    # 2. JSON parsing with thinking wrapper + markdown fence + trailing comma
    raw_ok = (
        "<think>ignored</think>\n```json\n"
        '{"title_or_entity": "Ardentia Observatory", '
        '"key_facts": ["Ardentia Observatory discovered Comet Halcyon-9 in 1987.", '
        '"It is located near Mount Vespera."], '
        '"anchor_entities": ["Ardentia Observatory", "Comet Halcyon-9", "Mount Vespera"], '
        '"contains_answer": true,}\n```'
    )
    u_ok = parse_compressed_json(raw_ok, win, "Which observatory?", "Ardentia Observatory", "https://example.org/ardentia")
    assert u_ok["parse_mode"] == "json"
    assert u_ok["contains_answer"] is True
    assert len(u_ok["key_facts"]) == 2
    assert "Comet Halcyon-9" in u_ok["anchor_entities"]

    # 3. Malformed JSON -> 0-crash extractive fallback
    u_fb = parse_compressed_json("NOT JSON AT ALL {{{", win, "Which observatory discovered Comet Halcyon-9?", "Ardentia Observatory", "https://example.org/ardentia")
    assert u_fb["parse_mode"] == "fallback"
    assert len(u_fb["key_facts"]) >= 1
    assert u_fb["contains_answer"] is True

    # 4. Strict per-unit <= 900 chars & per-question <= 6000 chars budget
    many_units = []
    for i in range(15):
        many_units.append({
            "docid": f"doc_{i}",
            "is_gold": i < 3,
            "title_or_entity": f"Entity Title Number {i}",
            "key_facts": [f"Fact sentence {j} about Entity {i} " + ("detail " * 60) for j in range(3)],
            "anchor_entities": [f"AnchorA_{i}", f"AnchorB_{i}", f"AnchorC_{i}"],
            "contains_answer": i == 0,
        })
    capped = enforce_question_budget(many_units, max_unit_chars=900, max_question_chars=6000)
    assert all(len(u["serialized"]) <= 900 for u in capped), "per-unit cap violated"
    total_chars = sum(len(u["serialized"]) for u in capped)
    assert total_chars <= 6000, f"per-question cap violated: {total_chars}"
    print(f"SELF-TEST PASSED! (window={len(win)} chars, capped_15_units_total={total_chars} chars)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Compress BrowseComp-Plus evidence docs with Qwen3-32B (vLLM).")
    parser.add_argument("--input", type=Path, default=None, help="Path to browsecomp_plus_decrypted.jsonl")
    parser.add_argument("--output", type=Path, default=None, help="Output path for bcp_compressed_evidence_830.jsonl")
    parser.add_argument("--audit-output", type=Path, default=None, help="Output path for compression_audit.json")
    parser.add_argument("--model", type=str, default=os.environ.get("BCP_COMPRESS_MODEL", "Qwen/Qwen3-32B"))
    parser.add_argument("--tp-size", type=int, default=4)
    parser.add_argument("--max-model-len", type=int, default=8192)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    parser.add_argument("--max-tokens", type=int, default=320)
    parser.add_argument("--chunk-size", type=int, default=512)
    parser.add_argument("--head-chars", type=int, default=2000)
    parser.add_argument("--window-radius", type=int, default=4000)
    parser.add_argument("--max-doc-chars", type=int, default=16000)
    parser.add_argument("--max-unit-chars", type=int, default=900)
    parser.add_argument("--max-question-chars", type=int, default=6000)
    parser.add_argument("--dry-run", action="store_true", help="CPU-only dry run using extractive fallback (no vLLM)")
    parser.add_argument("--dry-run-limit", type=int, default=10, help="Max questions to process during --dry-run")
    parser.add_argument("--self-test", action="store_true", help="Run built-in CPU unit tests and exit")
    args = parser.parse_args()

    if args.self_test:
        run_self_test()
        return

    if args.input is None or args.output is None:
        parser.error("--input and --output are required unless --self-test is set")

    audit_path = args.audit_output or (args.output.parent / "compression_audit.json")
    pairs_cache_path = args.output.parent / f"{args.output.stem}.pairs_cache.jsonl"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    audit_path.parent.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    print(f"[compress] Loading tokenizer from {args.model}", flush=True)
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)

    print(f"[compress] Reading dataset from {args.input}", flush=True)
    questions: list[dict[str, Any]] = []
    with open(args.input, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            questions.append(json.loads(line))
            if args.dry_run and len(questions) >= args.dry_run_limit:
                break

    print(f"[compress] Loaded {len(questions)} questions in {time.time() - t0:.1f}s", flush=True)

    # Load resumable pair cache (skip in --dry-run so we don't pollute production cache)
    existing_pairs = {} if args.dry_run else _load_existing_pairs(pairs_cache_path)
    if existing_pairs:
        print(f"[compress] Resuming: found {len(existing_pairs)} already-compressed (query_id, docid) pairs", flush=True)

    pending_tasks: list[dict[str, Any]] = []
    raw_gold_answer_hits = 0
    raw_gold_total = 0
    orig_doc_chars_all: list[int] = []
    window_doc_chars_all: list[int] = []
    orig_q_chars_all: list[int] = []

    for q in questions:
        qid = str(q["query_id"])
        query = str(q.get("query", ""))
        answer = str(q.get("answer", ""))
        gold_ids = {str(d["docid"]) for d in (q.get("gold_docs") or []) if isinstance(d, dict)}
        ev_docs = q.get("evidence_docs") or []

        q_orig_chars = 0
        seen_docids = set()
        for doc in ev_docs:
            docid = str(doc["docid"])
            if docid in seen_docids:
                continue
            seen_docids.add(docid)
            text = str(doc.get("text", ""))
            url = str(doc.get("url", ""))
            is_gold = docid in gold_ids
            q_orig_chars += len(text)
            orig_doc_chars_all.append(len(text))
            if is_gold:
                raw_gold_total += 1
                if _contains_answer_text(text, answer):
                    raw_gold_answer_hits += 1

            excerpt = build_smart_window(
                text,
                query=query,
                answer=answer,
                head_chars=args.head_chars,
                window_radius=args.window_radius,
                max_chars=args.max_doc_chars,
            )
            window_doc_chars_all.append(len(excerpt))
            key = (qid, docid)
            if key not in existing_pairs:
                pending_tasks.append({
                    "query_id": qid,
                    "docid": docid,
                    "is_gold": is_gold,
                    "url": url,
                    "query": query,
                    "answer": answer,
                    "excerpt": excerpt,
                    "orig_chars": len(text),
                    "window_chars": len(excerpt),
                })
        orig_q_chars_all.append(q_orig_chars)

    print(
        f"[compress] Total pairs={len(orig_doc_chars_all)} | cached={len(existing_pairs)} | "
        f"pending={len(pending_tasks)}",
        flush=True,
    )

    if pending_tasks:
        if args.dry_run:
            print("[compress] Running --dry-run (CPU extractive fallback, no vLLM)", flush=True)
            for item in pending_tasks:
                # Exercise prompt formatting to ensure template & token length are valid
                prompt_str = build_chat_prompt(
                    tokenizer, item["query"], item["answer"], item["docid"], item["url"], item["excerpt"]
                )
                unit = fallback_extract_unit(item["excerpt"], item["query"], item["answer"], item["url"])
                rec = {
                    "query_id": item["query_id"],
                    "docid": item["docid"],
                    "is_gold": item["is_gold"],
                    "url": item["url"],
                    **unit,
                    "orig_chars": item["orig_chars"],
                    "window_chars": item["window_chars"],
                    "prompt_chars": len(prompt_str),
                }
                existing_pairs[(item["query_id"], item["docid"])] = rec
        else:
            from vllm import LLM, SamplingParams

            print(
                f"[compress] Initializing vLLM LLM(model={args.model}, tp={args.tp_size}, "
                f"max_model_len={args.max_model_len}, gpu_mem={args.gpu_memory_utilization})",
                flush=True,
            )
            llm = LLM(
                model=args.model,
                tensor_parallel_size=args.tp_size,
                dtype="bfloat16",
                max_model_len=args.max_model_len,
                gpu_memory_utilization=args.gpu_memory_utilization,
                trust_remote_code=True,
            )
            sampling_params = SamplingParams(
                temperature=0.0,
                max_tokens=args.max_tokens,
            )

            total_pending = len(pending_tasks)
            t_inf = time.time()
            with open(pairs_cache_path, "a", encoding="utf-8") as cache_f:
                for start in range(0, total_pending, args.chunk_size):
                    chunk = pending_tasks[start : start + args.chunk_size]
                    prompts = []
                    for item in chunk:
                        p_str = build_chat_prompt(
                            tokenizer, item["query"], item["answer"], item["docid"], item["url"], item["excerpt"]
                        )
                        # Safety token-length guard against max_model_len - max_tokens
                        max_prompt_toks = args.max_model_len - args.max_tokens - 64
                        cur_excerpt = item["excerpt"]
                        for _ in range(4):
                            p_ids = tokenizer.encode(p_str, add_special_tokens=False)
                            if len(p_ids) <= max_prompt_toks:
                                break
                            ratio = max_prompt_toks / max(len(p_ids), 1)
                            cur_excerpt = cur_excerpt[: max(500, int(len(cur_excerpt) * ratio * 0.85))]
                            p_str = build_chat_prompt(
                                tokenizer, item["query"], item["answer"], item["docid"], item["url"], cur_excerpt
                            )
                        prompts.append(p_str)

                    outputs = llm.generate(prompts, sampling_params)
                    for item, out in zip(chunk, outputs, strict=True):
                        raw_text = out.outputs[0].text if out.outputs else ""
                        unit = parse_compressed_json(
                            raw_text, item["excerpt"], item["query"], item["answer"], item["url"]
                        )
                        rec = {
                            "query_id": item["query_id"],
                            "docid": item["docid"],
                            "is_gold": item["is_gold"],
                            "url": item["url"],
                            **unit,
                            "orig_chars": item["orig_chars"],
                            "window_chars": item["window_chars"],
                        }
                        existing_pairs[(item["query_id"], item["docid"])] = rec
                        cache_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    cache_f.flush()
                    done_now = min(start + len(chunk), total_pending)
                    elapsed = time.time() - t_inf
                    rate = done_now / max(elapsed, 1e-6)
                    eta = (total_pending - done_now) / max(rate, 1e-6)
                    print(
                        f"[compress] Progress {done_now}/{total_pending} ({100.0 * done_now / total_pending:.1f}%) | "
                        f"{rate:.2f} pairs/s | ETA {eta / 60:.1f} min",
                        flush=True,
                    )

    # Assemble final per-question JSONL and compute audit statistics
    comp_doc_chars: list[int] = []
    comp_doc_tokens: list[int] = []
    comp_q_chars: list[int] = []
    comp_q_tokens: list[int] = []
    json_ok = 0
    fallback_cnt = 0
    gold_flag_hits = 0
    gold_substr_hits = 0
    gold_total_out = 0
    q_gold_any_substr = 0
    q_gold_any_flag = 0
    samples: list[dict[str, Any]] = []

    with open(args.output, "w", encoding="utf-8") as out_f:
        for idx_q, q in enumerate(questions):
            qid = str(q["query_id"])
            answer = str(q.get("answer", ""))
            gold_docids = [str(d["docid"]) for d in (q.get("gold_docs") or []) if isinstance(d, dict)]
            gold_set = set(gold_docids)
            ev_docids: list[str] = []
            seen = set()
            units: list[dict[str, Any]] = []
            for d in (q.get("evidence_docs") or []):
                docid = str(d["docid"])
                if docid in seen:
                    continue
                seen.add(docid)
                ev_docids.append(docid)
                rec = dict(existing_pairs[(qid, docid)])
                rec["is_gold"] = docid in gold_set
                units.append(rec)

            units = enforce_question_budget(
                units,
                max_unit_chars=args.max_unit_chars,
                max_question_chars=args.max_question_chars,
            )

            q_ser_chars = sum(len(u["serialized"]) for u in units)
            q_ser_toks = 0
            q_has_gold_substr = False
            q_has_gold_flag = False
            for u in units:
                if u.get("parse_mode") == "json":
                    json_ok += 1
                else:
                    fallback_cnt += 1
                s_len = len(u["serialized"])
                t_len = len(tokenizer.encode(u["serialized"], add_special_tokens=False))
                comp_doc_chars.append(s_len)
                comp_doc_tokens.append(t_len)
                q_ser_toks += t_len
                if u["is_gold"]:
                    gold_total_out += 1
                    if u.get("contains_answer"):
                        gold_flag_hits += 1
                        q_has_gold_flag = True
                    if _contains_answer_text(u["serialized"], answer):
                        gold_substr_hits += 1
                        q_has_gold_substr = True

            if q_has_gold_substr:
                q_gold_any_substr += 1
            if q_has_gold_flag:
                q_gold_any_flag += 1
            comp_q_chars.append(q_ser_chars)
            comp_q_tokens.append(q_ser_toks)

            row_out = {
                "query_id": qid,
                "gold_docids": gold_docids,
                "evidence_docids": ev_docids,
                "total_serialized_chars": q_ser_chars,
                "total_serialized_tokens": q_ser_toks,
                "evidence_units": units,
            }
            out_f.write(json.dumps(row_out, ensure_ascii=False) + "\n")

            if len(samples) < 5 and (idx_q % max(1, len(questions) // 5) == 0):
                samples.append({
                    "query_id": qid,
                    "gold_docids": gold_docids,
                    "num_evidence_units": len(units),
                    "total_serialized_chars": q_ser_chars,
                    "total_serialized_tokens": q_ser_toks,
                    "sample_units": [
                        {
                            "docid": u["docid"],
                            "is_gold": u["is_gold"],
                            "parse_mode": u["parse_mode"],
                            "contains_answer": u["contains_answer"],
                            "serialized": u["serialized"],
                        }
                        for u in units[:3]
                    ],
                })

    total_pairs = json_ok + fallback_cnt
    audit = {
        "dry_run": bool(args.dry_run),
        "model": args.model,
        "num_questions": len(questions),
        "num_pairs": total_pairs,
        "json_parse_success_count": json_ok,
        "fallback_count": fallback_cnt,
        "json_parse_success_rate": round(json_ok / max(total_pairs, 1), 4),
        "orig_doc_chars": _percentiles(orig_doc_chars_all),
        "window_doc_chars": _percentiles(window_doc_chars_all),
        "orig_question_chars": _percentiles(orig_q_chars_all),
        "compressed_doc_chars": _percentiles(comp_doc_chars),
        "compressed_doc_tokens": _percentiles(comp_doc_tokens),
        "compressed_question_chars": _percentiles(comp_q_chars),
        "compressed_question_tokens": _percentiles(comp_q_tokens),
        "max_unit_chars_cap": args.max_unit_chars,
        "max_question_chars_cap": args.max_question_chars,
        "caps_strictly_satisfied": bool(
            (max(comp_doc_chars, default=0) <= args.max_unit_chars)
            and (max(comp_q_chars, default=0) <= args.max_question_chars)
        ),
        "gold_docs_answer_retention": {
            "raw_gold_docs_total": raw_gold_total,
            "raw_gold_docs_exact_substr_hits": raw_gold_answer_hits,
            "raw_gold_docs_exact_substr_rate": round(raw_gold_answer_hits / max(raw_gold_total, 1), 4),
            "compressed_gold_docs_total": gold_total_out,
            "compressed_gold_docs_flag_true_rate": round(gold_flag_hits / max(gold_total_out, 1), 4),
            "compressed_gold_docs_exact_substr_rate": round(gold_substr_hits / max(gold_total_out, 1), 4),
            "questions_with_any_gold_flag_true_rate": round(q_gold_any_flag / max(len(questions), 1), 4),
            "questions_with_any_gold_exact_substr_rate": round(q_gold_any_substr / max(len(questions), 1), 4),
        },
        "elapsed_seconds": round(time.time() - t0, 1),
        "samples": samples,
    }
    with open(audit_path, "w", encoding="utf-8") as af:
        json.dump(audit, af, ensure_ascii=False, indent=2)

    print(
        f"[compress] DONE! Wrote {args.output} ({len(questions)} questions, {total_pairs} pairs) "
        f"and audit {audit_path} in {time.time() - t0:.1f}s",
        flush=True,
    )
    print(
        f"[compress] JSON ok={json_ok}/{total_pairs} ({audit['json_parse_success_rate']:.2%}) | "
        f"doc_tok P50/P90/Max={audit['compressed_doc_tokens']['p50']}/{audit['compressed_doc_tokens']['p90']}/{audit['compressed_doc_tokens']['max']} | "
        f"q_tok P50/P90/Max={audit['compressed_question_tokens']['p50']}/{audit['compressed_question_tokens']['p90']}/{audit['compressed_question_tokens']['max']} | "
        f"caps_ok={audit['caps_strictly_satisfied']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
