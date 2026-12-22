"""Self-contained Dynamic Frontier OPSD + Direct-Action CDE CF credit core for BrowseComp-Plus.

Pure Python + PyTorch + NumPy (zero dependency on legacy verl internals), designed to drop
directly into verl 0.10.0 single-sequence multi-turn `tool_agent` training (e.g., Qwen3.5 /
qwen3_coder `<tool_call>` / `<tool_response>` + `<think>` + `Exact Answer:` trajectories).

Implements:
  1. `docid`-level Dynamic Frontier Selector:
     - Exact visited-`docid` extraction from `<tool_response>` blocks
     - Exact set-difference Remaining Masking
     - `title_or_entity` / `anchor_entities` Hop-Progressive Reachable Frontier
     - `gold_docids <= visited_docids` empty-gap early-stop flag (`-1.0` hard override)
  2. Single-sequence multi-turn `tool_agent` parser & Direct-Action CDE CF pair builder:
     - Extracts assistant turns, `<think>` spans, pure action spans (`<tool_call>` / `Exact Answer:`)
     - Ablates turn `k`'s `<tool_response>` content -> `<tool_response></tool_response>`
     - Wraps turn `k+1`'s pure action after `DIRECT_ACT_SHELL = "<think>\\n\\n</think>\\n"`
     - Reuses Wave-3 zero-bias scoring: `enable_k1=False`, `dedup_doc_u=True`,
       `cf_center_scope="uid_k_pos_only"` (or `"uid_k_outcome"` / `"uid_k"`),
       `cf_scale_scope="global"` (or `"per_step"`), `cf_unannotated_only=True`.
  3. Unified PoE Log-Odds Dual Advantage Modulation (`apply_bcp_dual_modulation`).
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import re
from typing import Any, Callable, Iterable, Sequence

import numpy as np
import torch


DIRECT_ACT_SHELL = "<think>\n\n</think>\n"
GROUP_EPS = 1e-6
CF_CENTER_SCOPES = frozenset({"uid_k", "uid_k_outcome", "uid_k_pos_only"})
CF_SCALE_SCOPES = frozenset({"global", "per_step"})

ARTICLES = frozenset({"a", "an", "the"})
STOPWORDS = ARTICLES | frozenset(
    "and are as at be been but by can did do does for from had has have he her his how i in is it its "
    "after before between during into more most of on or over she some than that their then there these they this to was were what when where "
    "which who whose will with would you first second one two only both same known also".split()
)

WORD_RE = re.compile(r"[^\W_]+", re.UNICODE)
TURN_RE = re.compile(r"<\|im_start\|>(system|user|assistant|tool)\n(.*?)<\|im_end\|>", re.S)
THINK_RE = re.compile(r"<think>(.*?)</think>", re.I | re.S)
TOOL_CALL_RE = re.compile(r"<tool_call>.*?</tool_call>", re.I | re.S)
TOOL_RESP_RE = re.compile(r"<tool_response>(.*?)</tool_response>", re.I | re.S)
EXACT_ANSWER_RE = re.compile(r"Exact\s+Answer\s*:.*", re.I | re.S)
XML_ANSWER_RE = re.compile(r"<answer>.*?</answer>", re.I | re.S)

# Patterns for extracting docids from heterogeneous tool_response formats
DOCID_KV_PATTERNS = (
    re.compile(r'"(?:docid|doc_id)"\s*:\s*"([^"]+)"', re.I),
    re.compile(r'"(?:docid|doc_id)"\s*:\s*(\d+)', re.I),
    re.compile(r"'(?:docid|doc_id)'\s*:\s*'([^']+)'", re.I),
    re.compile(r"\[docid\s*=\s*([^\]]+)\]", re.I),
    re.compile(r"\b(?:docid|doc_id|document\s*id)\s*[:=]\s*([A-Za-z0-9._:/-]+)", re.I),
)


# ---------------------------------------------------------------------------
# 1. docid-Level Dynamic Frontier Selector
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BCPEvidenceUnit:
    docid: str
    title_or_entity: str
    key_facts: tuple[str, ...]
    anchor_entities: tuple[str, ...]
    contains_answer: bool
    serialized: str
    is_gold: bool = False


@dataclass(frozen=True)
class BCPQuestionEvidence:
    query_id: str
    gold_docids: tuple[str, ...]
    evidence_docids: tuple[str, ...]
    units: tuple[BCPEvidenceUnit, ...]


@dataclass(frozen=True)
class FrontierSelection:
    text: str
    selected_docids: tuple[str, ...]
    remaining_docids: tuple[str, ...]
    reachable_docids: tuple[str, ...]
    visited_docids: tuple[str, ...]
    remaining_ratio: float
    reachable_ratio: float
    empty_gap: bool
    fallback: bool
    suppress: bool
    has_evidence: bool = True


def _words(text: str) -> tuple[str, ...]:
    return tuple(w for w in WORD_RE.findall((text or "").casefold()) if w not in ARTICLES)


def _contains_phrase(tokens: tuple[str, ...], phrase: tuple[str, ...]) -> bool:
    if not phrase or len(phrase) > len(tokens):
        return False
    n = len(phrase)
    first = phrase[0]
    for i in range(len(tokens) - n + 1):
        if tokens[i] == first and tokens[i : i + n] == phrase:
            return True
    return False


def _phrase_reachable(phrase_text: str, anchor_token_seqs: Sequence[tuple[str, ...]], anchor_vocab: set[str]) -> bool:
    cleaned = re.sub(r"\s*\([^)]*\)\s*$", "", phrase_text or "").strip()
    phrase = _words(cleaned)
    core = set(phrase) - STOPWORDS
    if not core:
        return False
    if any(_contains_phrase(seq, phrase) for seq in anchor_token_seqs):
        return True
    overlap = core & anchor_vocab
    return len(overlap) >= 2 and (len(overlap) * 2 >= len(core))


def extract_visited_docids(text_or_blocks: str | Sequence[str]) -> tuple[str, ...]:
    """Parse unique ordered docids from `<tool_response>` blocks (JSON or plain text)."""
    if isinstance(text_or_blocks, str):
        blocks = TOOL_RESP_RE.findall(text_or_blocks)
        if not blocks and text_or_blocks.strip():
            # Allow caller to pass raw tool_response inner payload directly
            blocks = [text_or_blocks]
    else:
        blocks = []
        for item in text_or_blocks:
            found = TOOL_RESP_RE.findall(item or "")
            blocks.extend(found if found else ([item] if item else []))

    seen: set[str] = set()
    ordered: list[str] = []

    def _add(val: Any) -> None:
        if val is None:
            return
        s = str(val).strip()
        if s and s not in seen:
            seen.add(s)
            ordered.append(s)

    def _walk_json(obj: Any) -> None:
        if isinstance(obj, dict):
            for k in ("docid", "doc_id"):
                if k in obj and not isinstance(obj[k], (dict, list)):
                    _add(obj[k])
            for v in obj.values():
                if isinstance(v, (dict, list)):
                    _walk_json(v)
        elif isinstance(obj, list):
            for elem in obj:
                _walk_json(elem)

    for block in blocks:
        s = (block or "").strip()
        if not s:
            continue
        parsed_json = False
        if s[0] in "{[":
            try:
                _walk_json(json.loads(s))
                parsed_json = True
            except json.JSONDecodeError:
                parsed_json = False
        if not parsed_json:
            for pat in DOCID_KV_PATTERNS:
                for m in pat.finditer(s):
                    _add(m.group(1))
    return tuple(ordered)


def load_compressed_evidence(
    path: str | Path,
    allowed_qids: Iterable[str] | None = None,
) -> dict[str, BCPQuestionEvidence]:
    """Load `bcp_compressed_evidence_830.jsonl`, optionally filtered strictly to `allowed_qids`."""
    allow = {str(q).strip() for q in allowed_qids} if allowed_qids is not None else None
    result: dict[str, BCPQuestionEvidence] = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            qid = str(row["query_id"])
            if allow is not None and qid not in allow:
                continue
            gold_docids = tuple(str(d) for d in (row.get("gold_docids") or []))
            gold_set = set(gold_docids)
            ev_docids = tuple(str(d) for d in (row.get("evidence_docids") or []))
            units = tuple(
                BCPEvidenceUnit(
                    docid=str(u["docid"]),
                    title_or_entity=str(u.get("title_or_entity", "")),
                    key_facts=tuple(str(x) for x in (u.get("key_facts") or ())),
                    anchor_entities=tuple(str(x) for x in (u.get("anchor_entities") or ())),
                    contains_answer=bool(u.get("contains_answer", False)),
                    serialized=str(u.get("serialized", "")),
                    is_gold=bool(u.get("is_gold", str(u["docid"]) in gold_set)),
                )
                for u in (row.get("evidence_units") or [])
            )
            result[qid] = BCPQuestionEvidence(
                query_id=qid,
                gold_docids=gold_docids,
                evidence_docids=ev_docids,
                units=units,
            )
    return result


def select_bcp_frontier(
    question_ev: BCPQuestionEvidence | None,
    question_text: str,
    tool_responses: str | Sequence[str],
    *,
    enable_remaining_mask: bool = True,
    enable_hop_progressive: bool = True,
    empty_gap_mode: str = "penalize",
    visited_docids_override: Iterable[str] | None = None,
) -> FrontierSelection:
    """Select `docid`-level Dynamic Frontier evidence for a BrowseComp-Plus turn.

    Rules:
      1. Exact visited `docid` set from `<tool_response>` blocks -> set-difference Remaining Masking.
      2. If `gold_docids` is non-empty and `set(gold_docids) <= visited_set` (or all units visited),
         `empty_gap=True` (triggering `-1.0` early-stop penalty when `empty_gap_mode="penalize"`).
      3. Among remaining units, keep those whose `title_or_entity` or any `anchor_entities` is
         anchored in `question_text` + prior `<tool_response>` texts (fallback to all remaining if empty).
    """
    if empty_gap_mode not in {"penalize", "zero_mod", "no_privilege"}:
        raise ValueError(f"Unknown empty_gap_mode: {empty_gap_mode!r}")

    if question_ev is None or not question_ev.units:
        return FrontierSelection(
            text="",
            selected_docids=(),
            remaining_docids=(),
            reachable_docids=(),
            visited_docids=(),
            remaining_ratio=0.0,
            reachable_ratio=0.0,
            empty_gap=False,
            fallback=False,
            suppress=False,
            has_evidence=False,
        )

    if visited_docids_override is not None:
        visited = tuple(dict.fromkeys(str(d).strip() for d in visited_docids_override if str(d).strip()))
    else:
        visited = extract_visited_docids(tool_responses)
    visited_set = set(visited)

    units = question_ev.units
    gold_set = set(question_ev.gold_docids)
    gold_all_visited = bool(gold_set) and gold_set.issubset(visited_set)

    if enable_remaining_mask:
        remaining = [u for u in units if u.docid not in visited_set]
    else:
        remaining = list(units)

    empty_gap = bool(enable_remaining_mask and (gold_all_visited or not remaining))
    if empty_gap:
        return FrontierSelection(
            text="",
            selected_docids=(),
            remaining_docids=tuple(u.docid for u in remaining),
            reachable_docids=(),
            visited_docids=visited,
            remaining_ratio=len(remaining) / len(units),
            reachable_ratio=0.0,
            empty_gap=True,
            fallback=False,
            suppress=(empty_gap_mode == "zero_mod"),
            has_evidence=True,
        )

    reachable = remaining
    if enable_hop_progressive and remaining:
        if isinstance(tool_responses, str):
            resp_texts = TOOL_RESP_RE.findall(tool_responses) or ([tool_responses] if tool_responses.strip() else [])
        else:
            resp_texts = [str(r) for r in tool_responses if r]

        # Also include compressed text of already-visited units so multi-hop bridges stay connected
        visited_unit_texts = [u.serialized for u in units if u.docid in visited_set and u.serialized]
        anchor_seqs = [_words(question_text), *(_words(t) for t in resp_texts), *(_words(t) for t in visited_unit_texts)]
        anchor_vocab: set[str] = set()
        for seq in anchor_seqs:
            anchor_vocab.update(seq)
        anchor_vocab -= STOPWORDS

        reachable = [
            u
            for u in remaining
            if _phrase_reachable(u.title_or_entity, anchor_seqs, anchor_vocab)
            or any(_phrase_reachable(ent, anchor_seqs, anchor_vocab) for ent in u.anchor_entities)
        ]

    fallback = bool(remaining and not reachable)
    selected = remaining if fallback else reachable
    # Deterministic ordering: gold units first, preserving original relative order
    selected_ordered = sorted(selected, key=lambda u: (0 if u.is_gold else 1))
    text = "\n".join(u.serialized for u in selected_ordered if u.serialized)

    return FrontierSelection(
        text=text,
        selected_docids=tuple(u.docid for u in selected_ordered),
        remaining_docids=tuple(u.docid for u in remaining),
        reachable_docids=tuple(u.docid for u in reachable),
        visited_docids=visited,
        remaining_ratio=len(remaining) / len(units),
        reachable_ratio=len(reachable) / len(units),
        empty_gap=False,
        fallback=fallback,
        suppress=False,
        has_evidence=True,
    )


# ---------------------------------------------------------------------------
# 2. Single-Sequence Multi-Turn tool_agent Parser & Direct-Action CDE CF Pairer
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ParsedAssistantTurn:
    turn_index: int
    search_k: int  # 1-based tool-call ordinal; 0 if terminal answer turn
    role_start: int  # char offset of "<|im_start|>assistant\n"
    content_start: int  # char offset immediately after "<|im_start|>assistant\n"
    content_end: int  # char offset of "<|im_end|>"
    content: str
    action_type: str  # "tool_call" | "answer" | "other"
    action_text: str
    action_char_start: int  # absolute char offset in trajectory text
    action_char_end: int
    tool_response_start: int | None = None  # char span of following <tool_response>...</tool_response>
    tool_response_end: int | None = None
    tool_response_inner: str = ""
    tool_response_docids: tuple[str, ...] = ()


@dataclass(frozen=True)
class BCPCounterfactualPair:
    uid: str
    traj_index: int
    search_k: int
    factual_prompt: str
    ablated_prompt: str
    direct_action_text: str
    obs_key: str
    action_char_span: tuple[int, int]  # char span of turn k's <tool_call> in full sequence
    action_token_indices: tuple[int, ...] = ()
    factual_prompt_ids: tuple[int, ...] = ()
    ablated_prompt_ids: tuple[int, ...] = ()
    direct_action_ids: tuple[int, ...] = ()
    next_action_type: str = "other"


def _extract_action_from_assistant_content(content: str, content_start: int) -> tuple[str, str, int, int]:
    """Extract pure action span (`<tool_call>...</tool_call>` or `Exact Answer:...` / `<answer>...</answer>`)."""
    # Strip leading <think>...</think> when looking for action spans
    last_think_end = 0
    for m in THINK_RE.finditer(content):
        last_think_end = m.end()
    after_think = content[last_think_end:]

    tool_matches = list(TOOL_CALL_RE.finditer(after_think))
    if tool_matches:
        lo = last_think_end + tool_matches[0].start()
        hi = last_think_end + tool_matches[-1].end()
        return "tool_call", content[lo:hi], content_start + lo, content_start + hi

    ans_match = EXACT_ANSWER_RE.search(after_think)
    if ans_match:
        lo = last_think_end + ans_match.start()
        hi = last_think_end + ans_match.end()
        trimmed = content[lo:hi].rstrip()
        return "answer", trimmed, content_start + lo, content_start + lo + len(trimmed)

    xml_ans = XML_ANSWER_RE.search(after_think)
    if xml_ans:
        lo = last_think_end + xml_ans.start()
        hi = last_think_end + xml_ans.end()
        return "answer", content[lo:hi], content_start + lo, content_start + hi

    stripped = after_think.strip()
    if stripped:
        rel_lo = after_think.find(stripped)
        lo = last_think_end + rel_lo
        hi = lo + len(stripped)
        return "answer", stripped, content_start + lo, content_start + hi

    return "other", "", content_start, content_start


def parse_single_sequence_trajectory(full_text: str) -> list[ParsedAssistantTurn]:
    """Parse a single ChatML multi-turn `tool_agent` sequence into assistant turns + tool responses."""
    raw_turns = list(TURN_RE.finditer(full_text or ""))
    assistant_turns: list[ParsedAssistantTurn] = []
    search_k = 0

    for idx, m in enumerate(raw_turns):
        role = m.group(1)
        if role != "assistant":
            continue
        content = m.group(2)
        content_start = m.start(2)
        content_end = m.end(2)
        action_type, action_text, act_lo, act_hi = _extract_action_from_assistant_content(content, content_start)

        cur_k = 0
        resp_lo: int | None = None
        resp_hi: int | None = None
        resp_inner = ""
        resp_docids: tuple[str, ...] = ()

        if action_type == "tool_call":
            search_k += 1
            cur_k = search_k
            # Attach immediate following user/tool message carrying <tool_response>...</tool_response>
            if idx + 1 < len(raw_turns):
                nxt = raw_turns[idx + 1]
                if nxt.group(1) in {"user", "tool"}:
                    tr_matches = list(TOOL_RESP_RE.finditer(nxt.group(2)))
                    if tr_matches:
                        resp_lo = nxt.start(2) + tr_matches[0].start()
                        resp_hi = nxt.start(2) + tr_matches[-1].end()
                        resp_inner = "\n".join(tm.group(1) for tm in tr_matches)
                        resp_docids = extract_visited_docids(nxt.group(2))

        assistant_turns.append(
            ParsedAssistantTurn(
                turn_index=len(assistant_turns),
                search_k=cur_k,
                role_start=m.start(),
                content_start=content_start,
                content_end=content_end,
                content=content,
                action_type=action_type,
                action_text=action_text,
                action_char_start=act_lo,
                action_char_end=act_hi,
                tool_response_start=resp_lo,
                tool_response_end=resp_hi,
                tool_response_inner=resp_inner,
                tool_response_docids=resp_docids,
            )
        )
    return assistant_turns


def _char_span_to_token_indices(
    text: str,
    char_lo: int,
    char_hi: int,
    tokenizer: Any,
    token_offset_shift: int = 0,
) -> tuple[int, ...]:
    """Map a character span `[char_lo, char_hi)` in `text` to token indices."""
    if tokenizer is None or char_hi <= char_lo:
        return ()
    # Fast tokenizer path with exact offset_mapping
    try:
        enc = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
        offsets = enc.get("offset_mapping") if isinstance(enc, dict) else getattr(enc, "offset_mapping", None)
        if offsets:
            idxs = [
                i + token_offset_shift
                for i, (s, e) in enumerate(offsets)
                if e > char_lo and s < char_hi and e > s
            ]
            if idxs:
                return tuple(idxs)
    except Exception:
        pass

    # Fallback: prefix-length tokenization
    pre_ids = tokenizer.encode(text[:char_lo], add_special_tokens=False)
    end_ids = tokenizer.encode(text[:char_hi], add_special_tokens=False)
    lo = len(pre_ids)
    hi = max(lo, len(end_ids))
    return tuple(range(lo + token_offset_shift, hi + token_offset_shift))


def _make_obs_key(docids: tuple[str, ...], inner_text: str) -> str:
    if docids:
        return "docids:" + ",".join(sorted(set(docids)))
    return "text:" + " ".join((inner_text or "").split())


BUDGET_LINE_RE = re.compile(r"\[Budget:[^\n\]]*\]", re.IGNORECASE)


def ablate_tool_response_span(
    prefix_text: str,
    resp_start: int,
    resp_end: int,
    *,
    preserve_budget_line: bool = True,
) -> str:
    """Replace the target `<tool_response>...</tool_response>` block with empty tags.

    When `preserve_budget_line=True` (default), any `[Budget: ...]` turn-countdown notice
    embedded inside the tool response is retained so factual vs. ablated prompts differ
    strictly in the retrieved document content and not in remaining-budget awareness.
    """
    inner_replacement = ""
    if preserve_budget_line:
        span_text = prefix_text[resp_start:resp_end]
        budget_matches = BUDGET_LINE_RE.findall(span_text)
        if budget_matches:
            # Keep the last budget notice verbatim (one line per turn even for parallel tool calls)
            inner_replacement = "\n" + budget_matches[-1].strip() + "\n"
    return (
        prefix_text[:resp_start]
        + f"<tool_response>{inner_replacement}</tool_response>"
        + prefix_text[resp_end:]
    )


def prepare_bcp_cf_pairs(
    trajectories: Sequence[dict[str, Any]],
    *,
    tokenizer: Any = None,
    enable_k1: bool = False,
    unannotated_only: bool = True,
    shell: str = DIRECT_ACT_SHELL,
) -> tuple[list[BCPCounterfactualPair], dict[str, float]]:
    """Build Direct-Action CDE counterfactual pairs from single-sequence `tool_agent` rollouts.

    Each element of `trajectories` is a dict containing:
      - `uid` (str): question group ID
      - `text` (str): full ChatML trajectory string
      - `has_evidence` (bool, optional): True if gold supporting evidence is present (skipped when `unannotated_only=True`)
      - `token_offset_shift` (int, optional): offset if `text` starts after left-padding or prompt slice
    """
    pairs: list[BCPCounterfactualPair] = []
    attempted_turns = 0
    total_tool_turns = 0
    skipped_annotated_trajs = 0

    for traj_idx, traj in enumerate(trajectories):
        uid = str(traj["uid"])
        full_text = str(traj["text"])
        has_ev = bool(traj.get("has_evidence", False))
        shift = int(traj.get("token_offset_shift", 0))

        turns = parse_single_sequence_trajectory(full_text)
        tool_turns = [t for t in turns if t.action_type == "tool_call"]
        total_tool_turns += len(tool_turns)

        if unannotated_only and has_ev:
            skipped_annotated_trajs += 1
            continue

        for t_idx, turn in enumerate(turns):
            if turn.action_type != "tool_call":
                continue
            if not enable_k1 and turn.search_k == 1:
                continue
            attempted_turns += 1

            if turn.tool_response_start is None or turn.tool_response_end is None:
                continue
            if not turn.tool_response_inner.strip():
                continue
            if t_idx + 1 >= len(turns):
                continue

            nxt = turns[t_idx + 1]
            if not nxt.action_text or nxt.action_type not in {"tool_call", "answer"}:
                continue
            if turn.tool_response_end > nxt.content_start:
                continue

            base_prefix = full_text[: nxt.content_start]
            factual_prompt = base_prefix + shell
            ablated_prompt = ablate_tool_response_span(base_prefix, turn.tool_response_start, turn.tool_response_end) + shell
            obs_key = _make_obs_key(turn.tool_response_docids, turn.tool_response_inner)

            tok_indices = _char_span_to_token_indices(
                full_text, turn.action_char_start, turn.action_char_end, tokenizer, token_offset_shift=shift
            )
            f_ids: tuple[int, ...] = ()
            a_ids: tuple[int, ...] = ()
            act_ids: tuple[int, ...] = ()
            if tokenizer is not None:
                f_ids = tuple(tokenizer.encode(factual_prompt, add_special_tokens=False))
                a_ids = tuple(tokenizer.encode(ablated_prompt, add_special_tokens=False))
                act_ids = tuple(tokenizer.encode(nxt.action_text, add_special_tokens=False))
                if not f_ids or not a_ids or not act_ids:
                    continue

            pairs.append(
                BCPCounterfactualPair(
                    uid=uid,
                    traj_index=traj_idx,
                    search_k=turn.search_k,
                    factual_prompt=factual_prompt,
                    ablated_prompt=ablated_prompt,
                    direct_action_text=nxt.action_text,
                    obs_key=obs_key,
                    action_char_span=(turn.action_char_start, turn.action_char_end),
                    action_token_indices=tok_indices,
                    factual_prompt_ids=f_ids,
                    ablated_prompt_ids=a_ids,
                    direct_action_ids=act_ids,
                    next_action_type=nxt.action_type,
                )
            )

    stats = {
        "bcp_cf/attempted_turns": float(attempted_turns),
        "bcp_cf/valid_pairs": float(len(pairs)),
        "bcp_cf/valid_pair_ratio": len(pairs) / max(attempted_turns, 1),
        "bcp_cf/avg_tool_turns": total_tool_turns / max(len(trajectories), 1),
        "bcp_cf/skipped_annotated_trajs": float(skipped_annotated_trajs),
    }
    return pairs, stats


def compute_bcp_cf_log_odds(
    pairs: Sequence[BCPCounterfactualPair],
    factual_log_probs: Sequence[torch.Tensor | Sequence[float]],
    ablated_log_probs: Sequence[torch.Tensor | Sequence[float]],
    seq_shape: tuple[int, int],
    *,
    advantages: torch.Tensor | None = None,
    beta_post: float = 0.45,
    clip_post: float = 3.0,
    dedup_doc_u: bool = True,
    center_scope: str = "uid_k_pos_only",
    scale_scope: str = "global",
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute Wave-3 zero-bias Direct-Action CDE counterfactual log-odds scattered onto `<tool_call>` tokens.

    Defaults match our verified Wave-3 SOTA (`frontier_cf_comp`):
      - `dedup_doc_u=True` (pool same retrieved docid/obs within centering group)
      - `center_scope="uid_k_pos_only"` (within-winner centering; zero covariance bias)
      - `scale_scope="global"` (single batch-wide `global_std`, preventing late-turn amplification)
    """
    if center_scope not in CF_CENTER_SCOPES:
        raise ValueError(f"Unknown center_scope: {center_scope!r}")
    if scale_scope not in CF_SCALE_SCOPES:
        raise ValueError(f"Unknown scale_scope: {scale_scope!r}")
    if center_scope != "uid_k" and advantages is None:
        raise ValueError(f"center_scope={center_scope!r} requires advantages tensor")
    if len(pairs) != len(factual_log_probs) or len(pairs) != len(ablated_log_probs):
        raise ValueError("pairs, factual_log_probs, and ablated_log_probs must have identical lengths")

    batch_size, seq_len = seq_shape
    log_odds = torch.zeros((batch_size, seq_len), dtype=torch.float32)
    adv_cpu = advantages.detach().cpu().float() if advantages is not None else None

    raw_grouped: dict[tuple[str, int, int], list[tuple[BCPCounterfactualPair, float, int]]] = defaultdict(list)
    seen_uid_k: set[tuple[str, int]] = set()
    direct_act_lens: list[int] = []

    for pair, flp, alp in zip(pairs, factual_log_probs, ablated_log_probs, strict=True):
        f_t = torch.as_tensor(flp, dtype=torch.float32).reshape(-1)
        a_t = torch.as_tensor(alp, dtype=torch.float32).reshape(-1)
        if f_t.numel() == 0 or f_t.numel() != a_t.numel():
            continue
        diff = f_t - a_t
        if not torch.isfinite(diff).all():
            continue
        u = float(diff.mean().item())
        direct_act_lens.append(int(f_t.numel()))
        seen_uid_k.add((pair.uid, pair.search_k))

        outcome_sign = 0
        if adv_cpu is not None:
            if adv_cpu.ndim == 1:
                adv_val = float(adv_cpu[pair.traj_index].item())
            else:
                col = pair.action_token_indices[0] if pair.action_token_indices else 0
                col = min(max(col, 0), adv_cpu.shape[1] - 1)
                adv_val = float(adv_cpu[pair.traj_index, col].item())
            if math.isfinite(adv_val) and abs(adv_val) > GROUP_EPS:
                outcome_sign = 1 if adv_val > 0.0 else -1

        if center_scope == "uid_k":
            gkey = (pair.uid, pair.search_k, 0)
        elif center_scope == "uid_k_outcome":
            if outcome_sign == 0:
                continue
            gkey = (pair.uid, pair.search_k, outcome_sign)
        else:  # uid_k_pos_only
            if outcome_sign <= 0:
                continue
            gkey = (pair.uid, pair.search_k, 1)
        raw_grouped[gkey].append((pair, u, outcome_sign))

    grouped: dict[tuple[str, int, int], list[tuple[BCPCounterfactualPair, float, int]]] = {}
    step_utils: dict[int, list[float]] = defaultdict(list)
    all_utils: list[float] = []
    same_doc_groups = 0
    contrast_groups = 0
    multi_item_groups = 0

    for gkey, items in raw_grouped.items():
        _, k, _ = gkey
        if dedup_doc_u and len(items) >= 2:
            buckets: dict[str, list[float]] = defaultdict(list)
            for idx_item, (pair, u, _) in enumerate(items):
                dkey = pair.obs_key if pair.obs_key else f"__unique_{idx_item}"
                buckets[dkey].append(u)
            means = {dk: float(np.mean(vs)) for dk, vs in buckets.items()}
            pooled = []
            for idx_item, (pair, _, osign) in enumerate(items):
                dkey = pair.obs_key if pair.obs_key else f"__unique_{idx_item}"
                u_eff = means[dkey]
                pooled.append((pair, u_eff, osign))
                step_utils[k].append(u_eff)
                all_utils.append(u_eff)
            grouped[gkey] = pooled
            multi_item_groups += 1
            if len(buckets) == 1:
                same_doc_groups += 1
            else:
                contrast_groups += 1
        else:
            grouped[gkey] = items
            if len(items) >= 2:
                multi_item_groups += 1
                contrast_groups += 1
            for _, u, _ in items:
                step_utils[k].append(u)
                all_utils.append(u)

    global_std = float(np.std(all_utils)) if len(all_utils) >= 2 else 1.0
    if not math.isfinite(global_std) or global_std <= GROUP_EPS:
        global_std = 1.0
    step_sigma: dict[int, float] = {}
    for k, vals in step_utils.items():
        sd = float(np.std(vals)) if len(vals) >= 2 else global_std
        step_sigma[k] = sd if (math.isfinite(sd) and sd > GROUP_EPS) else global_std

    z_abs_all: list[float] = []
    i_abs_all: list[float] = []
    signed_i_all: list[float] = []
    i_abs_by_k: dict[int, list[float]] = defaultdict(list)
    active_groups = 0
    active_pos: set[tuple[str, int]] = set()
    active_neg: set[tuple[str, int]] = set()

    for (uid, k, grp_sign), items in grouped.items():
        if len(items) < 2:
            continue
        active_groups += 1
        if grp_sign > 0:
            active_pos.add((uid, k))
        elif grp_sign < 0:
            active_neg.add((uid, k))
        vals = np.array([u for _, u, _ in items], dtype=np.float64)
        denom = global_std if scale_scope == "global" else step_sigma[k]
        z = np.clip((vals - vals.mean()) / (denom + GROUP_EPS), -float(clip_post), float(clip_post))
        mods = float(beta_post) * z
        for (pair, _, osign), zv, iv in zip(items, z, mods, strict=True):
            z_abs_all.append(abs(float(zv)))
            i_abs_all.append(abs(float(iv)))
            if osign != 0:
                signed_i_all.append(float(osign * iv))
            i_abs_by_k[k].append(abs(float(iv)))
            valid_cols = [c for c in pair.action_token_indices if 0 <= c < seq_len]
            if valid_cols:
                log_odds[pair.traj_index, valid_cols] = float(iv)

    def _mean(xs: Sequence[float]) -> float:
        return float(np.mean(xs)) if len(xs) else 0.0

    metrics = {
        "post_readiness/cf_u_mean": _mean(all_utils),
        "post_readiness/cf_u_k2_mean": _mean(step_utils.get(2, [])),
        "post_readiness/cf_u_k3_mean": _mean(step_utils.get(3, [])),
        "post_readiness/cf_global_sigma": float(global_std) if all_utils else 0.0,
        "post_readiness/cf_sigma_k2": float(step_sigma.get(2, 0.0)),
        "post_readiness/cf_z_abs_mean": _mean(z_abs_all),
        "post_readiness/cf_i_post_abs_mean": _mean(i_abs_all),
        "post_readiness/cf_signed_i_post_mean": _mean(signed_i_all),
        "post_readiness/cf_i_post_k2_abs_mean": _mean(i_abs_by_k.get(2, [])),
        "post_readiness/cf_i_post_k3_abs_mean": _mean(i_abs_by_k.get(3, [])),
        "post_readiness/cf_active_group_ratio": active_groups / max(len(grouped), 1),
        "post_readiness/cf_pos_subgroup_ratio": len(active_pos) / max(len(seen_uid_k), 1),
        "post_readiness/cf_neg_subgroup_ratio": len(active_neg) / max(len(seen_uid_k), 1),
        "post_readiness/cf_dedup_same_doc_group_ratio": same_doc_groups / max(multi_item_groups, 1),
        "post_readiness/cf_dedup_contrast_group_ratio": contrast_groups / max(multi_item_groups, 1),
        "post_readiness/cf_direct_action_len_mean": _mean(direct_act_lens),
    }
    return log_odds, metrics


# ---------------------------------------------------------------------------
# 3. Unified PoE Log-Odds Dual Advantage Modulation
# ---------------------------------------------------------------------------


def apply_bcp_dual_modulation(
    advantages: torch.Tensor,
    student_log_probs: torch.Tensor,
    teacher_log_probs: torch.Tensor,
    response_mask: torch.Tensor,
    *,
    action_mask: torch.Tensor | None = None,
    post_log_odds: torch.Tensor | None = None,
    search_score_policy: torch.Tensor | None = None,
    beta_pre: float = 5.0,
    evisd_lambda: float = 0.2,
    sign_post_by_adv: bool = True,
    silence_gate_tau: float = 0.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Apply unified PoE Log-Odds modulation with strict `empty_gap` priority.

        A_hat_t = A_t + lambda * |A_t| * score_t * effective_mask_t
        score_t = tanh(a_t + g_t * sign(A_t) * post_log_odds_t), a_t = beta_pre * (log p_T - log p_S)
        g_t = exp(-|a_t| / silence_gate_tau) when silence_gate_tau > 0 else 1.0,
        with score_t = -1.0 wherever search_score_policy < 0 (`empty_gap` early-stop override).
    """
    adv = torch.nan_to_num(advantages.float(), nan=0.0, posinf=0.0, neginf=0.0)
    delta = torch.nan_to_num(
        (teacher_log_probs.detach() - student_log_probs.detach()).float(),
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )
    resp = response_mask.to(device=adv.device, dtype=adv.dtype)

    eff_post = None
    if post_log_odds is not None:
        eff_post = post_log_odds.to(device=adv.device, dtype=adv.dtype)
        if sign_post_by_adv:
            eff_post = torch.sign(adv) * eff_post

    if action_mask is not None:
        mod_mask = action_mask.to(device=adv.device, dtype=adv.dtype)
        if eff_post is not None:
            mod_mask = torch.maximum(mod_mask, (eff_post != 0).to(dtype=adv.dtype))
        effective_mask = resp * mod_mask
    else:
        effective_mask = resp

    a = float(beta_pre) * delta
    if eff_post is not None:
        if silence_gate_tau > 0.0:
            gate = torch.exp(-a.abs() / float(silence_gate_tau))
            joint = a + gate * eff_post
        else:
            joint = a + eff_post
    else:
        joint = a
    scores = torch.tanh(joint)

    if search_score_policy is not None:
        pol = search_score_policy.to(device=scores.device)
        scores = torch.where(pol > 0, scores.clamp_min(-1.0 + 1e-6), scores)
        scores = torch.where(pol < 0, torch.full_like(scores, -1.0), scores)

    bonus = float(evisd_lambda) * adv.abs() * scores * effective_mask
    new_adv = torch.nan_to_num((adv + bonus) * resp, nan=0.0, posinf=0.0, neginf=0.0).to(dtype=advantages.dtype)

    eff_denom = effective_mask.sum().clamp_min(1.0)
    metrics = {
        "bcp_evisd/score_mean": float(((scores * effective_mask).sum() / eff_denom).item()),
        "bcp_evisd/bonus_abs_mean": float(((bonus.abs() * effective_mask).sum() / eff_denom).item()),
        "bcp_evisd/modulation_token_ratio": float((effective_mask.sum() / resp.sum().clamp_min(1.0)).item()),
    }
    return new_adv, metrics


# ---------------------------------------------------------------------------
# 4. Zero-Annotation Overdetermination-Free Hindsight Necessity & Sufficiency
#    for Single-Sequence Multi-Turn `tool_agent` Rollouts (BrowseComp-Plus)
# ---------------------------------------------------------------------------

HINDSIGHT_NEC_MODES = frozenset({"dual_max", "loo_only"})


@dataclass(frozen=True)
class BCPHindsightQuery:
    """Single prompt + pure-action forward scoring unit for BCP Hindsight NS."""

    traj_slot: int  # index into returned `trajs` list
    kind: str  # "term_f" | "base" | "suf" | "loo" | "br_f" | "br_a"
    search_k: int  # 0 for "term_f"/"base"; 1..K otherwise
    prompt_text: str
    target_action_text: str
    prompt_ids: tuple[int, ...] = ()
    target_action_ids: tuple[int, ...] = ()


@dataclass(frozen=True)
class BCPHindsightTurn:
    search_k: int  # 1..K
    obs_key: str
    action_char_span: tuple[int, int]
    action_token_indices: tuple[int, ...] = ()


@dataclass(frozen=True)
class BCPHindsightTrajectory:
    uid: str
    traj_index: int  # original index in caller's `trajectories` list
    num_searches: int
    terminal_answer_text: str
    turns: tuple[BCPHindsightTurn, ...]


def prepare_bcp_hindsight_ns(
    trajectories: Sequence[dict[str, Any]],
    advantages: torch.Tensor,
    *,
    tokenizer: Any = None,
    nec_mode: str = "dual_max",
    enable_k1: bool = True,
    enable_necessity: bool = True,
    enable_sufficiency: bool = True,
    od_free: bool = True,
    preserve_budget_line: bool = True,
    shell: str = DIRECT_ACT_SHELL,
) -> tuple[list[BCPHindsightTrajectory], list[BCPHindsightQuery], dict[str, float]]:
    """Build zero-annotation Hindsight NS scoring queries from winning multi-tool BCP rollouts.

    Strictly pre-filters to winning (A_i > 0) multi-search (K >= 2) trajectories with a valid
    terminal `answer` turn. Uses zero gold supporting evidence and zero teacher forwards.
    Preserves `[Budget: ...]` countdown notices during tool-response ablation.
    """
    if nec_mode not in HINDSIGHT_NEC_MODES:
        raise ValueError(f"Unknown nec_mode: {nec_mode!r}")

    adv_cpu = advantages.detach().cpu().float()
    hs_trajs: list[BCPHindsightTrajectory] = []
    queries: list[BCPHindsightQuery] = []
    total_tool_turns = 0
    winning_multi_attempted = 0

    def _encode_pair(prompt_t: str, target_t: str) -> tuple[tuple[int, ...], tuple[int, ...]] | None:
        if tokenizer is None:
            return (), ()
        p_ids = tuple(tokenizer.encode(prompt_t, add_special_tokens=False))
        a_ids = tuple(tokenizer.encode(target_t, add_special_tokens=False))
        if not p_ids or not a_ids:
            return None
        return p_ids, a_ids

    for traj_idx, traj in enumerate(trajectories):
        uid = str(traj["uid"])
        full_text = str(traj["text"])
        shift = int(traj.get("token_offset_shift", 0))

        turns = parse_single_sequence_trajectory(full_text)
        tool_turns = [t for t in turns if t.action_type == "tool_call"]
        total_tool_turns += len(tool_turns)

        if len(tool_turns) < 2:
            continue
        ans_turn = next((t for t in reversed(turns) if t.action_type == "answer" and t.action_text), None)
        if ans_turn is None or ans_turn.turn_index <= tool_turns[-1].turn_index:
            continue

        # Check winning trajectory (A_i > 0)
        if adv_cpu.ndim == 1:
            adv_val = float(adv_cpu[traj_idx].item())
        else:
            first_toks = _char_span_to_token_indices(
                full_text, tool_turns[0].action_char_start, tool_turns[0].action_char_end,
                tokenizer, token_offset_shift=shift,
            )
            col = first_toks[0] if first_toks else 0
            col = min(max(col, 0), adv_cpu.shape[1] - 1)
            adv_val = float(adv_cpu[traj_idx, col].item())
        if not (math.isfinite(adv_val) and adv_val > GROUP_EPS):
            continue
        winning_multi_attempted += 1

        # Verify all tool turns have non-empty tool responses strictly before terminal answer
        if any(
            t.tool_response_start is None
            or t.tool_response_end is None
            or not t.tool_response_inner.strip()
            or t.tool_response_end > ans_turn.content_start
            for t in tool_turns
        ):
            continue

        term_prefix = full_text[: ans_turn.content_start]
        term_prompt = term_prefix + shell
        term_ans = ans_turn.action_text
        enc_term = _encode_pair(term_prompt, term_ans)
        if enc_term is None:
            continue

        traj_slot = len(hs_trajs)
        local_queries: list[BCPHindsightQuery] = [
            BCPHindsightQuery(
                traj_slot=traj_slot,
                kind="term_f",
                search_k=0,
                prompt_text=term_prompt,
                target_action_text=term_ans,
                prompt_ids=enc_term[0],
                target_action_ids=enc_term[1],
            )
        ]

        if od_free and enable_necessity and enable_k1 and enable_sufficiency:
            base_prompt = full_text[: tool_turns[0].content_start] + shell
            enc_base = _encode_pair(base_prompt, term_ans)
            if enc_base is not None:
                local_queries.append(
                    BCPHindsightQuery(
                        traj_slot=traj_slot,
                        kind="base",
                        search_k=0,
                        prompt_text=base_prompt,
                        target_action_text=term_ans,
                        prompt_ids=enc_base[0],
                        target_action_ids=enc_base[1],
                    )
                )

        hs_turns: list[BCPHindsightTurn] = []
        num_k = len(tool_turns)
        traj_ok = True

        for t_turn in tool_turns:
            k = t_turn.search_k
            tok_indices = _char_span_to_token_indices(
                full_text, t_turn.action_char_start, t_turn.action_char_end,
                tokenizer, token_offset_shift=shift,
            )
            obs_key = _make_obs_key(t_turn.tool_response_docids, t_turn.tool_response_inner)

            if enable_sufficiency and k >= 2:
                suf_prompt = full_text[: t_turn.content_start] + shell
                enc_suf = _encode_pair(suf_prompt, term_ans)
                if enc_suf is not None:
                    local_queries.append(
                        BCPHindsightQuery(
                            traj_slot=traj_slot,
                            kind="suf",
                            search_k=k,
                            prompt_text=suf_prompt,
                            target_action_text=term_ans,
                            prompt_ids=enc_suf[0],
                            target_action_ids=enc_suf[1],
                        )
                    )

            need_nec = enable_necessity and (enable_k1 or k >= 2)
            if need_nec:
                loo_prompt = (
                    ablate_tool_response_span(
                        term_prefix,
                        t_turn.tool_response_start,
                        t_turn.tool_response_end,
                        preserve_budget_line=preserve_budget_line,
                    )
                    + shell
                )
                enc_loo = _encode_pair(loo_prompt, term_ans)
                if enc_loo is None:
                    traj_ok = False
                    break
                local_queries.append(
                    BCPHindsightQuery(
                        traj_slot=traj_slot,
                        kind="loo",
                        search_k=k,
                        prompt_text=loo_prompt,
                        target_action_text=term_ans,
                        prompt_ids=enc_loo[0],
                        target_action_ids=enc_loo[1],
                    )
                )

                # Intermediate 1-step bridge for 2 <= k < K (at k == K, U_step == U_term)
                if nec_mode == "dual_max" and 2 <= k < num_k and (t_turn.turn_index + 1) < len(turns):
                    nxt = turns[t_turn.turn_index + 1]
                    if nxt.action_text and nxt.action_type in {"tool_call", "answer"} and t_turn.tool_response_end <= nxt.content_start:
                        nxt_prefix = full_text[: nxt.content_start]
                        br_f_prompt = nxt_prefix + shell
                        br_a_prompt = (
                            ablate_tool_response_span(
                                nxt_prefix,
                                t_turn.tool_response_start,
                                t_turn.tool_response_end,
                                preserve_budget_line=preserve_budget_line,
                            )
                            + shell
                        )
                        enc_bf = _encode_pair(br_f_prompt, nxt.action_text)
                        enc_ba = _encode_pair(br_a_prompt, nxt.action_text)
                        if enc_bf is not None and enc_ba is not None:
                            local_queries.append(
                                BCPHindsightQuery(
                                    traj_slot=traj_slot,
                                    kind="br_f",
                                    search_k=k,
                                    prompt_text=br_f_prompt,
                                    target_action_text=nxt.action_text,
                                    prompt_ids=enc_bf[0],
                                    target_action_ids=enc_bf[1],
                                )
                            )
                            local_queries.append(
                                BCPHindsightQuery(
                                    traj_slot=traj_slot,
                                    kind="br_a",
                                    search_k=k,
                                    prompt_text=br_a_prompt,
                                    target_action_text=nxt.action_text,
                                    prompt_ids=enc_ba[0],
                                    target_action_ids=enc_ba[1],
                                )
                            )

            hs_turns.append(
                BCPHindsightTurn(
                    search_k=k,
                    obs_key=obs_key,
                    action_char_span=(t_turn.action_char_start, t_turn.action_char_end),
                    action_token_indices=tok_indices,
                )
            )

        if traj_ok and len(hs_turns) == num_k:
            hs_trajs.append(
                BCPHindsightTrajectory(
                    uid=uid,
                    traj_index=traj_idx,
                    num_searches=num_k,
                    terminal_answer_text=term_ans,
                    turns=tuple(hs_turns),
                )
            )
            queries.extend(local_queries)

    stats = {
        "bcp_hs/winning_multi_attempted": float(winning_multi_attempted),
        "bcp_hs/winning_multi_trajs": float(len(hs_trajs)),
        "bcp_hs/forward_queries": float(len(queries)),
        "bcp_hs/avg_tool_turns": total_tool_turns / max(len(trajectories), 1),
    }
    return hs_trajs, queries, stats


def compute_bcp_hindsight_ns_modulation(
    hs_trajs: Sequence[BCPHindsightTrajectory],
    queries: Sequence[BCPHindsightQuery],
    query_log_probs: Sequence[torch.Tensor | Sequence[float]],
    seq_shape: tuple[int, int],
    *,
    lambda_post: float = 0.2,
    beta_post: float = 0.45,
    clip_post: float = 3.0,
    enable_k1: bool = True,
    enable_necessity: bool = True,
    enable_sufficiency: bool = True,
    suf_thresh: float = 0.15,
    od_free: bool = True,
    dedup_doc_u: bool = True,
    scale_scope: str = "global",
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute bounded [-lambda_post, +lambda_post] Hindsight NS modulation scattered onto `<tool_call>` tokens."""
    if scale_scope not in CF_SCALE_SCOPES:
        raise ValueError(f"Unknown scale_scope: {scale_scope!r}")
    if len(queries) != len(query_log_probs):
        raise ValueError("queries and query_log_probs must have identical lengths")

    batch_size, seq_len = seq_shape
    mod = torch.zeros((batch_size, seq_len), dtype=torch.float32)

    lp_map: dict[tuple[int, str, int], float] = {}
    for q, lp in zip(queries, query_log_probs, strict=True):
        t = torch.as_tensor(lp, dtype=torch.float32).reshape(-1)
        if t.numel() == 0 or not torch.isfinite(t).all():
            continue
        lp_map[(q.traj_slot, q.kind, q.search_k)] = float(t.mean().item())

    raw_grouped: dict[tuple[str, int], list[tuple[int, BCPHindsightTurn, float]]] = defaultdict(list)
    u_nec_by_k: dict[int, list[float]] = defaultdict(list)
    gap_by_k: dict[int, list[float]] = defaultdict(list)
    redundant_turns: list[tuple[int, BCPHindsightTurn]] = []
    suf_eligible = 0
    od_demasked_count = 0
    od_u_lifts: list[float] = []

    for slot, traj in enumerate(hs_trajs):
        lp_term_f = lp_map.get((slot, "term_f", 0))
        if lp_term_f is None:
            continue
        lp_base = lp_map.get((slot, "base", 0))

        lp_suf_by_k: dict[int, float] = {}
        k_star = traj.num_searches
        if enable_sufficiency:
            for turn in traj.turns:
                if turn.search_k >= 2:
                    lp_suf = lp_map.get((slot, "suf", turn.search_k))
                    if lp_suf is not None:
                        lp_suf_by_k[turn.search_k] = lp_suf
                        gap_val = lp_term_f - lp_suf
                        gap_by_k[turn.search_k].append(gap_val)
                        suf_eligible += 1
                        if gap_val <= float(suf_thresh):
                            redundant_turns.append((traj.traj_index, turn))
                            k_star = min(k_star, turn.search_k - 1)

        for turn in traj.turns:
            if enable_necessity and (enable_k1 or turn.search_k >= 2):
                lp_loo = lp_map.get((slot, "loo", turn.search_k))
                if lp_loo is None:
                    continue
                u_term = lp_term_f - lp_loo
                u_nec = u_term
                lp_bf = lp_map.get((slot, "br_f", turn.search_k))
                lp_ba = lp_map.get((slot, "br_a", turn.search_k))
                if lp_bf is not None and lp_ba is not None:
                    u_nec = max(lp_bf - lp_ba, u_term)

                if od_free and enable_sufficiency and turn.search_k == k_star and k_star < traj.num_searches:
                    lp_after = lp_suf_by_k.get(k_star + 1)
                    lp_before = lp_base if k_star == 1 else lp_suf_by_k.get(k_star)
                    if lp_after is not None and lp_before is not None:
                        u_msp = lp_after - lp_before
                        if u_msp > u_nec:
                            od_u_lifts.append(u_msp - u_nec)
                            u_nec = u_msp
                        od_demasked_count += 1

                u_nec_by_k[turn.search_k].append(u_nec)
                raw_grouped[(traj.uid, turn.search_k)].append((traj.traj_index, turn, u_nec))

    # Rao-Blackwell same-docid pooling within winning (uid, k) subgroups
    grouped: dict[tuple[str, int], list[tuple[int, BCPHindsightTurn, float]]] = {}
    all_utils: list[float] = []
    step_utils: dict[int, list[float]] = defaultdict(list)

    for key, items in raw_grouped.items():
        _, k = key
        if dedup_doc_u and len(items) >= 2:
            buckets: dict[str, list[float]] = defaultdict(list)
            for idx_item, (_, turn, u_val) in enumerate(items):
                dkey = turn.obs_key if turn.obs_key else f"__unique_{idx_item}"
                buckets[dkey].append(u_val)
            means = {dk: float(np.mean(vs)) for dk, vs in buckets.items()}
            pooled = []
            for idx_item, (tidx, turn, _) in enumerate(items):
                dkey = turn.obs_key if turn.obs_key else f"__unique_{idx_item}"
                u_eff = means[dkey]
                pooled.append((tidx, turn, u_eff))
                all_utils.append(u_eff)
                step_utils[k].append(u_eff)
            grouped[key] = pooled
        else:
            grouped[key] = items
            for _, _, u_val in items:
                all_utils.append(u_val)
                step_utils[k].append(u_val)

    global_std = float(np.std(all_utils)) if len(all_utils) >= 2 else 1.0
    if not math.isfinite(global_std) or global_std <= GROUP_EPS:
        global_std = 1.0
    step_sigma = {
        k: (float(np.std(vs)) if len(vs) >= 2 and float(np.std(vs)) > GROUP_EPS else global_std)
        for k, vs in step_utils.items()
    }

    i_nec_signed: list[float] = []
    i_nec_abs: list[float] = []
    active_groups = 0
    for (_, k), items in grouped.items():
        if len(items) < 2:
            continue
        active_groups += 1
        vals = np.array([u for _, _, u in items], dtype=np.float64)
        denom = global_std if scale_scope == "global" else step_sigma[k]
        z = np.clip((vals - vals.mean()) / (denom + GROUP_EPS), -float(clip_post), float(clip_post))
        mods_raw = float(beta_post) * z
        for (tidx, turn, _), iv in zip(items, mods_raw, strict=True):
            i_nec_signed.append(float(iv))
            i_nec_abs.append(abs(float(iv)))
            m_val = float(lambda_post) * math.tanh(float(iv))
            cols = [c for c in turn.action_token_indices if 0 <= c < seq_len]
            if cols:
                mod[tidx, cols] = m_val

    for tidx, turn in redundant_turns:
        cols = [c for c in turn.action_token_indices if 0 <= c < seq_len]
        if cols:
            mod[tidx, cols] = -float(lambda_post)

    def _mean(xs: Sequence[float]) -> float:
        return float(np.mean(xs)) if len(xs) else 0.0

    metrics = {
        "bcp_hs/u_nec_k1_mean": _mean(u_nec_by_k.get(1, [])),
        "bcp_hs/u_nec_k2_mean": _mean(u_nec_by_k.get(2, [])),
        "bcp_hs/gap_k2_mean": _mean(gap_by_k.get(2, [])),
        "bcp_hs/suf_penalized_count": float(len(redundant_turns)),
        "bcp_hs/suf_penalized_ratio": len(redundant_turns) / max(suf_eligible, 1),
        "bcp_hs/od_demasked_count": float(od_demasked_count),
        "bcp_hs/od_demasked_ratio": od_demasked_count / max(len(hs_trajs), 1),
        "bcp_hs/od_u_lift_mean": _mean(od_u_lifts),
        "bcp_hs/global_sigma": float(global_std) if all_utils else 0.0,
        "bcp_hs/i_nec_abs_mean": _mean(i_nec_abs),
        "bcp_hs/signed_i_nec_mean": _mean(i_nec_signed),
        "bcp_hs/active_group_ratio": active_groups / max(len(grouped), 1),
    }
    return mod, metrics


def apply_bcp_hindsight_ns_advantages(
    advantages: torch.Tensor,
    modulation: torch.Tensor,
    response_mask: torch.Tensor,
) -> torch.Tensor:
    """Apply bounded Hindsight NS modulation: A_hat = A + |A| * mod, strictly preserving sign and zero-adv groups."""
    adv = torch.nan_to_num(advantages.float(), nan=0.0, posinf=0.0, neginf=0.0)
    m = torch.nan_to_num(modulation.to(device=adv.device, dtype=adv.dtype), nan=0.0, posinf=0.0, neginf=0.0)
    resp = response_mask.to(device=adv.device, dtype=adv.dtype)
    return torch.nan_to_num((adv + adv.abs() * m) * resp, nan=0.0, posinf=0.0, neginf=0.0).to(dtype=advantages.dtype)
