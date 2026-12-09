"""CPU-only selection of action-aligned supporting evidence."""

from dataclasses import dataclass
import re


ARTICLES = {"a", "an", "the"}
STOP = ARTICLES | set(
    "and are as at be been but by can did do does for from had has have he her his how i in is it its "
    "after before between during into more most of on or over she some than that their then there these they this to was were what when where "
    "which who whose will with would you first second one two only both same known also".split()
)
DOCUMENTS = re.compile(r"<documents>(.*?)</documents>", re.I | re.S)
DOC_HEADER = re.compile(r"(?m)^[ \t]*Doc[ \t]+\d+:[ \t]*([^\n]+)\n")
WORDS = re.compile(r"[^\W_]+", re.UNICODE)
ENTITY = re.compile(r"\b[A-Z][\w’'-]*(?: +[A-Z][\w’'-]*)+")


@dataclass(frozen=True)
class Evidence:
    title: str
    sentences: tuple[str, ...]
    serialized: str
    coverage_verifiable: bool = True


@dataclass(frozen=True)
class Document:
    title: str
    text: str


@dataclass(frozen=True)
class Selection:
    text: str
    remaining_ratio: float
    reachable_ratio: float
    sent_ratio: float
    empty_gap: bool
    fallback: bool
    suppress: bool
    turn: int
    has_evidence: bool = True


def enabled(config):
    return bool(config and (config.get("enable_remaining_mask") or config.get("enable_hop_progressive")))


def validate_config(config):
    options = config.get("teacher_privilege")
    if not enabled(options):
        return
    evisd = config.algorithm.evisd
    if not (evisd.enable and evisd.action_only and evisd.include_search and evisd.teacher_context == "evisd"):
        raise ValueError("Dynamic teacher privilege requires action-only EviSD with search enabled")
    if not 0 < options.coverage_recall_thresh <= 1:
        raise ValueError("coverage_recall_thresh must be in (0, 1]")
    if options.empty_gap_mode not in {"penalize", "zero_mod", "no_privilege"}:
        raise ValueError("empty_gap_mode must be penalize, zero_mod or no_privilege")


def words(text):
    return tuple(w for w in WORDS.findall(text.casefold()) if w not in ARTICLES)


def contains(tokens, phrase):
    return bool(phrase) and any(tokens[i] == phrase[0] and tokens[i:i + len(phrase)] == phrase
                                for i in range(len(tokens) - len(phrase) + 1))


def _items(value):
    if hasattr(value, "tolist"):
        value = value.tolist()
    return value if isinstance(value, (tuple, list)) else ()


def supporting_sentences(metadata, max_docs=None, max_sentences_per_doc=2):
    """Resolve annotated slots, retaining None for a title whose sentence cannot be verified."""
    if not isinstance(metadata, dict):
        return {}
    facts = metadata.get("supporting_facts")
    context = metadata.get("context")
    if not isinstance(facts, dict) or not isinstance(context, dict):
        return {}

    paragraphs = {}
    for title, sentences in zip(_items(context.get("title")), _items(context.get("sentences"))):
        if isinstance(title, str) and title.strip():
            paragraphs.setdefault(title, _items(sentences))
    grouped = {}
    ids = _items(facts.get("sent_id"))
    for slot, title in enumerate(_items(facts.get("title"))):
        if not isinstance(title, str) or not title.strip():
            continue
        if title not in grouped and max_docs is not None and len(grouped) >= max_docs:
            continue
        group = grouped.setdefault(title, [])
        if len(group) >= max_sentences_per_doc:
            continue
        paragraph = paragraphs.get(title, ())
        try:
            index = int(ids[slot])
            sentence = paragraph[index] if index >= 0 else None
        except (IndexError, TypeError, ValueError, OverflowError):
            sentence = None
        group.append(sentence.strip() if isinstance(sentence, str) and sentence.strip() else None)
    return grouped


def evidence_units(serialized, metadata):
    """Pair the exact original display lines with their first two annotated sentences."""
    if not serialized or serialized == "None provided":
        return []
    grouped = supporting_sentences(metadata)
    titles = sorted(grouped, key=len, reverse=True)
    units = []
    for line in re.split(r"\n(?=\s*[-*]\s)|\n\s*\n", serialized):
        body = re.sub(r"^\s*[-*]\s+", "", line).strip()
        if not body:
            continue
        title = next((t for t in titles if body == t or body.startswith(t + ": ")), None)
        if title is not None:
            annotated = grouped[title]
            sentences = tuple(s for s in annotated if s is not None)
            coverage_verifiable = len(sentences) == len(annotated)
        else:
            heading, separator, content = body.partition(": ")
            title = heading if separator else ""
            sentences = tuple(re.split(r"(?<=[.!?])\s+", content if separator else body))
            coverage_verifiable = not grouped
        units.append(Evidence(title, sentences, line.strip(), coverage_verifiable))
    return units


def visible_documents(prompt):
    documents = []
    for block in DOCUMENTS.findall(prompt):
        headers = list(DOC_HEADER.finditer(block))
        if not headers and block.strip():
            documents.append(Document("", block.strip()))
        for index, header in enumerate(headers):
            end = headers[index + 1].start() if index + 1 < len(headers) else len(block)
            documents.append(Document(header[1].strip(), block[header.end():end].strip()))
    return documents


def _covered(unit, docs_by_title, threshold):
    if not unit.coverage_verifiable:
        return False
    title = words(unit.title)
    docs = docs_by_title.get(title, ())
    evidence = [set(words(s)) - STOP for s in unit.sentences]
    return bool(title and docs and evidence) and all(
        bool(sentence) and
        any(len(sentence & doc) / len(sentence) >= threshold for doc in docs)
        for sentence in evidence
    )


def _title_reachable(title, anchors, vocabulary):
    phrase = words(re.sub(r"\s*\([^)]*\)\s*$", "", title))
    core = set(phrase) - STOP
    overlap = core & vocabulary
    return bool(core) and (
        any(contains(anchor, phrase) for anchor in anchors)
        or len(overlap) >= 2 and len(overlap) * 2 >= len(core)
    )


def select_evidence(units, question, documents, config, turn=0):
    has_gold_evidence = bool(units)
    if not has_gold_evidence:
        return Selection("", 0.0, 0.0, 0.0, False, False, False, turn, has_evidence=False)
    threshold = config.get("coverage_recall_thresh", 0.65)
    remaining = units
    if config.get("enable_remaining_mask"):
        docs_by_title = {}
        for doc in documents:
            if doc.title:
                docs_by_title.setdefault(words(doc.title), []).append(set(words(doc.text)) - STOP)
        remaining = [unit for unit in units if not _covered(unit, docs_by_title, threshold)]
    reachable = remaining
    if config.get("enable_hop_progressive") and remaining:
        anchors = [words(question), *(words(f"{doc.title}\n{doc.text}") for doc in documents)]
        vocabulary = set().union(*anchors) - STOP
        reachable = [unit for unit in remaining if _title_reachable(unit.title, anchors, vocabulary)]
        if not reachable:
            # Prefer title anchors. Named entities within evidence help with title aliases.
            reachable = [
                unit for unit in remaining
                if any(len(set(words(entity)) - STOP) >= 2 and any(contains(anchor, words(entity)) for anchor in anchors)
                       for text in unit.sentences for entity in ENTITY.findall(text))
            ]
    fallback = bool(remaining and not reachable)
    selected = remaining if fallback else reachable
    all_gold_covered = has_gold_evidence and not remaining
    count = len(units)
    return Selection("\n".join(unit.serialized for unit in selected),
                     len(remaining) / count, len(reachable) / count, len(selected) / count,
                     all_gold_covered, fallback,
                     all_gold_covered and config.get("empty_gap_mode", "penalize") == "zero_mod", turn)


def modulation_and_metrics(selections, mask, teacher_log_probs, student_log_probs, empty_gap_mode="penalize"):
    """Return the action mask, metrics, and optional row-wise search score policy."""
    import torch

    if len(selections) != mask.shape[0]:
        raise ValueError("Dynamic teacher selections must align with the action mask rows")
    rows = [i for i, selection in enumerate(selections) if selection is not None]
    values = [selections[i] for i in rows]
    annotated = [s for s in values if s.has_evidence]

    def mean(field, subset=annotated):
        return sum(getattr(value, field) for value in subset) / len(subset) if subset else 0.0

    metrics = {
        "dyn_priv/remaining_ratio_mean": mean("sent_ratio"),
        "dyn_priv/pre_frontier_remaining_ratio_mean": mean("remaining_ratio"),
        "dyn_priv/reachable_ratio_mean": mean("reachable_ratio"),
        "dyn_priv/reachable_ratio_mean_t0": mean("reachable_ratio", [s for s in annotated if s.turn == 0]),
        "dyn_priv/reachable_ratio_mean_later": mean("reachable_ratio", [s for s in annotated if s.turn > 0]),
        "dyn_priv/empty_gap_search_ratio": mean("empty_gap", values),
        "dyn_priv/penalized_search_ratio": mean("empty_gap", values) if empty_gap_mode == "penalize" else 0.0,
        "dyn_priv/fallback_ratio": mean("fallback", values),
        "dyn_priv/annotated_search_ratio": mean("has_evidence", values),
        "dyn_priv/search_steps": len(rows),
        "dyn_priv/pos_dlogp_ratio": 0.0,
    }
    if rows:
        action_mask = mask[rows].bool()
        counts = action_mask.sum(dim=-1)
        delta = torch.nan_to_num((teacher_log_probs[rows] - student_log_probs[rows]).float(),
                                nan=0.0, posinf=0.0, neginf=0.0)
        means = delta.masked_fill(~action_mask, 0).sum(dim=-1) / counts.clamp_min(1)
        metrics["dyn_priv/pos_dlogp_ratio"] = ((means.gt(0) & counts.gt(0)).sum() / counts.gt(0).sum().clamp_min(1)).item()
    suppressed = [i for i in rows if selections[i].has_evidence and selections[i].suppress]
    if suppressed:
        mask = mask.clone()
        mask[suppressed] = 0
    score_policy = None
    if empty_gap_mode == "penalize" and annotated:
        score_policy = torch.tensor([
            0 if s is None or not s.has_evidence else -1 if s.empty_gap else 1
            for s in selections
        ], dtype=torch.int8, device=mask.device).unsqueeze(1)
    return mask, metrics, score_policy
