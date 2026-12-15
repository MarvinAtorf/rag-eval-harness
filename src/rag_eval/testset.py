"""Generate the evaluation question set."""

import random
import re
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from rag_eval.cache import complete_structured
from rag_eval.config import ExperimentConfig, TestsetSettings
from rag_eval.ingest import Document

QuestionType = Literal["factual", "multi_hop", "unanswerable"]
CompleteFn = Callable[["Passage", QuestionType], "DraftQuestion"]
ProgressFn = Callable[[int, int], None]

_WORD = re.compile(r"[^\W_]+", re.UNICODE)
_SENTENCE_END = re.compile(r"[.!?]")
_QUESTION_TYPES: tuple[QuestionType, ...] = ("factual", "multi_hop", "unanswerable")
_STOPWORDS = frozenset(
    word.casefold()
    for word in (
        "der",
        "die",
        "das",
        "den",
        "dem",
        "des",
        "ein",
        "eine",
        "einer",
        "einem",
        "einen",
        "eines",
        "und",
        "oder",
        "aber",
        "doch",
        "sowie",
        "bzw",
        "beziehungsweise",
        "in",
        "im",
        "ins",
        "an",
        "am",
        "ans",
        "auf",
        "aufs",
        "aus",
        "bei",
        "beim",
        "mit",
        "nach",
        "von",
        "vom",
        "vor",
        "zu",
        "zum",
        "zur",
        "über",
        "unter",
        "zwischen",
        "durch",
        "für",
        "ohne",
        "gegen",
        "um",
        "bis",
        "seit",
        "während",
        "als",
        "wie",
        "so",
        "dass",
        "daß",
        "wenn",
        "weil",
        "ob",
        "da",
        "nicht",
        "nur",
        "auch",
        "noch",
        "schon",
        "sehr",
        "mehr",
        "weniger",
        "ist",
        "sind",
        "war",
        "waren",
        "wird",
        "werden",
        "wurde",
        "wurden",
        "hat",
        "haben",
        "hatte",
        "hatten",
        "sein",
        "seine",
        "seinem",
        "seinen",
        "seiner",
        "kann",
        "können",
        "muss",
        "müssen",
        "soll",
        "sollen",
        "sich",
        "er",
        "sie",
        "es",
        "wir",
        "ihr",
        "ihn",
        "ihm",
        "ihnen",
        "man",
        "dieser",
        "diese",
        "dieses",
        "diesen",
        "diesem",
        "jener",
        "jene",
        "jenes",
        "welche",
        "welcher",
        "welches",
        "welchem",
        "welchen",
        "was",
        "wer",
        "wo",
        "wann",
        "warum",
        "wieso",
        "weshalb",
        "hier",
        "dort",
        "dann",
        "also",
        "dabei",
        "dadurch",
        "dafür",
        "damit",
        "davon",
        "dazu",
        "deren",
        "dessen",
        "denen",
    )
)


class EvidenceSpan(BaseModel):
    """Absolute character offsets of one supporting quote."""

    model_config = ConfigDict(extra="forbid")

    start: int = Field(ge=0)
    end: int = Field(ge=1)

    @model_validator(mode="after")
    def end_after_start(self) -> "EvidenceSpan":
        """Reject an empty or backwards span."""
        if self.end <= self.start:
            raise ValueError("evidence span end must be greater than start")
        return self


class TestItem(BaseModel):
    """One evaluation question tied to a source passage."""

    model_config = ConfigDict(extra="forbid")

    question_id: str = Field(min_length=1)
    question: str = Field(min_length=1)
    ground_truth_answer: str = Field(min_length=1)
    source_doc: str = Field(min_length=1)
    source_passage: str = Field(min_length=1)
    passage_start: int = Field(ge=0)
    passage_end: int = Field(ge=1)
    question_type: QuestionType
    evidence_spans: list[EvidenceSpan]

    @model_validator(mode="after")
    def evidence_matches_type(self) -> "TestItem":
        """Require the span count that belongs to this question type."""
        if self.passage_end <= self.passage_start:
            raise ValueError("passage end must be greater than start")
        count = len(self.evidence_spans)
        if self.question_type == "unanswerable" and count != 0:
            raise ValueError("unanswerable items have no evidence spans")
        if self.question_type == "factual" and count != 1:
            raise ValueError("factual items need exactly one evidence span")
        if self.question_type == "multi_hop" and count < 2:
            raise ValueError("multi_hop items need at least two evidence spans")
        for span in self.evidence_spans:
            if span.start < self.passage_start or span.end > self.passage_end:
                raise ValueError("evidence span must lie inside the source passage")
        return self


class DraftQuestion(BaseModel):
    """Model output before it is checked against the passage."""

    model_config = ConfigDict(extra="forbid")

    question: str = Field(
        min_length=1,
        description="Natural user question, understandable without the passage",
    )
    ground_truth_answer: str = Field(
        min_length=1,
        description="Short answer supported by the passage",
    )
    supporting_quotes: list[str] = Field(
        description="Verbatim excerpts from the passage. Empty when unanswerable.",
    )


class Passage(BaseModel):
    """A character window taken from the cleaned document."""

    model_config = ConfigDict(extra="forbid")

    document: Document
    start: int = Field(ge=0)
    end: int = Field(ge=1)

    @property
    def text(self) -> str:
        """Return the document slice for this window."""
        return self.document.text[self.start : self.end]


def paragraph_spans(text: str) -> list[tuple[int, int]]:
    """Return offsets of blank-line-separated paragraphs."""
    spans: list[tuple[int, int]] = []
    offset = 0
    parts = text.split("\n\n")
    for index, part in enumerate(parts):
        if part.strip():
            leading = len(part) - len(part.lstrip())
            trailing = len(part) - len(part.rstrip())
            start = offset + leading
            end = offset + len(part) - trailing
            if end > start:
                spans.append((start, end))
        offset += len(part)
        if index < len(parts) - 1:
            offset += 2
    return spans


def window_spans(text: str, min_chars: int, max_chars: int) -> list[tuple[int, int]]:
    """Pack consecutive paragraphs into windows inside the length bounds.

    A paragraph longer than ``max_chars`` is cut on sentence boundaries instead.
    """
    windows: list[tuple[int, int]] = []
    paragraphs = paragraph_spans(text)
    for index, (start, end) in enumerate(paragraphs):
        if end - start > max_chars:
            windows.extend(_sentence_windows(text, start, end, min_chars, max_chars))
            continue
        stop = end
        cursor = index
        while cursor + 1 < len(paragraphs):
            next_end = paragraphs[cursor + 1][1]
            if next_end - start > max_chars:
                break
            cursor += 1
            stop = next_end
        if stop - start >= min_chars:
            windows.append((start, stop))
    return list(dict.fromkeys(windows))


def passage_sequence(
    documents: list[Document], settings: TestsetSettings
) -> list[Passage]:
    """Seeded, document-balanced passage order. Non-overlapping spans come first."""
    rng = random.Random(settings.seed)
    by_id = {document.doc_id: document for document in documents}
    pools: dict[str, list[tuple[int, int]]] = {}
    for document in documents:
        spans = [
            span
            for span in window_spans(
                document.text,
                settings.passage_min_chars,
                settings.passage_max_chars,
            )
            if not is_table_like(document.text[span[0] : span[1]], settings)
        ]
        rng.shuffle(spans)
        pools[document.doc_id] = spans
    order = list(pools)
    rng.shuffle(order)
    primary = _take_round_robin(order, pools, by_id, allow_overlap=False)
    used = {
        (passage.document.doc_id, passage.start, passage.end) for passage in primary
    }
    secondary = _take_round_robin(order, pools, by_id, allow_overlap=True, skip=used)
    return primary + secondary


def allocate_types(total: int, settings: TestsetSettings) -> list[QuestionType]:
    """Spread question types so the counts match the configured ratios."""
    names = list(_QUESTION_TYPES)
    ratios = (
        settings.factual_ratio,
        settings.multi_hop_ratio,
        settings.unanswerable_ratio,
    )
    raw = [total * ratio for ratio in ratios]
    floors = [int(value) for value in raw]
    leftover = total - sum(floors)
    ranking = sorted(
        range(len(names)), key=lambda index: (-(raw[index] - floors[index]), index)
    )
    counts = floors[:]
    for index in ranking[:leftover]:
        counts[index] += 1
    sequence: list[QuestionType] = []
    while len(sequence) < total:
        for name, count in zip(names, counts, strict=True):
            if count:
                sequence.append(name)
        counts = [max(count - 1, 0) for count in counts]
    return sequence


def words(text: str) -> list[str]:
    """Return casefolded word tokens."""
    return [match.group(0).casefold() for match in _WORD.finditer(text)]


def shares_ngram(question: str, passage: str, size: int) -> bool:
    """Return whether the question copies ``size`` consecutive passage words."""
    question_words = words(question)
    passage_words = words(passage)
    if size < 1 or len(question_words) < size or len(passage_words) < size:
        return False
    passage_ngrams = {
        tuple(passage_words[index : index + size])
        for index in range(len(passage_words) - size + 1)
    }
    return any(
        tuple(question_words[index : index + size]) in passage_ngrams
        for index in range(len(question_words) - size + 1)
    )


def matches_blocklist(question: str, phrases: list[str]) -> bool:
    """Return whether the question contains a blocklist phrase on a word boundary."""
    for phrase in phrases:
        pattern = rf"(?i)(?<!\w){re.escape(phrase)}(?!\w)"
        if re.search(pattern, question):
            return True
    return False


def content_words(text: str) -> list[str]:
    """Return casefolded words with German stopwords removed."""
    return [word for word in words(text) if word not in _STOPWORDS]


def evidence_word_overlap(question: str, quote: str) -> float:
    """Share of the question's content words that also occur in ``quote``."""
    question_words = content_words(question)
    if not question_words:
        return 1.0
    quote_words = set(content_words(quote))
    hits = sum(word in quote_words for word in question_words)
    return hits / len(question_words)


def answer_word_coverage(answer: str, quotes: list[str]) -> float:
    """Share of the answer's content words that occur in any evidence quote."""
    answer_words = content_words(answer)
    if not answer_words:
        return 0.0
    quote_words: set[str] = set()
    for quote in quotes:
        quote_words.update(content_words(quote))
    hits = sum(word in quote_words for word in answer_words)
    return hits / len(answer_words)


def is_table_like(text: str, settings: TestsetSettings) -> bool:
    """Return whether a window looks like a table or a list of short lines."""
    visible = [char for char in text if not char.isspace()]
    if not visible:
        return True
    digit_ratio = sum(char.isdigit() for char in visible) / len(visible)
    if digit_ratio > settings.max_digit_ratio:
        return True
    lines = [line.strip() for line in text.split("\n") if line.strip()]
    if not lines:
        return True
    short = sum(len(line) < settings.short_line_chars for line in lines)
    return short / len(lines) > settings.max_short_line_ratio


def _quote_text(item: TestItem, span: EvidenceSpan) -> str:
    start = span.start - item.passage_start
    end = span.end - item.passage_start
    return item.source_passage[start:end]


def filter_failures(item: TestItem, settings: TestsetSettings) -> list[str]:
    """Name the new acceptance checks that ``item`` fails."""
    reasons: list[str] = []
    if matches_blocklist(item.question, settings.blocklist):
        reasons.append("blocklist")
    if is_table_like(item.source_passage, settings):
        reasons.append("table")
    if item.question_type == "unanswerable":
        return reasons
    quotes = [_quote_text(item, span) for span in item.evidence_spans]
    limit = settings.max_evidence_word_overlap
    if any(evidence_word_overlap(item.question, quote) >= limit for quote in quotes):
        reasons.append("evidence_overlap")
    covered = answer_word_coverage(item.ground_truth_answer, quotes)
    if covered < settings.min_answer_grounding:
        reasons.append("answer_grounding")
    return reasons


def validate_draft(
    draft: DraftQuestion,
    passage: Passage,
    question_type: QuestionType,
    settings: TestsetSettings,
) -> TestItem | None:
    """Accept a draft, or return None when it fails a configured check."""
    question = draft.question.strip()
    if not question or matches_blocklist(question, settings.blocklist):
        return None
    if shares_ngram(question, passage.text, settings.max_shared_ngram):
        return None
    spans = _VALIDATORS[question_type](draft, passage)
    if spans is None:
        return None
    if is_table_like(passage.text, settings):
        return None
    if question_type == "unanswerable":
        answer = settings.refusal_answer
    else:
        answer = draft.ground_truth_answer.strip()
        if not answer or answer == settings.refusal_answer:
            return None
        quotes = [passage.document.text[span.start : span.end] for span in spans]
        if any(
            evidence_word_overlap(question, quote) >= settings.max_evidence_word_overlap
            for quote in quotes
        ):
            return None
        if answer_word_coverage(answer, quotes) < settings.min_answer_grounding:
            return None
    return TestItem(
        question_id="pending",
        question=question,
        ground_truth_answer=answer,
        source_doc=passage.document.doc_id,
        source_passage=passage.text,
        passage_start=passage.start,
        passage_end=passage.end,
        question_type=question_type,
        evidence_spans=spans,
    )


def generate_testset(
    documents: list[Document],
    config: ExperimentConfig,
    complete: CompleteFn,
    on_progress: ProgressFn | None = None,
) -> list[TestItem]:
    """Draw passages and keep one accepted question per allocated type slot."""
    settings = config.testset
    passages = passage_sequence(documents, settings)
    slots = allocate_types(settings.target_count, settings)
    items = _fill_slots(passages, slots, complete, settings, on_progress, already=0)
    return assign_ids(items)


def overlapping_evidence(items: list[TestItem]) -> list[tuple[str, str]]:
    """Return question pairs in one document whose evidence spans overlap."""
    grouped: dict[str, list[TestItem]] = {}
    for item in items:
        grouped.setdefault(item.source_doc, []).append(item)
    pairs: list[tuple[str, str]] = []
    for group in grouped.values():
        for index, left in enumerate(group):
            for right in group[index + 1 :]:
                if _evidence_overlaps(left, right):
                    pairs.append((left.question_id, right.question_id))
    return pairs


def supplement_testset(
    documents: list[Document],
    config: ExperimentConfig,
    complete: CompleteFn,
    kept: list[TestItem],
    minimum: int,
    on_progress: ProgressFn | None = None,
    blocked: list[tuple[str, int, int]] | None = None,
) -> list[TestItem]:
    """Add questions until ``minimum`` items remain.

    A candidate window is skipped when it overlaps the passage of an item
    already in the set, including items accepted earlier in this call.
    ``blocked`` spans are treated the same way, so a dropped passage is not
    drawn again.
    """
    if len(kept) >= minimum:
        return _require_disjoint_evidence(assign_ids(kept))
    settings = config.testset
    occupied: dict[str, list[tuple[int, int]]] = {}
    for item in kept:
        occupied.setdefault(item.source_doc, []).append(
            (item.passage_start, item.passage_end)
        )
    for doc_id, start, end in blocked or []:
        occupied.setdefault(doc_id, []).append((start, end))
    passages = passage_sequence(documents, settings)
    target = Counter(allocate_types(minimum, settings))
    have = Counter(item.question_type for item in kept)
    needed: list[QuestionType] = []
    for name in _QUESTION_TYPES:
        needed.extend([name] * max(0, target[name] - have[name]))
    short = minimum - len(kept)
    cycle_index = 0
    while len(needed) < short:
        needed.append(_QUESTION_TYPES[cycle_index % len(_QUESTION_TYPES)])
        cycle_index += 1
    extra = _fill_slots(
        passages,
        needed,
        complete,
        settings,
        on_progress,
        already=len(kept),
        occupied=occupied,
    )
    return _require_disjoint_evidence(assign_ids([*kept, *extra]))


def without_questions(items: list[TestItem], question_ids: set[str]) -> list[TestItem]:
    """Drop items whose ids are in ``question_ids``."""
    return [item for item in items if item.question_id not in question_ids]


def assign_ids(items: list[TestItem]) -> list[TestItem]:
    """Number items ``q001`` upward after sorting by document and offset."""
    ordered = sorted(
        items,
        key=lambda item: (
            item.source_doc,
            item.passage_start,
            item.passage_end,
            item.question_type,
            item.question,
        ),
    )
    return [
        item.model_copy(update={"question_id": f"q{index:03d}"})
        for index, item in enumerate(ordered, start=1)
    ]


def select_review(items: list[TestItem], sample_size: int) -> list[TestItem]:
    """Pick a review sample that includes every question type present."""
    pools: dict[QuestionType, list[TestItem]] = {name: [] for name in _QUESTION_TYPES}
    for item in items:
        pools[item.question_type].append(item)
    picked: list[TestItem] = []
    while len(picked) < sample_size:
        progressed = False
        for name in _QUESTION_TYPES:
            if not pools[name]:
                continue
            picked.append(pools[name].pop(0))
            progressed = True
            if len(picked) == sample_size:
                break
        if not progressed:
            break
    return picked


def write_testset(path: Path, items: list[TestItem]) -> None:
    """Write one JSON object per line."""
    path.parent.mkdir(parents=True, exist_ok=True)
    body = "".join(f"{item.model_dump_json()}\n" for item in assign_ids(items))
    path.write_text(body, encoding="utf-8")


def load_testset(path: Path) -> list[TestItem]:
    """Load a JSONL testset."""
    items: list[TestItem] = []
    for line_number, line in enumerate(
        path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        if not line.strip():
            continue
        try:
            items.append(TestItem.model_validate_json(line))
        except ValidationError as exc:
            message = f"invalid testset line {line_number} in {path}"
            raise ValueError(message) from exc
    return items


def build_completion(config: ExperimentConfig) -> CompleteFn:
    """Return a cached completion function for the configured generator."""
    provider = config.llm.generator.provider
    if provider != "anthropic":
        message = f"unsupported llm provider: {provider}"
        raise ValueError(message)
    model = config.llm.generator.model
    temperature = config.llm.temperature
    max_tokens = config.testset.max_tokens
    cache_dir = config.paths.cache_dir
    system = _system_prompt(config.testset)

    def complete(passage: Passage, question_type: QuestionType) -> DraftQuestion:
        prompt = _PROMPTS[question_type](passage, config.testset)
        return complete_structured(
            model=model,
            system=system,
            prompt=prompt,
            temperature=temperature,
            max_tokens=max_tokens,
            output_type=DraftQuestion,
            cache_dir=cache_dir,
        ).output

    return complete


def _sentence_windows(
    text: str,
    start: int,
    end: int,
    min_chars: int,
    max_chars: int,
) -> list[tuple[int, int]]:
    paragraph = text[start:end]
    boundaries = [match.end() for match in _SENTENCE_END.finditer(paragraph)]
    windows: list[tuple[int, int]] = []
    for origin in (0, *boundaries):
        if origin >= len(paragraph):
            continue
        best: int | None = None
        for boundary in boundaries:
            if boundary <= origin:
                continue
            length = boundary - origin
            if length > max_chars:
                break
            if length >= min_chars:
                best = boundary
        if best is not None:
            windows.append((start + origin, start + best))
    return list(dict.fromkeys(windows))


def _overlaps(start: int, end: int, spans: list[tuple[int, int]]) -> bool:
    return any(
        start < other_end and other_start < end for other_start, other_end in spans
    )


def _evidence_overlaps(left: TestItem, right: TestItem) -> bool:
    others = [(span.start, span.end) for span in right.evidence_spans]
    return any(_overlaps(span.start, span.end, others) for span in left.evidence_spans)


def _require_disjoint_evidence(items: list[TestItem]) -> list[TestItem]:
    """Reject a set in which two questions rest on overlapping evidence."""
    shared = overlapping_evidence(items)
    if shared:
        left, right = shared[0]
        message = f"overlapping evidence spans between {left} and {right}"
        raise RuntimeError(message)
    return items


def _take_round_robin(
    order: list[str],
    pools: dict[str, list[tuple[int, int]]],
    by_id: dict[str, Document],
    *,
    allow_overlap: bool,
    skip: set[tuple[str, int, int]] | None = None,
) -> list[Passage]:
    skipped = skip or set()
    cursors = {doc_id: 0 for doc_id in order}
    used: dict[str, list[tuple[int, int]]] = {doc_id: [] for doc_id in order}
    chosen: list[Passage] = []
    progressed = True
    while progressed:
        progressed = False
        for doc_id in order:
            spans = pools[doc_id]
            cursor = cursors[doc_id]
            picked = False
            while cursor < len(spans):
                start, end = spans[cursor]
                cursor += 1
                if (doc_id, start, end) in skipped:
                    continue
                if not allow_overlap and _overlaps(start, end, used[doc_id]):
                    continue
                cursors[doc_id] = cursor
                used[doc_id].append((start, end))
                chosen.append(Passage(document=by_id[doc_id], start=start, end=end))
                progressed = True
                picked = True
                break
            if not picked:
                cursors[doc_id] = cursor
    return chosen


def _quotes_to_spans(passage: Passage, quotes: list[str]) -> list[EvidenceSpan] | None:
    """Map each verbatim quote to its first absolute span inside the passage."""
    spans: list[EvidenceSpan] = []
    for quote in quotes:
        index = passage.text.find(quote)
        if index < 0:
            return None
        start = passage.start + index
        end = start + len(quote)
        if passage.document.text[start:end] != quote:
            return None
        spans.append(EvidenceSpan(start=start, end=end))
    return spans


def _clean_quotes(quotes: list[str]) -> list[str] | None:
    cleaned = [quote.strip() for quote in quotes]
    if any(not quote for quote in cleaned):
        return None
    if len(set(cleaned)) != len(cleaned):
        return None
    return cleaned


def _validate_factual(
    draft: DraftQuestion, passage: Passage
) -> list[EvidenceSpan] | None:
    quotes = _clean_quotes(draft.supporting_quotes)
    if quotes is None or len(quotes) != 1:
        return None
    return _quotes_to_spans(passage, quotes)


def _validate_multi_hop(
    draft: DraftQuestion, passage: Passage
) -> list[EvidenceSpan] | None:
    quotes = _clean_quotes(draft.supporting_quotes)
    if quotes is None or len(quotes) < 2:
        return None
    return _quotes_to_spans(passage, quotes)


def _validate_unanswerable(
    draft: DraftQuestion, passage: Passage
) -> list[EvidenceSpan] | None:
    del draft, passage
    return []


_VALIDATORS: dict[
    QuestionType,
    Callable[[DraftQuestion, Passage], list[EvidenceSpan] | None],
] = {
    "factual": _validate_factual,
    "multi_hop": _validate_multi_hop,
    "unanswerable": _validate_unanswerable,
}


def _system_prompt(settings: TestsetSettings) -> str:
    banned = ", ".join(f'"{phrase}"' for phrase in settings.blocklist)
    return (
        "You write evaluation questions about a source passage.\n"
        "Write a natural user question in your own words, "
        "in the language of the passage.\n"
        "The question must be understandable without the passage. "
        f"Do not use these words or phrases: {banned}.\n"
        "Do not reuse "
        f"{settings.max_shared_ngram} or more consecutive words from the passage.\n"
        "supporting_quotes are verbatim excerpts copied from the passage."
    )


def _factual_prompt(passage: Passage, settings: TestsetSettings) -> str:
    del settings
    return (
        f"Passage:\n{passage.text}\n\n"
        "Write one factual question a reader could ask without seeing this passage.\n"
        "It must be answerable from a single fact in the passage.\n"
        "ground_truth_answer is a short answer supported by that fact.\n"
        "supporting_quotes contains exactly one verbatim excerpt from the passage."
    )


def _multi_hop_prompt(passage: Passage, settings: TestsetSettings) -> str:
    del settings
    return (
        f"Passage:\n{passage.text}\n\n"
        "Write one question that requires combining two distinct facts "
        "from the passage.\n"
        "The question must be understandable without the passage.\n"
        "ground_truth_answer is a short answer that needs both facts.\n"
        "supporting_quotes contains at least two different verbatim excerpts, "
        "one per fact."
    )


def _unanswerable_prompt(passage: Passage, settings: TestsetSettings) -> str:
    return (
        f"Passage:\n{passage.text}\n\n"
        "Write one on-topic question about a specific detail this passage "
        "does not contain, and that an encyclopedia article on this topic "
        "would plausibly not contain either.\n"
        "The question must be understandable without the passage.\n"
        "Set supporting_quotes to an empty list.\n"
        f"Set ground_truth_answer to exactly: {settings.refusal_answer}"
    )


_PROMPTS: dict[QuestionType, Callable[[Passage, TestsetSettings], str]] = {
    "factual": _factual_prompt,
    "multi_hop": _multi_hop_prompt,
    "unanswerable": _unanswerable_prompt,
}


def _fill_slots(
    passages: list[Passage],
    slots: list[QuestionType],
    complete: CompleteFn,
    settings: TestsetSettings,
    on_progress: ProgressFn | None,
    *,
    already: int,
    occupied: dict[str, list[tuple[int, int]]] | None = None,
) -> list[TestItem]:
    items: list[TestItem] = []
    cursor = 0
    for question_type in slots:
        accepted: TestItem | None = None
        while cursor < len(passages):
            passage = passages[cursor]
            cursor += 1
            doc_id = passage.document.doc_id
            if occupied is not None and _overlaps(
                passage.start, passage.end, occupied.get(doc_id, [])
            ):
                continue
            try:
                draft = complete(passage, question_type)
            except (ValidationError, ValueError):
                continue
            accepted = validate_draft(draft, passage, question_type, settings)
            if accepted is not None:
                if occupied is not None:
                    occupied.setdefault(doc_id, []).append((passage.start, passage.end))
                break
        if accepted is None:
            kept = already + len(items)
            message = (
                f"ran out of passages after {kept} of {already + len(slots)} questions"
            )
            raise RuntimeError(message)
        items.append(accepted)
        if on_progress is not None:
            on_progress(already + len(items), already + len(slots))
    return items
