"""Tests for passage sampling and question generation."""

from collections import Counter
from io import StringIO
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError
from rich.console import Console
from typer.testing import CliRunner

from rag_eval.cli import app
from rag_eval.config import ExperimentConfig, load_config
from rag_eval.config import TestsetSettings as SamplingSettings
from rag_eval.ingest import Document
from rag_eval.testset import (
    DraftQuestion,
    EvidenceSpan,
    Passage,
    QuestionType,
    TestItem,
    allocate_types,
    answer_word_coverage,
    build_completion,
    content_words,
    evidence_word_overlap,
    generate_testset,
    is_table_like,
    load_testset,
    matches_blocklist,
    overlapping_evidence,
    paragraph_spans,
    passage_sequence,
    shares_ngram,
    supplement_testset,
    validate_draft,
    window_spans,
    without_questions,
    words,
    write_testset,
)

ROOT = Path(__file__).resolve().parents[1]
_BLOCKLIST = [
    "Text",
    "Abschnitt",
    "Passage",
    "oben",
    "hier genannt",
    "dieser Artikel",
]


def _settings(**overrides: object) -> SamplingSettings:
    values: dict[str, object] = {
        "target_count": 4,
        "factual_ratio": 0.5,
        "multi_hop_ratio": 0.25,
        "unanswerable_ratio": 0.25,
        "passage_min_chars": 40,
        "passage_max_chars": 80,
        "seed": 1,
        "review_sample": 3,
        "max_tokens": 32,
        "refusal_answer": "nicht im Kontext",
        "max_shared_ngram": 5,
        "max_evidence_word_overlap": 0.6,
        "min_answer_grounding": 0.5,
        "max_digit_ratio": 0.25,
        "max_short_line_ratio": 0.5,
        "short_line_chars": 40,
        "blocklist": _BLOCKLIST,
    }
    values.update(overrides)
    return SamplingSettings.model_validate(values)


def _config(settings: SamplingSettings | None = None) -> ExperimentConfig:
    config = load_config(ROOT / "configs" / "experiment.yaml")
    data = config.model_dump(exclude={"variants"})
    data["testset"] = (settings or _settings()).model_dump()
    return ExperimentConfig.model_validate(data)


def _paragraph(prefix: str, index: int) -> str:
    label = "abcdefghij"[index]
    tokens = " ".join(f"{prefix}{label}wort{token}" for token in "abcdefgh")
    return f"{tokens}."


def _documents() -> list[Document]:
    documents: list[Document] = []
    for doc_id, prefix in (("a.txt", "a"), ("b.txt", "b")):
        text = "\n\n".join(_paragraph(prefix, index) for index in range(4))
        documents.append(Document(doc_id=doc_id, text=text))
    return documents


def _anchored(snippet: str) -> str:
    tokens = content_words(snippet) or words(snippet)
    return tokens[0]


def _good(passage: Passage, question_type: QuestionType) -> DraftQuestion:
    if question_type == "unanswerable":
        return DraftQuestion(
            question="Welche Seriennummer traegt das Ersatzteil im Kellerregal?",
            ground_truth_answer="ignored",
            supporting_quotes=[],
        )
    first = passage.text[:12]
    question = "Weshalb qualmt der Kessel gerade am Montagmorgen?"
    if question_type == "multi_hop":
        last = passage.text[-12:]
        return DraftQuestion(
            question=question,
            ground_truth_answer=f"{_anchored(first)} {_anchored(last)}",
            supporting_quotes=[first, last],
        )
    return DraftQuestion(
        question=question,
        ground_truth_answer=_anchored(first),
        supporting_quotes=[first],
    )


def test_sampler_does_not_use_chunking() -> None:
    source = Path(generate_testset.__code__.co_filename).read_text(encoding="utf-8")
    assert "chunking" not in source


def test_paragraph_offsets_match_the_slice() -> None:
    text = "  Alpha  \n\nBeta gamma."
    spans = paragraph_spans(text)
    assert [text[start:end] for start, end in spans] == ["Alpha", "Beta gamma."]


def test_windows_are_exact_slices_inside_bounds() -> None:
    text = "Alpha beta gamma delta. " * 12
    spans = window_spans(text, 40, 80)
    assert spans
    for start, end in spans:
        piece = text[start:end]
        assert piece == text[start:end]
        assert 40 <= len(piece) <= 80
        assert piece[-1] in ".!?"


def test_passage_sequence_is_stable_and_mixes_documents() -> None:
    documents = _documents()
    settings = _settings()
    first = passage_sequence(documents, settings)
    second = passage_sequence(documents, settings)
    keys = [(item.document.doc_id, item.start, item.end) for item in first]
    assert keys == [(item.document.doc_id, item.start, item.end) for item in second]
    assert {item.document.doc_id for item in first[:2]} == {"a.txt", "b.txt"}
    for passage in first:
        assert passage.text == passage.document.text[passage.start : passage.end]
        assert (
            settings.passage_min_chars
            <= len(passage.text)
            <= settings.passage_max_chars
        )


def test_ngram_and_blocklist_filters() -> None:
    passage = "alpha beta gamma delta epsilon zeta eta"
    assert not shares_ngram("alpha beta gamma delta anders", passage, 5)
    assert shares_ngram("alpha beta gamma delta epsilon extra", passage, 5)
    assert shares_ngram("ALPHA BETA GAMMA DELTA EPSILON", passage, 5)
    assert matches_blocklist("im Text steht die Antwort", ["Text"])
    assert not matches_blocklist("Kontext ist wichtig fuer die Suche", ["Text"])
    assert matches_blocklist("dieser Artikel erklaert das", ["dieser Artikel"])
    assert not matches_blocklist("Passagen sind lang", ["Passage"])


def test_generate_testset_keeps_spans_mix_and_jsonl(tmp_path: Path) -> None:
    documents = _documents()
    config = _config()
    items = generate_testset(documents, config, _good)
    counts = Counter(item.question_type for item in items)
    assert counts == Counter(
        allocate_types(config.testset.target_count, config.testset)
    )
    assert [item.question_id for item in items] == ["q001", "q002", "q003", "q004"]
    by_id = {document.doc_id: document for document in documents}
    for item in items:
        document = by_id[item.source_doc]
        assert (
            item.source_passage == document.text[item.passage_start : item.passage_end]
        )
        if item.question_type == "unanswerable":
            assert item.evidence_spans == []
            assert item.ground_truth_answer == "nicht im Kontext"
            continue
        quotes = [document.text[span.start : span.end] for span in item.evidence_spans]
        assert quotes[0] == item.source_passage[:12]
        assert all(quote in item.source_passage for quote in quotes)
        if item.question_type == "multi_hop":
            assert len(quotes) == 2
            assert quotes[1] == item.source_passage[-12:]
    path = tmp_path / "testset.jsonl"
    write_testset(path, items)
    assert load_testset(path) == items


def test_unstructured_response_is_skipped() -> None:
    calls = {"n": 0}

    def complete(passage: Passage, question_type: QuestionType) -> DraftQuestion:
        calls["n"] += 1
        if calls["n"] == 1:
            message = "model returned no structured output"
            raise ValueError(message)
        return _good(passage, question_type)

    settings = _settings(target_count=1, review_sample=1)
    items = generate_testset(_documents(), _config(settings), complete)
    assert len(items) == 1
    assert calls["n"] == 2


def test_copied_question_is_skipped() -> None:
    calls = {"n": 0}

    def complete(passage: Passage, question_type: QuestionType) -> DraftQuestion:
        calls["n"] += 1
        if calls["n"] == 1:
            copied = " ".join(words(passage.text)[:5])
            return DraftQuestion(
                question=copied,
                ground_truth_answer="Ein Defekt.",
                supporting_quotes=[passage.text[:12]],
            )
        return _good(passage, question_type)

    settings = _settings(target_count=1, review_sample=1)
    items = generate_testset(_documents(), _config(settings), complete)
    assert len(items) == 1
    assert calls["n"] == 2
    assert items[0].question_type == "factual"


def test_reordered_evidence_copy_is_rejected() -> None:
    settings = _settings()
    question = "Theta eta zeta epsilon delta gamma beta alpha?"
    quote = "alpha beta gamma delta epsilon zeta eta theta"
    assert evidence_word_overlap(question, quote) >= settings.max_evidence_word_overlap
    assert not shares_ngram(question, quote, settings.max_shared_ngram)
    passage = Passage(
        document=Document(doc_id="a.txt", text=f"Intro. {quote}."),
        start=7,
        end=7 + len(quote),
    )
    draft = DraftQuestion(
        question=question,
        ground_truth_answer="alpha theta",
        supporting_quotes=[quote],
    )
    assert validate_draft(draft, passage, "factual", settings) is None


def test_ungrounded_answer_is_rejected() -> None:
    settings = _settings()
    quote = "Die Hauptstadt heisst Berlin."
    assert answer_word_coverage("Berlin Hauptstadt", [quote]) == 1
    assert answer_word_coverage("Paris Metropole", [quote]) == 0
    passage = Passage(
        document=Document(doc_id="a.txt", text=quote),
        start=0,
        end=len(quote),
    )
    draft = DraftQuestion(
        question="Wo liegt das Regierungsviertel der Bundesrepublik?",
        ground_truth_answer="Paris Metropole",
        supporting_quotes=[quote],
    )
    assert validate_draft(draft, passage, "factual", settings) is None


def test_table_windows_are_skipped() -> None:
    settings = _settings(passage_min_chars=40, passage_max_chars=400)
    prose = "Alpha beta gamma delta epsilon zeta eta theta iota kappa lambda. " * 4
    table = "\n".join(f"{index} Land {index}" for index in range(30))
    documents = [
        Document(doc_id="prose.txt", text=prose),
        Document(doc_id="table.txt", text=table),
    ]
    assert is_table_like(table, settings)
    assert not is_table_like(prose, settings)
    chosen = passage_sequence(documents, settings)
    assert chosen
    assert {passage.document.doc_id for passage in chosen} == {"prose.txt"}


def test_new_blocklist_phrases_are_rejected() -> None:
    assert matches_blocklist("Welche Arten werden genannt?", ["genannt"])
    assert matches_blocklist("Das wird beschrieben.", ["beschrieben"])
    assert matches_blocklist(
        "Was steht laut der Beschreibung fest?",
        ["laut der Beschreibung"],
    )
    assert not matches_blocklist("Die sogenannte Anlage steht.", ["genannt"])


def test_blocklist_question_is_rejected() -> None:
    documents = _documents()
    passage = passage_sequence(documents, _settings())[0]
    draft = _good(passage, "factual")
    rejected = draft.model_copy(update={"question": "Was steht oben im Bericht?"})
    assert validate_draft(rejected, passage, "factual", _settings()) is None
    assert validate_draft(draft, passage, "factual", _settings()) is not None


def _item(
    question_id: str,
    source_doc: str,
    passage: tuple[int, int],
    spans: list[tuple[int, int]],
    question_type: QuestionType = "factual",
) -> TestItem:
    start, end = passage
    return TestItem(
        question_id=question_id,
        question="Weshalb qualmt der Kessel gerade am Montagmorgen?",
        ground_truth_answer="nicht im Kontext"
        if question_type == "unanswerable"
        else "Antwort",
        source_doc=source_doc,
        source_passage="x" * (end - start),
        passage_start=start,
        passage_end=end,
        question_type=question_type,
        evidence_spans=[EvidenceSpan(start=begin, end=stop) for begin, stop in spans],
    )


def test_overlapping_evidence_reports_shared_spans() -> None:
    left = _item("q001", "a.txt", (0, 40), [(10, 20)])
    right = _item("q002", "a.txt", (0, 40), [(18, 30)])
    touching = _item("q003", "a.txt", (30, 50), [(30, 40)])
    other_doc = _item("q004", "b.txt", (0, 40), [(10, 20)])
    unanswered = _item("q005", "a.txt", (0, 40), [], "unanswerable")
    assert overlapping_evidence([left, right, touching, other_doc, unanswered]) == [
        ("q001", "q002")
    ]


def test_supplement_skips_windows_overlapping_existing_items() -> None:
    sentence = "Alpha beta gamma delta epsilon zeta eta theta. "
    text = sentence * 8
    settings = _settings(passage_min_chars=80, passage_max_chars=160, seed=1)
    documents = [Document(doc_id="note.txt", text=text)]
    kept_start, kept_end = 100, 200
    kept = _item("kept", "note.txt", (kept_start, kept_end), [(110, 130)])
    kept = kept.model_copy(update={"source_passage": text[kept_start:kept_end]})
    sequence = passage_sequence(documents, settings)
    assert any(
        passage.start < kept_end and kept_start < passage.end for passage in sequence
    )
    seen: list[tuple[int, int]] = []

    def complete(passage: Passage, question_type: QuestionType) -> DraftQuestion:
        seen.append((passage.start, passage.end))
        return _good(passage, question_type)

    filled = supplement_testset(
        documents, _config(settings), complete, [kept], minimum=2
    )
    assert len(filled) == 2
    assert seen
    for start, end in seen:
        assert not (start < kept_end and kept_start < end)
    assert overlapping_evidence(filled) == []


def test_supplement_skips_blocked_passages() -> None:
    sentence = "Alpha beta gamma delta epsilon zeta eta theta. "
    text = sentence * 8
    settings = _settings(passage_min_chars=80, passage_max_chars=160, seed=1)
    documents = [Document(doc_id="note.txt", text=text)]
    blocked = passage_sequence(documents, settings)[0]
    seen: list[tuple[int, int]] = []

    def complete(passage: Passage, question_type: QuestionType) -> DraftQuestion:
        seen.append((passage.start, passage.end))
        return _good(passage, question_type)

    filled = supplement_testset(
        documents,
        _config(settings),
        complete,
        [],
        minimum=1,
        blocked=[("note.txt", blocked.start, blocked.end)],
    )
    assert len(filled) == 1
    assert seen
    for start, end in seen:
        assert not (start < blocked.end and blocked.start < end)


def test_reviewed_testset_has_disjoint_evidence() -> None:
    items = load_testset(ROOT / "data" / "testset.jsonl")
    assert overlapping_evidence(items) == []


def test_supplement_fills_back_up_to_the_minimum() -> None:
    documents = _documents()
    config = _config()
    items = generate_testset(documents, config, _good)
    kept = without_questions(items, {items[0].question_id, items[1].question_id})
    filled = supplement_testset(documents, config, _good, kept, minimum=4)
    assert len(filled) == 4
    assert {item.question_id for item in filled} == {"q001", "q002", "q003", "q004"}


def test_unknown_provider_is_rejected() -> None:
    config = _config()
    generator = config.llm.generator.model_copy(update={"provider": "other"})
    llm = config.llm.model_copy(update={"generator": generator})
    config = config.model_copy(update={"llm": llm})
    with pytest.raises(ValueError, match="unsupported llm provider"):
        build_completion(config)


def test_cli_writes_once_unless_forced(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    raw = yaml.safe_load(
        (ROOT / "configs" / "experiment.yaml").read_text(encoding="utf-8")
    )
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    text = "\n\n".join(_paragraph("n", index) for index in range(6))
    (raw_dir / "note.txt").write_text(text, encoding="utf-8")
    raw["paths"] = {
        "raw_dir": str(raw_dir),
        "testset": str(tmp_path / "testset.jsonl"),
        "results_db": str(tmp_path / "results.db"),
        "demo_db": str(tmp_path / "demo.db"),
        "attribution": str(tmp_path / "attribution.yaml"),
        "cache_dir": str(tmp_path / "cache"),
        "chroma_dir": str(tmp_path / "chroma"),
    }
    raw["testset"]["target_count"] = 4
    raw["testset"]["factual_ratio"] = 0.5
    raw["testset"]["multi_hop_ratio"] = 0.25
    raw["testset"]["unanswerable_ratio"] = 0.25
    raw["testset"]["passage_min_chars"] = 40
    raw["testset"]["passage_max_chars"] = 80
    raw["testset"]["review_sample"] = 3
    config_path = tmp_path / "experiment.yaml"
    config_path.write_text(yaml.safe_dump(raw, allow_unicode=True), encoding="utf-8")
    buffer = StringIO()
    monkeypatch.setattr("rag_eval.cli.console", Console(file=buffer, width=120))
    monkeypatch.setattr("rag_eval.cli.build_completion", lambda config: _good)
    runner = CliRunner()
    result = runner.invoke(app, ["testset", "--config", str(config_path)])
    assert result.exit_code == 0, result.stdout
    assert "UNANSWERABLE" in buffer.getvalue()
    stored = (tmp_path / "testset.jsonl").read_text(encoding="utf-8")

    def fail(config: ExperimentConfig) -> object:
        del config
        message = "should not generate"
        raise AssertionError(message)

    monkeypatch.setattr("rag_eval.cli.build_completion", fail)
    again = runner.invoke(app, ["testset", "--config", str(config_path)])
    assert again.exit_code == 0
    assert (tmp_path / "testset.jsonl").read_text(encoding="utf-8") == stored

    def other(passage: Passage, question_type: QuestionType) -> DraftQuestion:
        draft = _good(passage, question_type)
        if question_type == "unanswerable":
            question = "Welches Baujahr hat die Pumpe im Nebenraum?"
        else:
            question = "Wieso pfeift der Kessel am Dienstagmorgen?"
        return draft.model_copy(update={"question": question})

    monkeypatch.setattr("rag_eval.cli.build_completion", lambda config: other)
    forced = runner.invoke(app, ["testset", "--config", str(config_path), "--force"])
    assert forced.exit_code == 0, forced.stdout
    assert (tmp_path / "testset.jsonl").read_text(encoding="utf-8") != stored


def test_cli_help_offers_force() -> None:
    result = CliRunner().invoke(app, ["testset", "--help"])
    assert result.exit_code == 0
    assert "--force" in result.stdout


def test_load_testset_rejects_a_bad_line(tmp_path: Path) -> None:
    path = tmp_path / "testset.jsonl"
    path.write_text("{}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="invalid testset line"):
        load_testset(path)
    with pytest.raises(ValidationError):
        _settings(factual_ratio=0.9)
