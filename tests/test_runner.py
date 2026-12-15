"""Tests for variant selection, cost estimates, resume, and retries."""

import asyncio
import io
import sqlite3
from pathlib import Path

import httpx
import pytest
from anthropic import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    RateLimitError,
)
from rich.console import Console

from rag_eval.cache import complete_text
from rag_eval.chunking import Chunk
from rag_eval.config import ExperimentConfig, load_config, retrieval_config_hash
from rag_eval.generation import GenerationResult, generation_prompt
from rag_eval.judge import (
    JudgeScores,
    MetricJudgement,
    judge_config_hash,
    judge_prompt,
)
from rag_eval.metrics import RetrievalResult, VariantSummary
from rag_eval.runner import (
    RunReport,
    VariantRunSummary,
    call_with_backoff,
    estimate_cost,
    render_summary,
    resolve_retrieval_run,
    run_selected_variants,
    select_run_variants,
    token_heuristic_usd,
)
from rag_eval.storage import (
    latest_run,
    read_generation_results,
    start_run,
    write_chunks,
    write_generation_results,
    write_judge_results,
    write_retrieval_results,
)
from rag_eval.testset import EvidenceSpan, QuestionType, TestItem

ROOT = Path(__file__).resolve().parents[1]
BASELINE = "fixed_512__minilm__k5__off"
EXTRA = "fixed_512__e5-small__k5__off"


def test_selection_dedups_baseline_and_includes_extra_once() -> None:
    variants = [
        _variant("k3-best", 3),
        _variant("k3-rest", 3),
        _variant(BASELINE, 5, baseline=True),
        _variant(EXTRA, 5),
        _variant("k5-rest", 5),
    ]
    summaries = [
        _summary("k3-best", 3, 0.9),
        _summary("k3-rest", 3, 0.1),
        _summary(BASELINE, 5, 0.2, baseline=True),
        _summary(EXTRA, 5, 0.8),
        _summary("k5-rest", 5, 0.1),
    ]
    chosen = select_run_variants(
        summaries,
        variants,
        n_per_k=1,
        extra_variant_ids=[EXTRA],
    )
    assert [variant.variant_id for variant in chosen] == ["k3-best", EXTRA, BASELINE]

    summaries[2] = _summary(BASELINE, 5, 0.95, baseline=True)
    summaries[3] = _summary(EXTRA, 5, 0.2)
    chosen = select_run_variants(
        summaries,
        variants,
        n_per_k=1,
        extra_variant_ids=[EXTRA, BASELINE],
    )
    assert [variant.variant_id for variant in chosen] == ["k3-best", BASELINE, EXTRA]


def test_unknown_extra_variant_is_rejected() -> None:
    with pytest.raises(ValueError, match="unknown variant missing"):
        select_run_variants(
            [_summary(BASELINE, 5, 1, baseline=True)],
            [_variant(BASELINE, 5, baseline=True)],
            n_per_k=1,
            extra_variant_ids=["missing"],
        )


def test_estimate_counts_only_uncached_calls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config, run_id, chunk = _prepare(tmp_path, [BASELINE])
    calls = _install_text(monkeypatch)
    items = [
        _item("q-new", "Was ist neu?", "factual"),
        _item("q-refuse", "Was fehlt?", "unanswerable"),
        _item("q-old", "Was ist alt?", "factual"),
        _item("q-done", "Was ist fertig?", "factual"),
        _item("q-cache", "Was liegt im Cache?", "factual"),
    ]
    _write_retrieval(config, run_id, [BASELINE], items, chunk.chunk_id)
    _store_answer(config, run_id, BASELINE, items[1], "nicht im Kontext", refused=True)
    _store_answer(config, run_id, BASELINE, items[2], "alte Antwort", refused=False)
    _store_judgement(config, run_id, BASELINE, "q-old", score=0, config_hash=None)
    _store_answer(config, run_id, BASELINE, items[3], "fertige Antwort", refused=False)
    _store_judgement(
        config,
        run_id,
        BASELINE,
        "q-done",
        score=1,
        config_hash=judge_config_hash(config),
    )
    system, prompt = generation_prompt(config, items[4], [chunk])
    complete_text(
        model=config.llm.generator.model,
        system=system,
        prompt=prompt,
        temperature=config.llm.temperature,
        max_tokens=config.generation.max_tokens,
        cache_dir=config.paths.cache_dir,
    )
    seeded = len(calls)
    estimate = estimate_cost(
        config,
        items,
        run_id,
        [_variant(BASELINE, 5, baseline=True)],
    )
    generation, judge = estimate.stages
    assert generation.calls == 2
    assert generation.uncached == 1
    assert judge.calls == 3
    assert judge.uncached == 3
    assert len(calls) == seeded


def test_estimate_includes_extra_variants_and_uses_mean_cost(tmp_path: Path) -> None:
    config, run_id, chunk = _prepare(tmp_path, [BASELINE, EXTRA])
    items = [_item("q-done", "Fertig?", "factual"), _item("q-new", "Neu?", "factual")]
    _write_retrieval(config, run_id, [BASELINE, EXTRA], items, chunk.chunk_id)
    _store_answer(
        config,
        run_id,
        BASELINE,
        items[0],
        "fertig",
        refused=False,
        cost_usd=0.2,
    )
    _store_judgement(
        config,
        run_id,
        BASELINE,
        "q-done",
        score=1,
        config_hash=judge_config_hash(config),
        judge_cost_usd=0.5,
        judge_tokens_in=12,
    )
    variants = [
        _variant(BASELINE, 5, baseline=True),
        _variant(EXTRA, 5),
    ]
    estimate = estimate_cost(config, items, run_id, variants)
    generation, judge = estimate.stages
    # Baseline q-done is skipped. Baseline q-new and both extra questions remain.
    assert generation.calls == 3
    assert generation.uncached == 3
    assert judge.uncached == 3
    assert generation.estimated_usd == pytest.approx(0.6)
    assert judge.estimated_usd == pytest.approx(1.5)
    assert EXTRA in [variant.variant_id for variant in variants]


def test_estimate_uses_token_heuristic_without_history(tmp_path: Path) -> None:
    config, run_id, chunk = _prepare(tmp_path, [BASELINE])
    item = _item("q-new", "Neu?", "factual")
    _write_retrieval(config, run_id, [BASELINE], [item], chunk.chunk_id)
    estimate = estimate_cost(
        config, [item], run_id, [_variant(BASELINE, 5, baseline=True)]
    )
    system, prompt = generation_prompt(config, item, [chunk])
    judge_system, judge_user = judge_prompt(config, item, "", [chunk])
    price_in = config.pricing[config.llm.generator.model]
    price_judge = config.pricing[config.llm.judge.model]
    expected_generation = token_heuristic_usd(
        system + prompt, config.generation.max_tokens, price_in
    )
    expected_judge = token_heuristic_usd(
        judge_system + judge_user, config.judge.max_tokens, price_judge
    )
    generation, judge = estimate.stages
    assert generation.uncached == 1
    assert judge.uncached == 1
    assert generation.estimated_usd == pytest.approx(expected_generation)
    assert judge.estimated_usd == pytest.approx(expected_judge)


def test_resume_skips_current_judgements(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config, run_id, chunk = _prepare(tmp_path, [BASELINE])
    text_calls = _install_text(monkeypatch)
    judge_calls = _install_judge(monkeypatch, score=1)
    done = _item("q-done", "Fertig?", "factual")
    pending = _item("q-old", "Alt?", "factual")
    items = [done, pending]
    _write_retrieval(config, run_id, [BASELINE], items, chunk.chunk_id)
    _store_answer(config, run_id, BASELINE, done, "fertig", refused=False)
    _store_judgement(
        config,
        run_id,
        BASELINE,
        done.question_id,
        score=1,
        config_hash=judge_config_hash(config),
    )
    _store_answer(config, run_id, BASELINE, pending, "alte Antwort", refused=False)
    _store_judgement(
        config, run_id, BASELINE, pending.question_id, score=0, config_hash=None
    )
    report = run_selected_variants(
        config,
        items,
        run_id,
        [_variant(BASELINE, 5, baseline=True)],
        console=_console(),
        sleep=_no_sleep,
    )
    assert text_calls == []
    assert len(judge_calls) == 1
    stored = {
        row.question_id: row
        for row in read_generation_results(config.paths.results_db, run_id, BASELINE)
    }
    assert stored["q-done"].answer == "fertig"
    assert stored["q-done"].judge_config_hash == judge_config_hash(config)
    assert stored["q-old"].answer == "alte Antwort"
    assert stored["q-old"].answer_correctness == 1
    assert stored["q-old"].judge_config_hash == judge_config_hash(config)
    assert report.billed_usd > 0


def test_failed_rejudge_does_not_stamp_old_scores(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config, run_id, chunk = _prepare(tmp_path, [BASELINE])
    item = _item("q-old", "Alt?", "factual")
    _write_retrieval(config, run_id, [BASELINE], [item], chunk.chunk_id)
    _store_answer(config, run_id, BASELINE, item, "alte Antwort", refused=False)
    _store_judgement(
        config,
        run_id,
        BASELINE,
        item.question_id,
        score=0,
        config_hash=None,
    )

    def fail(**_kwargs: object) -> tuple[JudgeScores, int, int]:
        raise ValueError("boom")

    monkeypatch.setattr("rag_eval.cache._call_anthropic", fail)
    with pytest.raises(ValueError, match="boom"):
        run_selected_variants(
            config,
            [item],
            run_id,
            [_variant(BASELINE, 5, baseline=True)],
            console=_console(),
            sleep=_no_sleep,
        )
    stored = read_generation_results(config.paths.results_db, run_id, BASELINE)[0]
    assert stored.answer_correctness == 0
    assert stored.judge_config_hash is None


def test_correct_refusal_is_stamped_without_calling_the_judge(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config, run_id, chunk = _prepare(tmp_path, [BASELINE])
    judge_calls = _install_judge(monkeypatch, score=0)
    item = _item("q-refuse", "Was fehlt?", "unanswerable")
    _write_retrieval(config, run_id, [BASELINE], [item], chunk.chunk_id)
    _store_answer(config, run_id, BASELINE, item, "nicht im Kontext", refused=True)
    run_selected_variants(
        config,
        [item],
        run_id,
        [_variant(BASELINE, 5, baseline=True)],
        console=_console(),
        sleep=_no_sleep,
    )
    assert judge_calls == []
    stored = read_generation_results(config.paths.results_db, run_id, BASELINE)[0]
    assert stored.answer_correctness == 1
    assert stored.judge_config_hash == judge_config_hash(config)
    assert stored.judge_tokens_in == 0


def test_legacy_retrieval_run_is_reused_when_settings_match(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _config(tmp_path)
    item = _item("q001", "Eine Frage?", "factual")
    run_id = start_run(config.paths.results_db, "legacy-full-hash", "retrieval")
    _write_retrieval(
        config,
        run_id,
        [variant.variant_id for variant in config.variants],
        [item],
        "c1",
    )

    def fail(
        experiment: ExperimentConfig, console: Console
    ) -> tuple[str, list[object]]:
        del experiment, console
        raise AssertionError("retrieval should be reused")

    monkeypatch.setattr("rag_eval.runner.run_retrieval", fail)
    resolved, fresh = resolve_retrieval_run(
        config,
        [item],
        ROOT / "configs" / "experiment.yaml",
        _console(),
    )
    assert resolved == run_id
    assert fresh is False
    stored = latest_run(config.paths.results_db)
    assert stored.config_hash == retrieval_config_hash(config)


def test_retrieval_reruns_when_the_stored_commit_cannot_be_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _config(tmp_path)
    item = _item("q001", "Eine Frage?", "factual")
    run_id = start_run(config.paths.results_db, "legacy-full-hash", "retrieval")
    _write_retrieval(
        config,
        run_id,
        [variant.variant_id for variant in config.variants],
        [item],
        "c1",
    )
    with sqlite3.connect(config.paths.results_db) as connection:
        connection.execute(
            "UPDATE runs SET git_commit = ? WHERE run_id = ?",
            ("deadbeef", run_id),
        )
    calls: list[str] = []

    def fresh(
        experiment: ExperimentConfig, console: Console
    ) -> tuple[str, list[object]]:
        del console
        calls.append(experiment.paths.results_db.name)
        return "new-run", []

    monkeypatch.setattr("rag_eval.runner.run_retrieval", fresh)
    resolved, ran = resolve_retrieval_run(
        config,
        [item],
        ROOT / "configs" / "experiment.yaml",
        _console(),
    )
    assert calls == ["results.db"]
    assert resolved == "new-run"
    assert ran is True


@pytest.mark.parametrize(
    "error",
    [
        "rate_limit",
        "status-500",
        "status-502",
        "status-503",
        "status-529",
        "connection",
        "timeout",
    ],
)
def test_backoff_retries_transient_errors(error: str) -> None:
    calls = {"n": 0}
    delays: list[float] = []

    def fn() -> str:
        calls["n"] += 1
        if calls["n"] == 1:
            raise _api_error(error)
        return "ok"

    result = asyncio.run(
        call_with_backoff(fn, max_retries=5, base_seconds=1, sleep=_record(delays))
    )
    assert result == "ok"
    assert calls["n"] == 2
    assert delays == [1]


def test_backoff_retries_then_fails() -> None:
    calls = {"n": 0}
    delays: list[float] = []

    def fn() -> str:
        calls["n"] += 1
        raise _api_error("status-503")

    with pytest.raises(APIStatusError):
        asyncio.run(
            call_with_backoff(fn, max_retries=5, base_seconds=1, sleep=_record(delays))
        )
    assert calls["n"] == 6
    assert delays == [1, 2, 4, 8, 16]


def test_backoff_does_not_retry_other_errors() -> None:
    calls = {"n": 0}

    def fn() -> str:
        calls["n"] += 1
        raise ValueError("nope")

    with pytest.raises(ValueError, match="nope"):
        asyncio.run(
            call_with_backoff(fn, max_retries=5, base_seconds=1, sleep=_no_sleep)
        )
    assert calls["n"] == 1


def _prepare(
    tmp_path: Path, variant_ids: list[str]
) -> tuple[ExperimentConfig, str, Chunk]:
    del variant_ids
    config = _config(tmp_path)
    chunk = Chunk(
        index_id="fixed_512",
        chunk_id="chunk-1",
        doc="doc.txt",
        start_char=0,
        end_char=4,
        text="text",
    )
    write_chunks(config.paths.results_db, chunk.index_id, [chunk])
    run_id = start_run(
        config.paths.results_db,
        retrieval_config_hash(config),
        "retrieval",
    )
    return config, run_id, chunk


def _config(tmp_path: Path) -> ExperimentConfig:
    config = load_config(ROOT / "configs" / "experiment.yaml")
    paths = config.paths.model_copy(
        update={
            "results_db": tmp_path / "results.db",
            "cache_dir": tmp_path / "cache",
        }
    )
    return config.model_copy(update={"paths": paths})


def _write_retrieval(
    config: ExperimentConfig,
    run_id: str,
    variant_ids: list[str],
    items: list[TestItem],
    chunk_id: str,
) -> None:
    rows = [
        RetrievalResult(
            variant_id=variant_id,
            question_id=item.question_id,
            retrieved_chunk_ids=[chunk_id],
            scores=[0.4],
            hit=None if item.question_type == "unanswerable" else True,
            rank_of_hit=None if item.question_type == "unanswerable" else 1,
            evidence_recall=None,
            latency_ms=3,
            retrieval_latency_ms=2,
            rerank_latency_ms=1,
            context_chars=len("text"),
        )
        for variant_id in variant_ids
        for item in items
    ]
    write_retrieval_results(config.paths.results_db, run_id, rows)


def _store_answer(
    config: ExperimentConfig,
    run_id: str,
    variant_id: str,
    item: TestItem,
    answer: str,
    *,
    refused: bool,
    cost_usd: float = 0.01,
) -> None:
    write_generation_results(
        config.paths.results_db,
        [
            GenerationResult(
                run_id=run_id,
                variant_id=variant_id,
                question_id=item.question_id,
                answer=answer,
                refused=refused,
                tokens_in=100,
                tokens_out=20,
                cost_usd=cost_usd,
                billed_usd=cost_usd,
                latency_ms=15,
                cached=False,
            )
        ],
    )


def _store_judgement(
    config: ExperimentConfig,
    run_id: str,
    variant_id: str,
    question_id: str,
    *,
    score: int,
    config_hash: str | None,
    judge_cost_usd: float = 0.01,
    judge_tokens_in: int = 30,
) -> None:
    from rag_eval.judge import JudgeResult

    write_judge_results(
        config.paths.results_db,
        [
            JudgeResult(
                run_id=run_id,
                variant_id=variant_id,
                question_id=question_id,
                faithfulness=score,  # type: ignore[arg-type]
                answer_relevance=score,  # type: ignore[arg-type]
                context_recall=score,  # type: ignore[arg-type]
                answer_correctness=score,  # type: ignore[arg-type]
                judge_reasoning="alt",
                judge_tokens_in=judge_tokens_in,
                judge_tokens_out=10,
                judge_cost_usd=judge_cost_usd,
                judge_billed_usd=judge_cost_usd,
                judge_latency_ms=20,
                judge_cached=False,
            )
        ],
        judge_config_hash=config_hash or "pending",
    )
    if config_hash is None:
        with sqlite3.connect(config.paths.results_db) as connection:
            connection.execute(
                """
                UPDATE generation_results
                SET judge_config_hash = NULL
                WHERE run_id = ? AND variant_id = ? AND question_id = ?
                """,
                (run_id, variant_id, question_id),
            )


def _item(question_id: str, question: str, question_type: QuestionType) -> TestItem:
    spans = [] if question_type == "unanswerable" else [EvidenceSpan(start=0, end=4)]
    ground_truth = "nicht im Kontext" if question_type == "unanswerable" else "ja"
    return TestItem(
        question_id=question_id,
        question=question,
        ground_truth_answer=ground_truth,
        source_doc="doc.txt",
        source_passage="text",
        passage_start=0,
        passage_end=4,
        question_type=question_type,
        evidence_spans=spans,
    )


def _variant(variant_id: str, top_k: int, *, baseline: bool = False):
    from rag_eval.config import Variant

    return Variant(
        variant_id=variant_id,
        chunking="fixed_512",
        embedding="minilm",
        top_k=top_k,
        reranker=False,
        is_baseline=baseline,
    )


def _summary(
    variant_id: str, top_k: int, hit_rate: float, *, baseline: bool = False
) -> VariantSummary:
    return VariantSummary(
        variant_id=variant_id,
        top_k=top_k,
        is_baseline=baseline,
        hit_rate=hit_rate,
        mrr=hit_rate / 2,
        evidence_recall=0,
        mean_latency_ms=1,
        mean_context_chars=10,
    )


def _scores(score: int) -> JudgeScores:
    judgement = MetricJudgement(reasoning="because", score=score)  # type: ignore[arg-type]
    return JudgeScores(
        faithfulness=judgement,
        answer_relevance=judgement,
        context_recall=judgement,
        answer_correctness=judgement,
    )


def _install_text(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    calls: list[str] = []

    def fake_call(
        *,
        model: str,
        system: str,
        prompt: str,
        temperature: float,
        max_tokens: int,
    ) -> tuple[str, int, int]:
        del model, system, prompt, temperature, max_tokens
        calls.append("text")
        return "Die Module stehen zwei Meter hoch.", 100, 20

    monkeypatch.setattr("rag_eval.cache._call_anthropic_text", fake_call)
    return calls


def _install_judge(monkeypatch: pytest.MonkeyPatch, *, score: int) -> list[str]:
    calls: list[str] = []

    def fake_call(
        *,
        model: str,
        system: str,
        prompt: str,
        temperature: float,
        max_tokens: int,
        output_type: type[JudgeScores],
        thinking: str,
    ) -> tuple[JudgeScores, int, int]:
        del model, system, prompt, temperature, max_tokens, thinking
        calls.append("judge")
        return output_type.model_validate(_scores(score).model_dump()), 100, 40

    monkeypatch.setattr("rag_eval.cache._call_anthropic", fake_call)
    return calls


def _console() -> Console:
    return Console(file=io.StringIO(), width=120)


async def _no_sleep(_seconds: float) -> None:
    return None


def test_summary_fits_a_narrow_terminal() -> None:
    report = RunReport(
        run_id="run",
        variants=[
            VariantRunSummary(
                variant_id="recursive_800__bge-m3__k10__rerank",
                is_baseline=False,
                hit_rate=1.0,
                mrr=0.923,
                faithfulness=0.99,
                relevance=1.0,
                recall=1.0,
                correctness=1.0,
                refusal_rate=0.02,
                mean_context_chars=2400,
                mean_latency_ms=180.5,
                true_cost_per_question=0.012345,
            ),
            VariantRunSummary(
                variant_id="fixed_512__minilm__k5__off",
                is_baseline=True,
                hit_rate=0.622,
                mrr=0.533,
                faithfulness=0.98,
                relevance=0.66,
                recall=0.67,
                correctness=0.64,
                refusal_rate=0.1,
                mean_context_chars=1800,
                mean_latency_ms=90.0,
                true_cost_per_question=0.010000,
            ),
        ],
        billed_usd=1.5,
        true_cost_usd=1.5,
    )
    buffer = io.StringIO()
    render_summary(report, Console(file=buffer, width=80, force_terminal=False))
    text = buffer.getvalue()
    assert "recursive_800__bge-m3__k10__rerank" in text
    assert "fixed_512__minilm__k5__off" in text
    assert "faith 0.990" in text
    assert "$/q 0.012345" in text
    assert "Billed this run $1.500000" in text
    assert all(len(line) <= 80 for line in text.splitlines())


def _record(delays: list[float]):
    async def sleep(seconds: float) -> None:
        delays.append(seconds)

    return sleep


def _api_error(kind: str) -> Exception:
    request = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
    if kind == "connection":
        return APIConnectionError(message="connection", request=request)
    if kind == "timeout":
        return APITimeoutError(request)
    status = 429 if kind == "rate_limit" else int(kind.split("-")[1])
    response = httpx.Response(status, request=request)
    if status == 429:
        return RateLimitError("rate limit", response=response, body=None)
    return APIStatusError("unavailable", response=response, body=None)
