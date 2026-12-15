"""Tests for cached LLM completions."""

from pathlib import Path

import pytest
from diskcache import Cache
from pydantic import BaseModel, ConfigDict

from rag_eval.cache import complete_structured


class Toy(BaseModel):
    """Minimal structured output used to exercise the cache."""

    model_config = ConfigDict(extra="forbid")

    answer: str


def test_complete_structured_calls_the_client_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = {"n": 0}

    def fake_call(
        *,
        model: str,
        system: str,
        prompt: str,
        temperature: float,
        max_tokens: int,
        output_type: type[BaseModel],
        thinking: str,
    ) -> tuple[Toy, int, int]:
        del model, system, prompt, temperature, max_tokens, thinking
        calls["n"] += 1
        return output_type(answer="ok"), 8, 3

    monkeypatch.setattr("rag_eval.cache._call_anthropic", fake_call)
    kwargs = {
        "model": "demo",
        "system": "system",
        "prompt": "prompt",
        "temperature": 0.0,
        "max_tokens": 16,
        "output_type": Toy,
        "cache_dir": tmp_path,
    }
    first = complete_structured(**kwargs)
    second = complete_structured(**kwargs)
    assert first.output.answer == "ok"
    assert first.cached is False
    assert first.tokens_in == 8
    assert first.tokens_out == 3
    assert second.output.answer == "ok"
    assert second.cached is True
    assert second.tokens_in == 8
    assert second.tokens_out == 3
    assert second.latency_ms == pytest.approx(first.latency_ms)
    assert calls["n"] == 1
    kwargs["prompt"] = "other"
    third = complete_structured(**kwargs)
    assert third.output.answer == "ok"
    assert third.cached is False
    assert calls["n"] == 2
    kwargs["repetition"] = 0
    repeated = complete_structured(**kwargs)
    assert repeated.cached is False
    assert calls["n"] == 3
    assert complete_structured(**kwargs).cached is True
    assert calls["n"] == 3


def test_failed_completion_is_not_cached(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = {"n": 0}

    def fake_call(
        *,
        model: str,
        system: str,
        prompt: str,
        temperature: float,
        max_tokens: int,
        output_type: type[BaseModel],
        thinking: str,
    ) -> Toy:
        del model, system, prompt, temperature, max_tokens, output_type, thinking
        calls["n"] += 1
        message = "model returned no structured output"
        raise ValueError(message)

    monkeypatch.setattr("rag_eval.cache._call_anthropic", fake_call)
    kwargs = {
        "model": "demo",
        "system": "system",
        "prompt": "prompt",
        "temperature": 0.0,
        "max_tokens": 16,
        "output_type": Toy,
        "cache_dir": tmp_path,
    }
    with pytest.raises(ValueError, match="structured output"):
        complete_structured(**kwargs)
    with pytest.raises(ValueError, match="structured output"):
        complete_structured(**kwargs)
    assert calls["n"] == 2


def test_legacy_structured_payload_is_a_hit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = {"n": 0}

    def fake_call(
        *,
        model: str,
        system: str,
        prompt: str,
        temperature: float,
        max_tokens: int,
        output_type: type[BaseModel],
        thinking: str,
    ) -> tuple[Toy, int, int]:
        del model, system, prompt, temperature, max_tokens, thinking
        calls["n"] += 1
        return output_type(answer="ok"), 8, 3

    monkeypatch.setattr("rag_eval.cache._call_anthropic", fake_call)
    kwargs = {
        "model": "demo",
        "system": "system",
        "prompt": "prompt",
        "temperature": 0.0,
        "max_tokens": 16,
        "output_type": Toy,
        "cache_dir": tmp_path,
    }
    complete_structured(**kwargs)
    with Cache(tmp_path) as cache:
        key = next(iter(cache))
        cache.set(key, Toy(answer="legacy").model_dump_json())
    loaded = complete_structured(**kwargs)
    assert calls["n"] == 1
    assert loaded.cached is True
    assert loaded.output.answer == "legacy"
    assert loaded.tokens_in == 0
    assert loaded.tokens_out == 0
    assert loaded.latency_ms == 0
