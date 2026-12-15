"""Tests for cached LLM completions."""

from pathlib import Path

import pytest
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
    ) -> Toy:
        del model, system, prompt, temperature, max_tokens
        calls["n"] += 1
        return output_type(answer="ok")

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
    assert complete_structured(**kwargs).answer == "ok"
    assert complete_structured(**kwargs).answer == "ok"
    assert calls["n"] == 1
    kwargs["prompt"] = "other"
    assert complete_structured(**kwargs).answer == "ok"
    assert calls["n"] == 2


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
    ) -> Toy:
        del model, system, prompt, temperature, max_tokens, output_type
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
