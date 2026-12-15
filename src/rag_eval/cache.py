"""Cache LLM and embedding calls."""

import hashlib
import json
import time
from pathlib import Path
from typing import Any, Literal

from diskcache import Cache
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from rag_eval.embeddings import encode


def embed_texts(
    model_name: str,
    texts: list[str],
    cache_dir: Path,
    *,
    normalize: bool,
    batch_size: int,
    device: str,
) -> list[list[float]]:
    """Return embeddings, reading and writing ``cache_dir`` around model calls.

    The caller applies any query or passage prefix before this call. The cache
    key includes that exact string and whether the vectors were normalized.
    """
    if not texts:
        return []
    cache_dir.mkdir(parents=True, exist_ok=True)
    found: dict[int, list[float]] = {}
    missing_texts: list[str] = []
    missing_indexes: list[int] = []
    with Cache(str(cache_dir)) as cache:
        for index, text in enumerate(texts):
            cached = cache.get(_cache_key(model_name, text, normalize))
            if isinstance(cached, list):
                found[index] = cached
            else:
                missing_texts.append(text)
                missing_indexes.append(index)
        if missing_texts:
            encoded = encode(
                model_name,
                missing_texts,
                normalize=normalize,
                batch_size=batch_size,
                device=device,
            )
            for index, vector, text in zip(
                missing_indexes, encoded, missing_texts, strict=True
            ):
                cache.set(_cache_key(model_name, text, normalize), vector)
                found[index] = vector
    return [found[index] for index in range(len(texts))]


class StructuredCompletion[ModelT: BaseModel](BaseModel):
    """One structured completion, from the API or from the cache."""

    model_config = ConfigDict(extra="forbid")

    output: ModelT
    tokens_in: int = Field(ge=0)
    tokens_out: int = Field(ge=0)
    latency_ms: float = Field(ge=0)
    cached: bool


class _CachedStructured(BaseModel):
    """Payload stored for a structured completion."""

    model_config = ConfigDict(extra="forbid")

    output: dict[str, Any]
    tokens_in: int = Field(ge=0)
    tokens_out: int = Field(ge=0)
    latency_ms: float = Field(ge=0)


def complete_structured[ModelT: BaseModel](
    *,
    model: str,
    system: str,
    prompt: str,
    temperature: float,
    max_tokens: int,
    output_type: type[ModelT],
    cache_dir: Path,
    repetition: int | None = None,
    thinking: Literal["disabled", "between_tools"] = "disabled",
) -> StructuredCompletion[ModelT]:
    """Return structured model output, caching JSON, tokens, and latency.

    A hit returns the stored token counts and the original latency. ``cached``
    is true, and the client is not called. ``repetition`` joins the cache key
    when it is set, so repeated samples of one prompt stay distinct. A legacy
    entry that stores only the model JSON is still a hit, with zero tokens and
    zero latency.
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    hit = lookup_structured(
        model=model,
        system=system,
        prompt=prompt,
        temperature=temperature,
        max_tokens=max_tokens,
        output_type=output_type,
        cache_dir=cache_dir,
        repetition=repetition,
        thinking=thinking,
    )
    if hit is not None:
        return hit
    schema = json.dumps(output_type.model_json_schema(), sort_keys=True)
    key = _llm_cache_key(
        model,
        system,
        prompt,
        temperature,
        max_tokens,
        schema,
        repetition,
        thinking,
    )
    with Cache(str(cache_dir)) as cache:
        started = time.perf_counter()
        parsed, tokens_in, tokens_out = _call_anthropic(
            model=model,
            system=system,
            prompt=prompt,
            temperature=temperature,
            max_tokens=max_tokens,
            output_type=output_type,
            thinking=thinking,
        )
        latency_ms = (time.perf_counter() - started) * 1000
        if not isinstance(parsed, output_type):
            message = "structured output had the wrong type"
            raise TypeError(message)
        payload = _CachedStructured(
            output=parsed.model_dump(mode="json"),
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            latency_ms=latency_ms,
        )
        cache.set(key, payload.model_dump_json())
        return StructuredCompletion(
            output=parsed,
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            latency_ms=latency_ms,
            cached=False,
        )


def lookup_structured[ModelT: BaseModel](
    *,
    model: str,
    system: str,
    prompt: str,
    temperature: float,
    max_tokens: int,
    output_type: type[ModelT],
    cache_dir: Path,
    repetition: int | None = None,
    thinking: Literal["disabled", "between_tools"] = "disabled",
) -> StructuredCompletion[ModelT] | None:
    """Return a cached structured completion, or ``None`` when it is missing.

    The client is not called.
    """
    if not cache_dir.exists():
        return None
    schema = json.dumps(output_type.model_json_schema(), sort_keys=True)
    key = _llm_cache_key(
        model,
        system,
        prompt,
        temperature,
        max_tokens,
        schema,
        repetition,
        thinking,
    )
    with Cache(str(cache_dir)) as cache:
        cached = cache.get(key)
    if not isinstance(cached, str):
        return None
    return _structured_hit(cached, output_type)


def _structured_hit[ModelT: BaseModel](
    cached: str,
    output_type: type[ModelT],
) -> StructuredCompletion[ModelT] | None:
    """Read a stored completion, including a legacy model-only payload."""
    try:
        envelope = _CachedStructured.model_validate_json(cached)
    except ValidationError:
        envelope = None
    if envelope is not None:
        try:
            output = output_type.model_validate(envelope.output)
        except ValidationError:
            return None
        return StructuredCompletion(
            output=output,
            tokens_in=envelope.tokens_in,
            tokens_out=envelope.tokens_out,
            latency_ms=envelope.latency_ms,
            cached=True,
        )
    try:
        output = output_type.model_validate_json(cached)
    except ValidationError:
        return None
    return StructuredCompletion(
        output=output,
        tokens_in=0,
        tokens_out=0,
        latency_ms=0.0,
        cached=True,
    )


class TextCompletion(BaseModel):
    """One plain-text completion, from the API or from the cache."""

    model_config = ConfigDict(extra="forbid")

    text: str
    tokens_in: int = Field(ge=0)
    tokens_out: int = Field(ge=0)
    latency_ms: float = Field(ge=0)
    cached: bool


class _CachedText(BaseModel):
    """Payload stored for a plain-text completion."""

    model_config = ConfigDict(extra="forbid")

    text: str
    tokens_in: int = Field(ge=0)
    tokens_out: int = Field(ge=0)
    latency_ms: float = Field(ge=0)


def lookup_text(
    *,
    model: str,
    system: str,
    prompt: str,
    temperature: float,
    max_tokens: int,
    cache_dir: Path,
) -> TextCompletion | None:
    """Return a cached text completion, or ``None`` when it is missing.

    The client is not called.
    """
    if not cache_dir.exists():
        return None
    key = _text_cache_key(model, system, prompt, temperature, max_tokens)
    with Cache(str(cache_dir)) as cache:
        cached = cache.get(key)
    if not isinstance(cached, str):
        return None
    try:
        payload = _CachedText.model_validate_json(cached)
    except ValidationError:
        return None
    return TextCompletion(
        text=payload.text,
        tokens_in=payload.tokens_in,
        tokens_out=payload.tokens_out,
        latency_ms=payload.latency_ms,
        cached=True,
    )


def complete_text(
    *,
    model: str,
    system: str,
    prompt: str,
    temperature: float,
    max_tokens: int,
    cache_dir: Path,
) -> TextCompletion:
    """Return a plain-text completion, caching text, tokens, and latency.

    A hit returns the stored token counts and the original latency. ``cached``
    is true, and the client is not called.
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    hit = lookup_text(
        model=model,
        system=system,
        prompt=prompt,
        temperature=temperature,
        max_tokens=max_tokens,
        cache_dir=cache_dir,
    )
    if hit is not None:
        return hit
    key = _text_cache_key(model, system, prompt, temperature, max_tokens)
    with Cache(str(cache_dir)) as cache:
        started = time.perf_counter()
        text, tokens_in, tokens_out = _call_anthropic_text(
            model=model,
            system=system,
            prompt=prompt,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        latency_ms = (time.perf_counter() - started) * 1000
        payload = _CachedText(
            text=text,
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            latency_ms=latency_ms,
        )
        cache.set(key, payload.model_dump_json())
        return TextCompletion(
            text=text,
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            latency_ms=latency_ms,
            cached=False,
        )


def _call_anthropic_text(
    *,
    model: str,
    system: str,
    prompt: str,
    temperature: float,
    max_tokens: int,
) -> tuple[str, int, int]:
    """Call Claude and return text plus input and output token counts.

    The Messages API rejects a temperature field, so the configured value is
    not sent. Callers still pass it, and the cache key includes it. Thinking
    is disabled so the token budget is spent on the answer.
    """
    from anthropic import Anthropic

    del temperature

    message = Anthropic().messages.create(
        model=model,
        max_tokens=max_tokens,
        system=system,
        messages=[{"role": "user", "content": prompt}],
        thinking={"type": "disabled"},
    )
    parts = [block.text for block in message.content if block.type == "text"]
    text = "".join(parts).strip()
    if not text:
        kinds = ", ".join(block.type for block in message.content) or "none"
        message_text = (
            f"model returned no text (stop={message.stop_reason}, blocks={kinds})"
        )
        raise ValueError(message_text)
    usage = message.usage
    return text, usage.input_tokens, usage.output_tokens


def _text_cache_key(
    model: str,
    system: str,
    prompt: str,
    temperature: float,
    max_tokens: int,
) -> str:
    payload = json.dumps(
        {
            "model": model,
            "system": system,
            "prompt": prompt,
            "temperature": temperature,
            "max_tokens": max_tokens,
        },
        ensure_ascii=False,
        sort_keys=True,
    )
    digest = hashlib.sha256(payload.encode()).hexdigest()
    return f"llm-text:{model}:{digest}"


def _call_anthropic[ModelT: BaseModel](
    *,
    model: str,
    system: str,
    prompt: str,
    temperature: float,
    max_tokens: int,
    output_type: type[ModelT],
    thinking: Literal["disabled", "between_tools"] = "disabled",
) -> tuple[ModelT, int, int]:
    """Call Claude and return the parsed output plus token counts.

    The Messages API rejects a temperature field, so the configured value is
    not sent. Callers still pass it, and the cache key includes it. ``thinking``
    is sent as the API requires: some models reject ``disabled`` and accept
    ``between_tools``, which spends the token budget on the structured answer.
    """
    from anthropic import Anthropic

    del temperature

    message = Anthropic().messages.parse(
        model=model,
        max_tokens=max_tokens,
        system=system,
        messages=[{"role": "user", "content": prompt}],
        output_format=output_type,
        thinking={"type": thinking},
    )
    parsed = message.parsed_output
    if not isinstance(parsed, output_type):
        kinds = ", ".join(block.type for block in message.content) or "none"
        message_text = (
            "model returned no structured output "
            f"(stop={message.stop_reason}, blocks={kinds})"
        )
        raise ValueError(message_text)
    usage = message.usage
    return parsed, usage.input_tokens, usage.output_tokens


def _cache_key(model_name: str, text: str, normalize: bool) -> str:
    digest = hashlib.sha256(text.encode()).hexdigest()
    flag = "norm" if normalize else "raw"
    return f"{model_name}:{flag}:{digest}"


def _llm_cache_key(
    model: str,
    system: str,
    prompt: str,
    temperature: float,
    max_tokens: int,
    schema: str,
    repetition: int | None = None,
    thinking: Literal["disabled", "between_tools"] = "disabled",
) -> str:
    payload_body: dict[str, object] = {
        "model": model,
        "system": system,
        "prompt": prompt,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "schema": schema,
        "thinking": thinking,
    }
    if repetition is not None:
        payload_body["repetition"] = repetition
    payload = json.dumps(
        payload_body,
        ensure_ascii=False,
        sort_keys=True,
    )
    digest = hashlib.sha256(payload.encode()).hexdigest()
    return f"llm:{model}:{digest}"
