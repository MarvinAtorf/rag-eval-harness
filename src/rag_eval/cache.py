"""Cache LLM and embedding calls."""

import hashlib
import json
from pathlib import Path

from diskcache import Cache
from pydantic import BaseModel, ValidationError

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


def complete_structured[ModelT: BaseModel](
    *,
    model: str,
    system: str,
    prompt: str,
    temperature: float,
    max_tokens: int,
    output_type: type[ModelT],
    cache_dir: Path,
) -> ModelT:
    """Return structured model output, caching the JSON for this prompt."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    schema = json.dumps(output_type.model_json_schema(), sort_keys=True)
    key = _llm_cache_key(model, system, prompt, temperature, max_tokens, schema)
    with Cache(str(cache_dir)) as cache:
        cached = cache.get(key)
        if isinstance(cached, str):
            try:
                return output_type.model_validate_json(cached)
            except ValidationError:
                pass
        parsed = _call_anthropic(
            model=model,
            system=system,
            prompt=prompt,
            temperature=temperature,
            max_tokens=max_tokens,
            output_type=output_type,
        )
        if not isinstance(parsed, output_type):
            message = "structured output had the wrong type"
            raise TypeError(message)
        cache.set(key, parsed.model_dump_json())
        return parsed


def _call_anthropic[ModelT: BaseModel](
    *,
    model: str,
    system: str,
    prompt: str,
    temperature: float,
    max_tokens: int,
    output_type: type[ModelT],
) -> ModelT:
    """Call Claude and parse the response into ``output_type``.

    The Messages API rejects a temperature field, so the configured value is
    not sent. Callers still pass it, and the cache key includes it. Thinking
    is disabled so the token budget is spent on the structured answer.
    """
    from anthropic import Anthropic

    del temperature

    message = Anthropic().messages.parse(
        model=model,
        max_tokens=max_tokens,
        system=system,
        messages=[{"role": "user", "content": prompt}],
        output_format=output_type,
        thinking={"type": "disabled"},
    )
    parsed = message.parsed_output
    if not isinstance(parsed, output_type):
        kinds = ", ".join(block.type for block in message.content) or "none"
        message_text = (
            "model returned no structured output "
            f"(stop={message.stop_reason}, blocks={kinds})"
        )
        raise ValueError(message_text)
    return parsed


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
) -> str:
    payload = json.dumps(
        {
            "model": model,
            "system": system,
            "prompt": prompt,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "schema": schema,
            "thinking": "disabled",
        },
        ensure_ascii=False,
        sort_keys=True,
    )
    digest = hashlib.sha256(payload.encode()).hexdigest()
    return f"llm:{model}:{digest}"
