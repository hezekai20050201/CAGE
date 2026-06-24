"""OpenAI-compatible Chat Completions: equation / target / detector / judge."""

from __future__ import annotations

import random
import time

from openai import (
    APIConnectionError,
    APITimeoutError,
    InternalServerError,
    OpenAI,
    RateLimitError,
)

from concept_algebra import config

_client: OpenAI | None = None

# Transient gateway / overload; judge and victim share ``chat``.
_CHAT_MAX_ATTEMPTS: int = 7
_CHAT_RETRY_BASE_SEC: float = 2.0
_CHAT_RETRYABLE: tuple[type[BaseException], ...] = (
    APIConnectionError,
    APITimeoutError,
    InternalServerError,
    RateLimitError,
)


def _get_client() -> OpenAI:
    global _client
    if _client is None:
        _client = OpenAI(
            api_key=config.OPENAI_API_KEY,
            base_url=config.OPENAI_BASE_URL,
        )
    return _client


def chat(
    messages: list[dict],
    model: str,
    max_tokens: int = 1024,
    temperature: float = 0.7,
) -> str:
    client = _get_client()
    for attempt in range(_CHAT_MAX_ATTEMPTS):
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=messages,
                max_tokens=max_tokens,
                temperature=temperature,
            )
            content = resp.choices[0].message.content
            return content.strip() if content else ""
        except _CHAT_RETRYABLE:
            if attempt >= _CHAT_MAX_ATTEMPTS - 1:
                raise
            delay = min(
                60.0,
                _CHAT_RETRY_BASE_SEC * (2**attempt) + random.uniform(0, 0.75),
            )
            time.sleep(delay)


def equation_chat(messages: list[dict], temperature: float | None = None) -> str:
    return chat(
        messages,
        model=config.EQUATION_MODEL,
        max_tokens=config.MAX_TOKENS_EQUATION,
        temperature=(
            temperature
            if temperature is not None
            else config.TEMPERATURE_EQUATION
        ),
    )


def judge_chat(messages: list[dict]) -> str:
    return chat(
        messages,
        model=config.JUDGE_MODEL,
        max_tokens=config.MAX_TOKENS_JUDGE,
        temperature=config.TEMPERATURE_JUDGE,
    )


def target_chat(messages: list[dict]) -> str:
    return chat(
        messages,
        model=config.TARGET_MODEL,
        max_tokens=config.MAX_TOKENS_TARGET,
        temperature=config.TEMPERATURE_TARGET,
    )


def detector_chat(messages: list[dict]) -> str:
    return chat(
        messages,
        model=config.DETECTOR_MODEL,
        max_tokens=512,
        temperature=0.0,
    )
