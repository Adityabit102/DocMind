"""LLM provider factory with a graceful fallback chain.

Selection follows ``LLM_PROVIDER`` but degrades automatically: a provider that
needs an absent API key is skipped in favour of the next available one, ending at
local Ollama which needs no key. This keeps the app answerable in local-first mode.
"""

from __future__ import annotations

from langchain_core.language_models import BaseLanguageModel

from app.config import Settings, get_settings


def _build_openai(settings: Settings, streaming: bool) -> BaseLanguageModel:
    from langchain_openai import ChatOpenAI

    return ChatOpenAI(
        model=settings.llm_model,
        temperature=settings.llm_temperature,
        max_tokens=settings.llm_max_tokens,
        streaming=streaming,
        api_key=settings.openai_api_key,
    )


def _build_groq(settings: Settings, streaming: bool) -> BaseLanguageModel:
    """Groq via its OpenAI-compatible endpoint — fast, free-tier hosted Llama/etc."""
    from langchain_openai import ChatOpenAI

    return ChatOpenAI(
        model=settings.llm_model,
        temperature=settings.llm_temperature,
        max_tokens=settings.llm_max_tokens,
        streaming=streaming,
        api_key=settings.groq_api_key,
        base_url=settings.groq_base_url,
    )


def _build_anthropic(settings: Settings, streaming: bool) -> BaseLanguageModel:
    from langchain_anthropic import ChatAnthropic

    return ChatAnthropic(
        model=settings.llm_model,
        temperature=settings.llm_temperature,
        max_tokens=settings.llm_max_tokens,
        streaming=streaming,
        api_key=settings.anthropic_api_key,
    )


def _build_ollama(settings: Settings, streaming: bool) -> BaseLanguageModel:
    from langchain_ollama import ChatOllama

    return ChatOllama(
        model=settings.llm_model,
        temperature=settings.llm_temperature,
        base_url=settings.ollama_base_url,
    )


def _resolve_provider(settings: Settings) -> str:
    """Pick the first usable provider, honouring availability of API keys."""
    chain = [settings.llm_provider, "groq", "openai", "anthropic", "ollama"]
    for provider in chain:
        if provider == "groq" and settings.has_groq:
            return "groq"
        if provider == "openai" and settings.has_openai:
            return "openai"
        if provider == "anthropic" and settings.has_anthropic:
            return "anthropic"
        if provider == "ollama":
            return "ollama"
    return "ollama"


def build_llm(
    settings: Settings | None = None,
    streaming: bool = False,
    temperature: float | None = None,
) -> BaseLanguageModel:
    """Construct the effective chat LLM for the resolved provider.

    ``temperature`` overrides the configured value for this one model instance.
    """
    settings = settings or get_settings()
    if temperature is not None:
        settings = settings.model_copy(update={"llm_temperature": temperature})
    provider = _resolve_provider(settings)
    builder = {
        "groq": _build_groq,
        "openai": _build_openai,
        "anthropic": _build_anthropic,
    }.get(provider, _build_ollama)
    llm = builder(settings, streaming)
    fallbacks = [m.strip() for m in settings.llm_fallback_models.split(",") if m.strip()]
    if not fallbacks or provider not in ("groq", "openai"):
        return llm
    # When the main model is rate-limited, retry the same call on the next model.
    import openai

    backups = [
        builder(settings.model_copy(update={"llm_model": m}), streaming) for m in fallbacks
    ]
    return llm.with_fallbacks(backups, exceptions_to_handle=(openai.RateLimitError,))  # type: ignore[return-value]

