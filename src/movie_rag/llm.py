"""LLM helpers for grounded JSON answers."""

from __future__ import annotations

import json
import os
from typing import Protocol

from langchain_core.messages import HumanMessage, SystemMessage

from movie_rag.models import MovieRAGAnswer


SYSTEM_PROMPT = """You are a movie plot question-answering assistant.

Answer the user's question using only the provided context.

If the answer cannot be found in the context, say:
"The context is insufficient."

Do not use outside knowledge and do not guess.

Return the result as JSON with:
- answer
- reasoning
"""


class ChatModelLike(Protocol):
    """Minimal protocol for chat models used by this project."""

    def invoke(self, messages): ...


class FallbackMovieLLM:
    """Deterministic fallback used when no API key is configured."""

    def invoke(self, messages):
        user_text = (
            messages[-1].content if hasattr(messages[-1], "content") else str(messages[-1])
        )
        context_block = user_text.split("CONTEXTS:", 1)[-1].split("QUESTION:", 1)[0]
        contexts = [
            section.strip()[:700]
            for section in context_block.split("---")
            if section.strip()
        ]
        if not contexts:
            contexts = ["No retrieved context was available."]
        payload = {
            "answer": (
                "I found potentially relevant movie plot context, but no external "
                "LLM key is configured. Review the retrieved snippets below."
            ),
            "contexts": contexts,
            "reasoning": (
                "Fallback mode returns the retrieved snippets instead of "
                "performing model-based synthesis."
            ),
        }

        class Response:
            content = json.dumps(payload, ensure_ascii=False)

        return Response()


def get_chat_model(provider: str, model: str, temperature: float = 0.0) -> ChatModelLike:
    """Create a chat model. Falls back to deterministic local behavior."""

    provider = provider.lower()
    if provider == "fallback":
        return FallbackMovieLLM()

    if provider == "openrouter":
        api_key = os.getenv("OPENROUTER_API_KEY")
        if not api_key:
            raise ValueError("OPENROUTER_API_KEY is required for provider=openrouter.")
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            model=model,
            temperature=temperature,
            openai_api_key=api_key,
            openai_api_base="https://openrouter.ai/api/v1",
        )

    if provider == "openai":
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("OPENAI_API_KEY is required for provider=openai.")
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(model=model, temperature=temperature, openai_api_key=api_key)

    raise ValueError(f"Unsupported LLM provider: {provider}")


def generate_json_answer(
    llm: ChatModelLike,
    question: str,
    contexts: list[str],
) -> MovieRAGAnswer:
    """Generate and validate a structured JSON answer."""

    context = "\n\n---\n\n".join(contexts)
    prompt = (
        "Context:\n"
        f"{context}\n\n"
        "Question:\n"
        f"{question}"
    )
    response = llm.invoke([SystemMessage(content=SYSTEM_PROMPT), HumanMessage(content=prompt)])
    raw = getattr(response, "content", str(response))

    try:
        parsed_payload = json.loads(raw)
    except Exception:
        start = raw.find("{")
        end = raw.rfind("}")
        if start == -1 or end == -1 or end <= start:
            raise ValueError(f"LLM did not return JSON: {raw}") from None
        parsed_payload = json.loads(raw[start : end + 1])

    return MovieRAGAnswer(
        answer=parsed_payload.get("answer", "The context is insufficient."),
        contexts=contexts,
        reasoning=parsed_payload.get(
            "reasoning",
            "The response was generated from the retrieved movie plot context.",
        ),
    )
