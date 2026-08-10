"""Embedding factory with a local default and OpenAI-compatible option."""

from __future__ import annotations

import os


def get_embeddings(model_name: str):
    """Return a LangChain-compatible embedding model."""

    if model_name.startswith("sentence-transformers/"):
        try:
            from langchain_huggingface import HuggingFaceEmbeddings
            import sentence_transformers  # noqa: F401
        except ImportError as exc:
            raise ImportError(
                "Local embeddings require sentence-transformers. Install project "
                "dependencies with `pip install -r requirements.txt` from rag_task, "
                "or set EMBEDDING_MODEL to an OpenAI embedding model "
                "and configure an API key."
            ) from exc

        return HuggingFaceEmbeddings(
            model_name=model_name,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )

    api_key = os.getenv("OPENAI_API_KEY") or os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        raise ValueError(
            "OpenAI-compatible embeddings require OPENAI_API_KEY or "
            "OPENROUTER_API_KEY. Use sentence-transformers/all-MiniLM-L6-v2 "
            "for local embeddings."
        )

    from langchain_openai import OpenAIEmbeddings

    kwargs = {"model": model_name, "openai_api_key": api_key}
    if os.getenv("OPENROUTER_API_KEY") and not os.getenv("OPENAI_API_KEY"):
        kwargs["openai_api_base"] = "https://openrouter.ai/api/v1"
    return OpenAIEmbeddings(**kwargs)
