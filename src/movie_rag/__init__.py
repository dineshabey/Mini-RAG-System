"""Mini RAG system for movie plot question answering."""

from __future__ import annotations

__all__ = ["MovieRAGPipeline"]


def __getattr__(name: str):
    """Lazy package exports so lightweight modules do not import RAG deps."""

    if name == "MovieRAGPipeline":
        from movie_rag.pipeline import MovieRAGPipeline

        return MovieRAGPipeline
    raise AttributeError(name)
