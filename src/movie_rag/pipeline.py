"""End-to-end mini RAG pipeline for movie plots."""

from __future__ import annotations

from pathlib import Path

from movie_rag.chunking import chunk_movie_plots
from movie_rag.config import Settings, ensure_runtime_dirs
from movie_rag.data_loader import load_movie_plots
from movie_rag.embeddings import get_embeddings
from movie_rag.llm import generate_json_answer, get_chat_model
from movie_rag.models import MovieRAGAnswer
from movie_rag.vector_store import build_in_memory_vector_store


class MovieRAGPipeline:
    """Coordinates load, chunk, embed, retrieve, and answer generation."""

    def __init__(self, settings: Settings | None = None):
        self.settings = settings or Settings.from_env()
        ensure_runtime_dirs(self.settings)
        self.embeddings = get_embeddings(self.settings.embedding_model)
        self.llm = get_chat_model(
            provider=self.settings.llm_provider,
            model=self.settings.chat_model,
            temperature=self.settings.temperature,
        )
        self.vector_store = None
        self.movies = []
        self.chunks = []

    def ingest(self, csv_path: str | Path | None = None, reset: bool = True) -> int:
        """Load movie plots, chunk them, and build the vector store."""

        self.movies = load_movie_plots(
            csv_path or self.settings.data_path,
            sample_size=self.settings.sample_size,
            random_seed=self.settings.random_seed,
        )
        self.chunks = chunk_movie_plots(
            self.movies,
            chunk_words=self.settings.chunk_words,
            overlap_words=self.settings.chunk_overlap_words,
        )
        self.vector_store = build_in_memory_vector_store(
            chunks=self.chunks,
            embeddings=self.embeddings,
        )
        return len(self.chunks)

    def find_movie(self, title_query: str) -> list[str]:
        """Find sampled movie titles containing the provided text."""

        needle = title_query.lower().strip()
        if not needle:
            return []
        return [movie.title for movie in self.movies if needle in movie.title.lower()]

    def retrieve(self, question: str, top_k: int | None = None):
        """Retrieve top-k plot contexts for debugging and generation."""

        if self.vector_store is None:
            self.ingest()

        return self.vector_store.similarity_search(
            question,
            k=top_k or self.settings.top_k,
        )

    def debug_retrieval(self, question: str, top_k: int | None = None) -> list[dict]:
        """Return interview-friendly retrieval diagnostics."""

        docs = self.retrieve(question, top_k=top_k)
        return [
            {
                "rank": i,
                "title": doc.metadata.get("title", "unknown"),
                "chunk_id": doc.metadata.get("chunk_id", "unknown"),
                "snippet": doc.page_content[:700],
            }
            for i, doc in enumerate(docs, 1)
        ]

    def ask(self, question: str, top_k: int | None = None) -> MovieRAGAnswer:
        """Retrieve context and generate the assignment JSON answer."""

        docs = self.retrieve(question, top_k=top_k)
        contexts = [doc.page_content for doc in docs]
        return generate_json_answer(self.llm, question, contexts)
