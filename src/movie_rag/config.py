"""Configuration helpers for the movie RAG assignment."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"


@dataclass(frozen=True)
class Settings:
    """Runtime settings with conservative defaults for a small take-home."""

    data_path: Path = DATA_DIR / "wiki_movie_plots_deduped.csv"
    sample_size: int = 300
    random_seed: int = 42
    chunk_words: int = 300
    chunk_overlap_words: int = 50
    top_k: int = 4
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    llm_provider: str = "fallback"
    chat_model: str = "gpt-4o-mini"
    temperature: float = 0.0

    @classmethod
    def from_env(cls) -> "Settings":
        """Load settings from `.env` and environment variables."""

        load_dotenv(PROJECT_ROOT / ".env")
        provider = (
            os.getenv("LLM_PROVIDER")
            or cls._default_provider()
        )
        return cls(
            data_path=Path(
                os.getenv("DATA_PATH")
                or str(cls.data_path)
            ),
            sample_size=int(
                os.getenv("SAMPLE_SIZE", cls.sample_size)
            ),
            random_seed=int(
                os.getenv("RANDOM_SEED", cls.random_seed)
            ),
            chunk_words=int(
                os.getenv("CHUNK_SIZE", cls.chunk_words)
            ),
            chunk_overlap_words=int(
                os.getenv("CHUNK_OVERLAP", cls.chunk_overlap_words)
            ),
            top_k=int(os.getenv("TOP_K", cls.top_k)),
            embedding_model=os.getenv(
                "EMBEDDING_MODEL",
                cls.embedding_model,
            ),
            llm_provider=provider,
            chat_model=os.getenv("CHAT_MODEL")
            or cls._default_chat_model(provider),
            temperature=float(
                os.getenv("TEMPERATURE", cls.temperature)
            ),
        )

    @staticmethod
    def _default_provider() -> str:
        """Prefer a real LLM automatically when a supported key is present."""

        if os.getenv("OPENAI_API_KEY"):
            return "openai"
        if os.getenv("OPENROUTER_API_KEY"):
            return "openrouter"
        return "fallback"

    @staticmethod
    def _default_chat_model(provider: str) -> str:
        """Return a provider-appropriate default chat model."""

        if provider == "openrouter":
            return "openai/gpt-4o-mini"
        return "gpt-4o-mini"


def ensure_runtime_dirs(settings: Settings) -> None:
    """Create data directory used by the pipeline."""

    DATA_DIR.mkdir(parents=True, exist_ok=True)
