"""Word-based chunking for movie plots."""

from __future__ import annotations

import re

from movie_rag.models import MoviePlot, PlotChunk


def normalize_whitespace(text: str) -> str:
    """Collapse repeated whitespace while preserving readable text."""

    return re.sub(r"\s+", " ", text).strip()


def chunk_movie_plots(
    movies: list[MoviePlot],
    chunk_words: int = 300,
    overlap_words: int = 50,
) -> list[PlotChunk]:
    """Split movie plots into overlapping word windows."""

    if chunk_words <= 0:
        raise ValueError("chunk_words must be positive.")
    if overlap_words < 0:
        raise ValueError("overlap_words cannot be negative.")
    if overlap_words >= chunk_words:
        raise ValueError("overlap_words must be smaller than chunk_words.")

    chunks: list[PlotChunk] = []
    step = chunk_words - overlap_words

    for movie in movies:
        words = normalize_whitespace(movie.plot).split()
        if not words:
            continue

        chunk_index = 0
        for start in range(0, len(words), step):
            window = words[start : start + chunk_words]
            if not window:
                continue

            chunk_text = " ".join(window)
            chunks.append(
                PlotChunk(
                    chunk_id=f"movie-{movie.row_id}-chunk-{chunk_index}",
                    title=movie.title,
                    text=chunk_text,
                    row_id=movie.row_id,
                    chunk_index=chunk_index,
                )
            )
            chunk_index += 1

            if start + chunk_words >= len(words):
                break

    return chunks
