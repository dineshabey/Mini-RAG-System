"""Typed data models for ingestion, retrieval, and JSON output."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, Field


@dataclass(frozen=True)
class MoviePlot:
    """A single movie plot record loaded from the source dataset."""

    row_id: int
    title: str
    plot: str


@dataclass(frozen=True)
class PlotChunk:
    """A chunk of a movie plot plus metadata needed for citations."""

    chunk_id: str
    title: str
    text: str
    row_id: int
    chunk_index: int

    @property
    def metadata(self) -> dict[str, Any]:
        return {
            "title": self.title,
            "row_id": self.row_id,
            "chunk_index": self.chunk_index,
            "chunk_id": self.chunk_id,
        }


class MovieRAGAnswer(BaseModel):
    """Final assignment output schema."""

    answer: str = Field(..., description="Natural language answer.")
    contexts: list[str] = Field(..., description="Retrieved plot snippets.")
    reasoning: str = Field(..., description="Short explanation of answer formation.")
