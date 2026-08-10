"""In-memory FAISS vector-store helpers."""

from __future__ import annotations

from langchain_core.documents import Document

from movie_rag.models import PlotChunk


def chunks_to_documents(chunks: list[PlotChunk]) -> list[Document]:
    """Convert typed chunks into LangChain documents."""

    return [
        Document(
            page_content=f"Title: {chunk.title}\nPlot: {chunk.text}",
            metadata=chunk.metadata,
        )
        for chunk in chunks
    ]


def build_in_memory_vector_store(
    chunks: list[PlotChunk],
    embeddings,
) -> object:
    """Create an in-memory FAISS vector store from plot chunks."""

    documents = chunks_to_documents(chunks)
    from langchain_community.vectorstores import FAISS

    return FAISS.from_documents(documents, embeddings)
