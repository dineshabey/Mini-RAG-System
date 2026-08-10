"""Command-line interface for the movie RAG pipeline."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from movie_rag.config import Settings
from movie_rag.pipeline import MovieRAGPipeline


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Mini RAG for movie plots")
    subparsers = parser.add_subparsers(dest="command", required=True)

    ingest = subparsers.add_parser("ingest", help="Build the in-memory vector index")
    ingest.add_argument("--csv", type=Path, default=None, help="Path to movie CSV")
    ingest.add_argument("--rows", type=int, default=None, help="Rows to sample")

    ask = subparsers.add_parser("ask", help="Ask a question")
    ask.add_argument("question", type=str)
    ask.add_argument("--top-k", type=int, default=None)

    return parser


def main() -> None:
    args = build_parser().parse_args()
    settings = Settings.from_env()
    if getattr(args, "rows", None):
        settings = Settings(**{**settings.__dict__, "sample_size": args.rows})

    pipeline = MovieRAGPipeline(settings)

    if args.command == "ingest":
        count = pipeline.ingest(csv_path=args.csv)
        print(json.dumps({"indexed_chunks": count}, indent=2))
        return

    if args.command == "ask":
        answer = pipeline.ask(args.question, top_k=args.top_k)
        print(answer.model_dump_json(indent=2))


if __name__ == "__main__":
    main()
