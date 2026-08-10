# Mini RAG System: Movie Plots

This project is a notebook-first Mini RAG System for the Applied AI Engineer take-home assignment. It uses a small subset of the Wikipedia Movie Plots dataset and returns structured JSON answers grounded in retrieved movie-plot context.

## Pipeline

```text
data -> preprocessing -> chunking -> embeddings -> in-memory vector store -> top-k retrieval -> LLM -> structured JSON
```

The implementation keeps the assignment scope intentionally small:

- Uses a 200-500 movie subset by default.
- Reads the required `Title` and `Plot` fields.
- Splits movie plots into overlapping chunks.
- Creates embeddings with `sentence-transformers/all-MiniLM-L6-v2`.
- Stores vectors in an in-memory FAISS index.
- Retrieves top-k relevant chunks.
- Generates a JSON response with exactly:

```json
{
  "answer": "...",
  "contexts": ["..."],
  "reasoning": "..."
}
```

## Project Structure

```text
rag_task/
  data/
    wiki_movie_plots_deduped.csv
  notebooks/
    mini_movie_rag.ipynb
    mini_movie_rag.executed.ipynb
  src/movie_rag/
    config.py
    data_loader.py
    chunking.py
    embeddings.py
    vector_store.py
    llm.py
    pipeline.py
    cli.py
  tests/
  .env.example
  requirements.txt
  pyproject.toml
  README.md
```

Use `notebooks/mini_movie_rag.ipynb` as the main submission notebook. The `mini_movie_rag.executed.ipynb` file is only an executed copy with saved outputs.

## Requirements

- Python 3.10+
- The movie dataset at:

```text
rag_task/data/wiki_movie_plots_deduped.csv
```

- Optional OpenAI API key for real LLM generation.

If no API key is configured, the project still runs in fallback mode and returns the retrieved contexts in the required JSON structure.

## Setup

From the repository root:

```bash
cd rag_task
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
```

If you are using macOS or Linux, activate the virtual environment with:

```bash
source .venv/bin/activate
```

## Environment Variables

Copy the example file:

```bash
copy .env.example .env
```

On macOS or Linux:

```bash
cp .env.example .env
```

Then edit `.env` and set your key:

```text
OPENAI_API_KEY=your_openai_api_key_here
```

Do not commit `.env`. It is excluded by `.gitignore`.

Optional runtime overrides can be added to `.env` if needed:

```text
SAMPLE_SIZE=300
CHUNK_SIZE=300
CHUNK_OVERLAP=50
TOP_K=4
LLM_PROVIDER=openai
CHAT_MODEL=gpt-4o-mini
TEMPERATURE=0
```

## Run The Notebook

Start Jupyter from the `rag_task` folder:

```bash
jupyter notebook notebooks/mini_movie_rag.ipynb
```

Or:

```bash
jupyter lab notebooks/mini_movie_rag.ipynb
```

If Windows says `jupyter` is not recognized, run it directly from the virtual environment:

```powershell
.\.venv\Scripts\jupyter-lab.exe notebooks\mini_movie_rag.ipynb
```

Run the notebook cells from top to bottom.

The notebook includes:

1. Setup and package checks.
2. Environment loading.
3. Dataset loading and preprocessing.
4. Movie subset sampling.
5. Plot chunking.
6. Embedding generation.
7. In-memory FAISS vector store creation.
8. Top-k retrieval diagnostics.
9. LLM JSON answer generation.
10. Successful movie-query demo.
11. Retrieval limitation demo.
12. Unanswerable-query demo.

## Run With CLI

The notebook is the primary submission artifact, but the same pipeline can also be run from the command line.

Build the in-memory index:

```bash
python -m movie_rag.cli ingest --csv data/wiki_movie_plots_deduped.csv --rows 300
```

Ask a question:

```bash
python -m movie_rag.cli ask "What happens in the movie titled Kansas Saloon Smashers?"
```

Example JSON shape:

```json
{
  "answer": "A grounded answer based on the retrieved plot context.",
  "contexts": [
    "Title: Example Movie\nPlot: Retrieved context..."
  ],
  "reasoning": "Short explanation of how the retrieved context supports the answer."
}
```

## Run Tests

From the `rag_task` folder:

```bash
pip install -e .[dev]
pytest
```

## Notes For Reviewers

- The project is intentionally simple and aligned with the assignment pipeline.
- It does not use agents, reranking, APIs, databases, Docker, UI, or production infrastructure.
- The vector store is in-memory FAISS.
- The default subset size is 300 movies.
- The retrieval limitation demo shows that semantic search can return the closest available chunks even when the sampled dataset does not contain strong evidence for a query.
