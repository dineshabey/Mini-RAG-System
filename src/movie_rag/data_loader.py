"""Dataset loading and preprocessing for Wikipedia movie plots."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from movie_rag.models import MoviePlot


REQUIRED_COLUMNS = ("Title", "Plot")


def load_movie_plots(
    csv_path: str | Path,
    sample_size: int = 300,
    random_seed: int = 42,
) -> list[MoviePlot]:
    """Load and clean a deterministic subset of movie plots."""

    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {path}. Place the CSV in rag_task/data/ "
            "or pass a different path."
        )

    df = pd.read_csv(path)
    missing = [column for column in REQUIRED_COLUMNS if column not in df.columns]
    if missing:
        raise ValueError(
            f"Dataset must contain columns {REQUIRED_COLUMNS}; missing {missing}."
        )

    cleaned = (
        df.loc[:, list(REQUIRED_COLUMNS)]
        .dropna()
        .assign(
            Title=lambda frame: frame["Title"].astype(str).str.strip(),
            Plot=lambda frame: frame["Plot"].astype(str).str.strip(),
        )
    )
    cleaned = cleaned[(cleaned["Title"] != "") & (cleaned["Plot"] != "")]

    if cleaned.empty:
        raise ValueError("Dataset has no usable rows after cleaning.")

    n = min(sample_size, len(cleaned))
    sampled = cleaned.sample(n=n, random_state=random_seed).reset_index(drop=True)

    return [
        MoviePlot(row_id=i, title=row.Title, plot=row.Plot)
        for i, row in sampled.iterrows()
    ]
