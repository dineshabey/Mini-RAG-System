import pandas as pd

from movie_rag.data_loader import load_movie_plots


def test_load_movie_plots_samples_clean_rows(tmp_path):
    csv_path = tmp_path / "movies.csv"
    pd.DataFrame(
        {
            "Title": ["A", "B", ""],
            "Plot": ["Plot A", "Plot B", "Plot C"],
            "Other": [1, 2, 3],
        }
    ).to_csv(csv_path, index=False)

    movies = load_movie_plots(csv_path, sample_size=2, random_seed=1)

    assert len(movies) == 2
    assert {movie.title for movie in movies} == {"A", "B"}
