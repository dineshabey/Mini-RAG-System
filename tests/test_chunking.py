from movie_rag.chunking import chunk_movie_plots
from movie_rag.models import MoviePlot


def test_chunk_movie_plots_creates_overlapping_chunks():
    plot = " ".join(f"word{i}" for i in range(25))
    chunks = chunk_movie_plots(
        [MoviePlot(row_id=1, title="Test Movie", plot=plot)],
        chunk_words=10,
        overlap_words=2,
    )

    assert len(chunks) == 3
    assert chunks[0].title == "Test Movie"
    assert chunks[1].text.split()[:2] == ["word8", "word9"]
