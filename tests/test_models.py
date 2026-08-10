from movie_rag.models import MovieRAGAnswer


def test_movie_rag_answer_schema():
    answer = MovieRAGAnswer(
        answer="A grounded answer.",
        contexts=["Title: Example\nPlot: Something happens."],
        reasoning="Used the matching retrieved context.",
    )

    assert answer.model_dump()["answer"] == "A grounded answer."
