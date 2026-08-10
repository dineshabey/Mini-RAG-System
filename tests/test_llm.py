from langchain_core.messages import AIMessage

from movie_rag.llm import generate_json_answer


class EchoContextLLM:
    def invoke(self, messages):
        return AIMessage(
            content=(
                '{"answer":"Grounded answer.",'
                '"contexts":["model tried to replace context"],'
                '"reasoning":"Used retrieved evidence."}'
            )
        )


def test_generate_json_answer_uses_retrieved_contexts():
    contexts = ["Title: A\nPlot: Retrieved source text."]

    answer = generate_json_answer(
        EchoContextLLM(),
        "What happens in A?",
        contexts,
    )

    assert answer.contexts == contexts
