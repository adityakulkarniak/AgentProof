import asyncio

from types import SimpleNamespace

from agentproof.ai.graphs import rag_nodes
from agentproof.rag.service import extract_usage_counts


def test_extract_usage_counts_from_usage_metadata():

    response = SimpleNamespace(
        usage_metadata={
            "input_tokens": 100,
            "output_tokens": 50,
        },
        response_metadata={},
    )

    input_tokens, output_tokens = extract_usage_counts(
        response
    )

    assert input_tokens == 100
    assert output_tokens == 50


def test_extract_usage_counts_from_ollama_metadata():

    response = SimpleNamespace(
        usage_metadata={},
        response_metadata={
            "prompt_eval_count": 120,
            "eval_count": 60,
        },
    )

    input_tokens, output_tokens = extract_usage_counts(
        response
    )

    assert input_tokens == 120
    assert output_tokens == 60


def test_extract_usage_counts_defaults_to_zero():

    response = SimpleNamespace(
        usage_metadata={},
        response_metadata={},
    )

    input_tokens, output_tokens = extract_usage_counts(
        response
    )

    assert input_tokens == 0
    assert output_tokens == 0


def test_rag_node_adds_usage_to_classification_usage(monkeypatch):

    class FakeRAGService:

        async def answer_question(self, question, top_k):

            return SimpleNamespace(
                answer="The reset link is valid for 30 minutes.",
                evidence=[
                    SimpleNamespace(
                        source="account_access.md",
                        chunk_index=0,
                        similarity=0.91,
                    )
                ],
                requires_human=False,
                input_tokens=100,
                output_tokens=40,
            )

    monkeypatch.setattr(
        rag_nodes,
        "rag_service",
        FakeRAGService(),
    )

    state = {
        "message": "How long is the reset link valid?",
        "input_tokens": 50,
        "output_tokens": 20,
        "requires_human": False,
    }

    result = asyncio.run(
        rag_nodes.answer_from_knowledge(state)
    )

    assert result["input_tokens"] == 150
    assert result["output_tokens"] == 60

    assert result["rag_used"] is True
    assert result["requires_human"] is False

    assert result["sources"][0]["source"] == "account_access.md"