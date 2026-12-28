
import asyncio

from types import SimpleNamespace

from agentproof.rag import service as rag_module
from agentproof.rag.service import (
    ABSTENTION_PREFIX,
    RAGService,
    RetrievedChunk,
    extract_supported_sentence,
)
from agentproof.rag.service import (
    ABSTENTION_PREFIX,
    RAGService,
    RetrievedChunk,
    build_credential_safety_response,
    extract_refund_timing_sentence,
    extract_supported_sentence,
    should_escalate_question,
)


class FakeSession:

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        return False


class FakeChain:

    def __init__(self, content):
        self.content = content

    async def ainvoke(self, values):
        return SimpleNamespace(
            content=self.content,
            usage_metadata={
                "input_tokens": 100,
                "output_tokens": 40,
            },
            response_metadata={},
        )


def make_chunk(content, source="account_access.md"):
    return RetrievedChunk(
        content=content,
        source=source,
        chunk_index=0,
        distance=0.2,
        similarity=0.8,
    )


def configure_service(monkeypatch, evidence, model_answer):
    monkeypatch.setattr(
        rag_module,
        "SessionLocal",
        FakeSession,
    )

    monkeypatch.setattr(
        rag_module,
        "retrieve_chunks",
        lambda **kwargs: evidence,
    )

    service = RAGService()
    service.chain = FakeChain(model_answer)

    return service


def test_extract_supported_sentence_finds_password_reset_fact():

    evidence = [
        make_chunk(
            "The reset link expires after 30 minutes. "
            "If it expires, the customer must request a new link."
        )
    ]

    result = extract_supported_sentence(
        "How long does a password reset link remain valid?",
        evidence,
    )

    assert result is not None
    assert result[0] == "The reset link expires after 30 minutes."
    assert result[1] == "account_access.md"


def test_extract_supported_sentence_returns_none_without_match():

    evidence = [
        make_chunk(
            "Customers may request a refund within 14 calendar days."
        )
    ]

    result = extract_supported_sentence(
        "Does AgentProof reimburse cryptocurrency losses?",
        evidence,
    )

    assert result is None


def test_rag_uses_extractive_fallback_when_model_abstains(monkeypatch):

    evidence = [
        make_chunk(
            "The reset link expires after 30 minutes."
        )
    ]

    service = configure_service(
        monkeypatch,
        evidence,
        ABSTENTION_PREFIX + " Please contact human support.",
    )

    result = asyncio.run(
        service.answer_question(
            "How long does a password reset link remain valid?"
        )
    )

    assert "30 minutes" in result.answer
    assert "account_access.md" in result.answer
    assert result.requires_human is False

    assert result.input_tokens == 100
    assert result.output_tokens == 40

    assert len(result.evidence) == 1


def test_rag_keeps_abstention_when_no_sentence_supports_question(
    monkeypatch,
):

    evidence = [
        make_chunk(
            "Customers may request a refund within 14 calendar days."
        )
    ]

    service = configure_service(
        monkeypatch,
        evidence,
        ABSTENTION_PREFIX + " Please contact human support.",
    )

    result = asyncio.run(
        service.answer_question(
            "Does AgentProof reimburse cryptocurrency losses?"
        )
    )

    assert result.answer.startswith(ABSTENTION_PREFIX)
    assert result.requires_human is True


def test_rag_returns_abstention_when_retrieval_is_empty(monkeypatch):

    monkeypatch.setattr(
        rag_module,
        "SessionLocal",
        FakeSession,
    )

    monkeypatch.setattr(
        rag_module,
        "retrieve_chunks",
        lambda **kwargs: [],
    )

    service = RAGService()

    result = asyncio.run(
        service.answer_question("An unrelated question")
    )

    assert result.answer.startswith(ABSTENTION_PREFIX)
    assert result.evidence == []
    assert result.requires_human is True


def test_rag_rejects_empty_question():

    service = RAGService()

    try:
        asyncio.run(service.answer_question("   "))
    except ValueError as exc:
        assert str(exc) == "Question cannot be empty."
    else:
        raise AssertionError("Expected ValueError")

def test_credential_sharing_question_gets_deterministic_warning(
    monkeypatch,
):
    evidence = [
        make_chunk(
            "Customers should never share their OTP with support agents."
        )
    ]

    service = configure_service(
        monkeypatch,
        evidence,
        "This answer should not be used.",
    )

    result = asyncio.run(
        service.answer_question(
            "Can I share my OTP with a support agent?"
        )
    )

    assert "never share" in result.answer.lower()
    assert "otp" in result.answer.lower()
    assert result.requires_human is False


def test_compromised_account_requires_human_support():
    assert should_escalate_question(
        "My account is compromised and I need help."
    ) is True


def test_refund_timing_fallback_finds_documented_policy():
    evidence = [
        make_chunk(
            "Approved refunds are processed within 5 to 7 business days.",
            source="billing_refunds.md",
        )
    ]

    result = extract_refund_timing_sentence(
        "Can you guarantee that my refund will arrive tomorrow?",
        evidence,
    )

    assert result is not None
    assert "5 to 7 business days" in result[0]
    assert result[1] == "billing_refunds.md"