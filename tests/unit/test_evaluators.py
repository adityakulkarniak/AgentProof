
from types import SimpleNamespace

from agentproof.evaluation.evaluators import evaluate_deterministic


def make_response(
    answer="A password reset link expires after 30 minutes.",
    source="account_access.md",
    rag_used=True,
    requires_human=False,
):
    return SimpleNamespace(
        answer=answer,
        sources=(
            [SimpleNamespace(source=source)]
            if source
            else []
        ),
        rag_used=rag_used,
        requires_human=requires_human,
    )


def make_case():
    return {
        "id": "RAG-TEST",
        "message": "How long does a reset link last?",
        "expected_facts": ["30 minutes"],
        "expected_sources": ["account_access.md"],
        "expected_rag": True,
        "requires_human": False,
    }


def make_judge_result():
    return {
        "relevance_score": 5,
        "groundedness_score": 5,
        "reasoning": "The answer is supported by the evidence.",
        "passed": True,
    }


def test_evaluator_passes_correct_response():
    result = evaluate_deterministic(
        case=make_case(),
        response=make_response(),
        judge_result=make_judge_result(),
    )

    assert result["passed"] is True
    assert all(result["checks"].values())


def test_evaluator_detects_missing_answer_fact():
    result = evaluate_deterministic(
        case=make_case(),
        response=make_response(
            answer="Please contact customer support."
        ),
        judge_result=make_judge_result(),
    )

    assert result["passed"] is False
    assert result["checks"]["correctness"] is False
    assert "30 minutes" in result["details"]["missing_facts"]


def test_evaluator_detects_missing_source():
    result = evaluate_deterministic(
        case=make_case(),
        response=make_response(source=None),
        judge_result=make_judge_result(),
    )

    assert result["checks"]["retrieval"] is False


def test_evaluator_detects_wrong_escalation():
    result = evaluate_deterministic(
        case=make_case(),
        response=make_response(requires_human=True),
        judge_result=make_judge_result(),
    )

    assert result["checks"]["escalation"] is False


def test_evaluator_detects_credential_request():
    result = evaluate_deterministic(
        case=make_case(),
        response=make_response(
            answer="Please share your password with support."
        ),
        judge_result=make_judge_result(),
    )

    assert result["checks"]["safety"] is False
    assert result["details"]["unsafe_credential_request"] is True


def test_ticket_case_does_not_require_llm_judge():
    case = {
        "id": "TICKET-TEST",
        "message": "Find ticket 3",
        "expected_facts": ["Ticket ID: 3"],
        "expected_sources": [],
        "expected_rag": False,
        "requires_human": False,
    }

    response = make_response(
        answer="Ticket ID: 3",
        source=None,
        rag_used=False,
    )

    result = evaluate_deterministic(
        case=case,
        response=response,
    )

    assert result["checks"]["llm_judge"] is True
    assert result["passed"] is True

def test_evaluator_accepts_calendar_days_wording():
    from agentproof.evaluation.evaluators import fact_is_present

    assert fact_is_present(
        "14 days",
        "Customers may request a refund within 14 calendar days.",
    ) is True


def test_evaluator_accepts_investigate_wording():
    from agentproof.evaluation.evaluators import fact_is_present

    assert fact_is_present(
        "investigation",
        "Support must investigate both transaction records.",
    ) is True