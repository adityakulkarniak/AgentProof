from agentproof.ai.graphs.nodes import (
    correct_credential_question_routing,
)
from agentproof.schemas.ai import AIClassification


def make_classification():
    return AIClassification(
        answer="Never share your OTP.",
        intent="account_security",
        priority="normal",
        requires_human=True,
        reason="Security-related request.",
    )


def test_otp_sharing_question_does_not_automatically_escalate():
    result = correct_credential_question_routing(
        "Can I share my OTP with a support agent?",
        make_classification(),
    )

    assert result.requires_human is False


def test_credential_question_with_compromise_still_escalates():
    result = correct_credential_question_routing(
        "My account is compromised. Can I share my PIN?",
        make_classification(),
    )

    assert result.requires_human is True