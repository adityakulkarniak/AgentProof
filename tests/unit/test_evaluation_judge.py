
import pytest

from agentproof.evaluation.judge import parse_judge_output


def test_parse_judge_output_accepts_good_scores():
    result = parse_judge_output(
        """
        {
            "relevance_score": 5,
            "groundedness_score": 4,
            "reasoning": "The answer is relevant and supported."
        }
        """
    )

    assert result["passed"] is True
    assert result["relevance_score"] == 5
    assert result["groundedness_score"] == 4


def test_parse_judge_output_fails_low_scores():
    result = parse_judge_output(
        """
        {
            "relevance_score": 3,
            "groundedness_score": 5,
            "reasoning": "The answer is only partially relevant."
        }
        """
    )

    assert result["passed"] is False


def test_parse_judge_output_rejects_invalid_json():
    with pytest.raises(ValueError, match="invalid JSON"):
        parse_judge_output("This is not JSON")


def test_parse_judge_output_rejects_invalid_score():
    with pytest.raises(ValueError, match="relevance score"):
        parse_judge_output(
            """
            {
                "relevance_score": 8,
                "groundedness_score": 5,
                "reasoning": "Invalid score."
            }
            """
        )
