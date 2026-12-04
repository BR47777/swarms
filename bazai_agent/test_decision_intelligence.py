"""Tests for narrow calibrated decision intelligence."""

import pytest
from pydantic import ValidationError

from bazai_agent.decision_intelligence import (
    DecisionEvaluationRequest,
)


def test_decision_request_rejects_blank_input() -> None:
    """Reject empty focused decision inputs."""
    with pytest.raises(ValidationError):
        DecisionEvaluationRequest(
            input="   ",
            instructions="Is this approved?",
        )


def test_decision_request_normalizes_optional_descriptions() -> None:
    """Normalize blank outcome descriptions to no criterion."""
    request = DecisionEvaluationRequest(
        input="The item arrived damaged.",
        instructions="Is this a defect?",
        true_description=" ",
        false_description="",
        threshold=0.7,
    )

    assert request.true_description is None
    assert request.false_description is None
    assert request.threshold == 0.7


def test_nebius_decision_result_uses_threshold(monkeypatch) -> None:
    """Test Nebius binary labeling through the OpenAI-compatible API."""
    from types import SimpleNamespace

    from bazai_agent.decision_intelligence import (
        NebiusDecisionEvaluator,
    )

    class FakeClient:
        def __init__(self, **kwargs):
            assert kwargs["base_url"] == (
                "https://api.tokenfactory.us-north1.nebius.com/v1/"
            )
            assert kwargs["api_key"] == "test-key"
            self.chat = SimpleNamespace(
                completions=SimpleNamespace(
                    create=self.create
                )
            )

        def create(self, *, model, messages, temperature, response_format):
            assert model == "zai-org/GLM-5.4"
            assert temperature == 0
            assert response_format == {"type": "json_object"}
            return SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(
                            content=(
                                '{"noul": 0.73, '
                                '"confidence": 0.88}'
                            )
                        )
                    )
                ]
            )

        def close(self):
            return None

    monkeypatch.setattr("openai.OpenAI", FakeClient)
    evaluator = NebiusDecisionEvaluator(
        api_key="test-key",
        base_url="https://api.tokenfactory.us-north1.nebius.com/v1/",
    )
    result = evaluator.evaluate(
        DecisionEvaluationRequest(
            input="The item arrived cracked.",
            instructions="Is this a defect?",
            threshold=0.7,
        )
    )

    assert result.label == "Yes"
    assert result.noul == 0.73
    assert result.confidence == 0.88
    assert result.provider == "nebius"
