"""Narrow calibrated decision intelligence for BazAI agents."""

from __future__ import annotations

import json
import os
from typing import Literal, Protocol

from pydantic import BaseModel, Field, field_validator


class DecisionEvaluationRequest(BaseModel):
    """Validate a focused binary decision request."""

    input: str = Field(min_length=1, max_length=100_000)
    instructions: str = Field(min_length=1, max_length=5_000)
    true_description: str | None = Field(default=None, max_length=5_000)
    false_description: str | None = Field(default=None, max_length=5_000)
    threshold: float = Field(default=0.5, ge=0.0, le=1.0)

    @field_validator("input", "instructions")
    @classmethod
    def require_nonblank(cls, value: str) -> str:
        """Reject blank decision text and instructions."""
        value = value.strip()
        if not value:
            raise ValueError("must not be blank")
        return value

    @field_validator(
        "true_description",
        "false_description",
    )
    @classmethod
    def normalize_description(
        cls,
        value: str | None,
    ) -> str | None:
        """Normalize optional outcome descriptions."""
        if value is None:
            return None
        value = value.strip()
        return value or None


class DecisionEvaluation(BaseModel):
    """Report a calibrated binary decision without policy authority."""

    noul: float
    confidence: float
    label: Literal["Yes", "No"]
    threshold: float
    provider: str = "advisory"


class DecisionEvaluator(Protocol):
    """Evaluate one focused yes/no question."""

    def evaluate(
        self,
        request: DecisionEvaluationRequest,
    ) -> DecisionEvaluation:
        """Return a calibrated binary decision."""


class GeminiDecisionEvaluator:
    """Call Gemini Decision 1 through a private server-side API key."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
    ) -> None:
        """Initialize a replaceable Gemini decision evaluator."""
        self.api_key = (
            api_key
            or os.getenv("GEMINI_API_KEY", "").strip()
        )
        self.model = (
            model
            or os.getenv(
                "BAZAI_DECISION_MODEL",
                "gemini-decision-1",
            )
        )

    def evaluate(
        self,
        request: DecisionEvaluationRequest,
    ) -> DecisionEvaluation:
        """Evaluate one focused decision with calibrated confidence."""
        if not self.api_key:
            raise RuntimeError(
                "Set GEMINI_API_KEY to enable decision intelligence."
            )

        from google import genai
        from google.genai import types

        client = genai.Client(
            api_key=self.api_key,
            http_options=types.HttpOptions(
                api_version="v1beta"
            ),
        )
        try:
            question: dict[str, object] = {
                "type": "noul",
                "instructions": request.instructions,
            }
            criteria = {
                key: value
                for key, value in (
                    (
                        "true_description",
                        request.true_description,
                    ),
                    (
                        "false_description",
                        request.false_description,
                    ),
                )
                if value is not None
            }
            if criteria:
                question["criteria"] = criteria

            response = client.decisions.create(
                model=self.model,
                input=request.input,
                questions={"decision": question},
            )
            answers = getattr(response, "answers", None)
            answer = (
                answers.get("decision")
                if answers
                else None
            )
            if answer is None:
                raise RuntimeError(
                    "Decision API response is missing the answer."
                )

            noul = float(answer.noul)
            confidence = float(answer.confidence)
            if not 0.0 <= noul <= 1.0:
                raise RuntimeError(
                    "Decision API returned an invalid probability."
                )
            if not 0.0 <= confidence <= 1.0:
                raise RuntimeError(
                    "Decision API returned invalid confidence."
                )

            return DecisionEvaluation(
                noul=noul,
                confidence=confidence,
                label=(
                    "Yes"
                    if noul >= request.threshold
                    else "No"
                ),
                threshold=request.threshold,
                provider="gemini",
            )
        finally:
            client.close()


class NebiusDecisionEvaluator:
    """Use an OpenAI-compatible Nebius model for binary decisions."""

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
    ) -> None:
        """Initialize the Nebius decision provider."""
        self.api_key = (
            api_key
            or os.getenv("NEBIUS_API_KEY", "").strip()
        )
        self.base_url = (
            base_url
            or os.getenv(
                "NEBIUS_BASE_URL",
                "https://api.tokenfactory.us-north1.nebius.com/v1/",
            ).strip()
        )
        self.model = (
            model
            or os.getenv(
                "NEBIUS_MODEL",
                "zai-org/GLM-5.4",
            ).strip()
        )

    def evaluate(
        self,
        request: DecisionEvaluationRequest,
    ) -> DecisionEvaluation:
        """Return model-estimated probability and confidence."""
        if not self.api_key:
            raise RuntimeError(
                "Set NEBIUS_API_KEY to enable Nebius decisions."
            )

        from openai import OpenAI

        criteria = "\n".join(
            [
                f"Yes means: {request.true_description}"
                if request.true_description
                else "",
                f"No means: {request.false_description}"
                if request.false_description
                else "",
            ]
        ).strip()
        prompt = (
            "Answer only with a JSON object. "
            "Use keys noul and confidence. "
            "noul is the probability that the answer is Yes "
            "from 0.0 through 1.0. "
            "confidence is your confidence in the judgment "
            "from 0.0 through 1.0.\n"
            f"Question: {request.instructions}\n"
            f"Evidence: {request.input}\n"
            f"{criteria}"
        )

        client = OpenAI(
            base_url=self.base_url,
            api_key=self.api_key,
            timeout=60.0,
        )
        try:
            response = client.chat.completions.create(
                model=self.model,
                messages=[
                    {
                        "role": "system",
                        "content": "Return only valid JSON.",
                    },
                    {
                        "role": "user",
                        "content": prompt,
                    },
                ],
                temperature=0,
                response_format={"type": "json_object"},
            )
        finally:
            client.close()

        content = (
            str(response.choices[0].message.content or "")
            if response.choices
            else None
        )
        if not isinstance(content, str):
            raise TypeError(
                "Nebius decision response is missing JSON."
            )

        content = content.strip()
        if content.startswith("```"):
            content = content.strip("`")
            if content.lower().startswith("json"):
                content = content[4:].strip()
        try:
            parsed = json.loads(content)
        except json.JSONDecodeError as error:
            raise RuntimeError(
                "Nebius decision response is not valid JSON."
            ) from error

        noul = float(parsed["noul"])
        confidence = float(parsed["confidence"])
        if not 0.0 <= noul <= 1.0:
            raise RuntimeError(
                "Nebius returned an invalid probability."
            )
        if not 0.0 <= confidence <= 1.0:
            raise RuntimeError(
                "Nebius returned invalid confidence."
            )

        return DecisionEvaluation(
            noul=noul,
            confidence=confidence,
            label="Yes"
            if noul >= request.threshold
            else "No",
            threshold=request.threshold,
            provider="nebius",
        )


class FallbackDecisionEvaluator:
    """Try configured decision providers in priority order."""

    def __init__(
        self,
        evaluators: list[DecisionEvaluator],
    ) -> None:
        """Initialize the provider fallback chain."""
        self.evaluators = evaluators

    def evaluate(
        self,
        request: DecisionEvaluationRequest,
    ) -> DecisionEvaluation:
        """Use the first provider that returns a valid result."""
        last_error: Exception | None = None
        for evaluator in self.evaluators:
            try:
                return evaluator.evaluate(request)
            except Exception as error:  # noqa: BLE001
                last_error = error

        if last_error is not None:
            raise RuntimeError(
                "No configured decision provider succeeded."
            ) from last_error
        raise RuntimeError(
            "No decision provider is configured."
        )
