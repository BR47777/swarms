"""Offline proof-of-concept helpers for ADK 2.16.0."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
from google.adk.integrations.discovery_engine import (
    Fact,
    FactScope,
    GroundingPlugin,
    GroundingResult,
    GroundingStatus,
)
from google.adk.labs.classifiers import (
    Choice,
    ChoiceAnswer,
    GeminiDecisionsClassifier,
    RefusalAnswer,
)
from google.adk.optimization._agent_tree_cloner import (
    clone_agent_with_params,
)
from google.adk.optimization._grid_search_agent_optimizer import (
    GridSearchAgentOptimizer,
    GridSearchAgentOptimizerConfig,
)
from google.adk.optimization.data_types import (
    UnstructuredSamplingResult,
)
from google.adk.optimization.sampler import Sampler
from google.adk.skills import Skill, load_skill_from_markdown
from google.adk.agents import Agent
from google.adk.models.llm_response import LlmResponse
from google.genai import types

ROUTES = {
    "loan": "loan-agent",
    "insurance": "insurance-agent",
    "support": "customer-support-agent",
    "data-engineering": "data-engineering-agent",
}

AGENT_TOOLS = {
    "loan-agent": frozenset({"loan_eligibility", "loan_status"}),
    "insurance-agent": frozenset({"policy_lookup", "claim_status"}),
    "customer-support-agent": frozenset({"support_search"}),
    "data-engineering-agent": frozenset({"pipeline_status"}),
}


@dataclass(frozen=True)
class RouteDecision:
    """Represent a routing choice and whether human review is required.

    Args:
        agent: The selected agent name.
        confidence: The classifier's confidence, if available.
        human_review: Whether routing needs human review.
        reason: A concise explanation of the routing decision.

    Returns:
        A routing decision.
    """

    agent: str
    confidence: float | None
    human_review: bool
    reason: str


def build_grounding_plugin(
    client: Any,
    *,
    minimum_support: float = 0.7,
) -> GroundingPlugin:
    """Create a grounding plugin that requests review on weak verification.

    Args:
        client: A CheckGrounding-compatible client.
        minimum_support: Minimum accepted support score.

    Returns:
        A plugin that replaces unverified answers and sets a review flag.
    """

    def review_unverified_answer(
        *,
        callback_context: Any,
        llm_response: LlmResponse,
        grounding_result: GroundingResult,
    ) -> LlmResponse | None:
        verified = (
            grounding_result.status is GroundingStatus.OK
            and grounding_result.support_score is not None
            and grounding_result.support_score >= minimum_support
        )
        if verified:
            return None

        callback_context.state["grounding_review_required"] = {
            "status": grounding_result.status.value,
            "support_score": grounding_result.support_score,
            "invocation_id": callback_context.invocation_id,
        }
        return LlmResponse(
            content=types.Content(
                role="model",
                parts=[
                    types.Part(
                        text=(
                            "I could not verify this response against the "
                            "available evidence. It has been sent for review."
                        )
                    )
                ],
            )
        )

    return GroundingPlugin(
        client=client,
        on_result=review_unverified_answer,
    )


def register_rag_facts(
    plugin: GroundingPlugin,
    documents: list[dict[str, str]],
    *,
    context: Any,
    scope: FactScope = FactScope.TURN,
) -> None:
    """Register retrieved documents as scoped grounding evidence.

    Args:
        plugin: The grounding plugin attached to the runner.
        documents: Retrieved evidence with text and optional source metadata.
        context: The tool context for this user session and invocation.
        scope: Turn scope for retrieved evidence, or session scope for durable
            session facts.

    Returns:
        None.
    """
    for document in documents:
        plugin.register_fact(
            Fact(
                text=document["text"],
                title=document.get("title"),
                link=document.get("link"),
            ),
            context=context,
            scope=scope,
        )


def make_router_questions() -> dict[str, Choice]:
    """Build the four-class business routing question.

    Args:
        None.

    Returns:
        A typed question suitable for Gemini Decisions.
    """
    return {
        "destination": Choice(
            instructions=(
                "Choose the single business team that should handle the "
                "customer request."
            ),
            criteria={
                "loan": "Loan applications, eligibility, or loan status.",
                "insurance": "Insurance policies, claims, or coverage.",
                "support": "General product or customer-support requests.",
                "data-engineering": (
                    "Data pipelines, warehouses, or engineering operations."
                ),
            },
        )
    }


async def classify_route(
    classifier: GeminiDecisionsClassifier,
    task: str,
    *,
    minimum_confidence: float = 0.75,
) -> RouteDecision:
    """Classify a request and fail safely to human-reviewed support.

    Args:
        classifier: An authenticated Gemini Decisions classifier.
        task: The user request to route.
        minimum_confidence: Minimum confidence for automatic routing.

    Returns:
        The selected agent and its review status.
    """
    try:
        result = await classifier.classify(
            input=task,
            questions=make_router_questions(),
        )
    except (httpx.HTTPError, RuntimeError, ValueError) as error:
        return RouteDecision(
            agent=ROUTES["support"],
            confidence=None,
            human_review=True,
            reason=f"Classifier unavailable: {type(error).__name__}",
        )

    answer = result.answers["destination"]
    if isinstance(answer, RefusalAnswer):
        return RouteDecision(
            agent=ROUTES["support"],
            confidence=None,
            human_review=True,
            reason="Classifier refused to decide.",
        )
    if (
        not isinstance(answer, ChoiceAnswer)
        or answer.choice not in ROUTES
    ):
        return RouteDecision(
            agent=ROUTES["support"],
            confidence=None,
            human_review=True,
            reason="Classifier returned an unsupported route.",
        )

    confidence = answer.confidence
    if confidence is None:
        confidence = answer.probabilities.get(answer.choice)
    if confidence is None or confidence < minimum_confidence:
        return RouteDecision(
            agent=ROUTES["support"],
            confidence=confidence,
            human_review=True,
            reason="Classifier confidence is below the routing threshold.",
        )

    return RouteDecision(
        agent=ROUTES[answer.choice],
        confidence=confidence,
        human_review=False,
        reason="Classified successfully.",
    )


def tool_is_authorized(agent_name: str, tool_name: str) -> bool:
    """Check a selected route against its independently configured tool set.

    Args:
        agent_name: The destination agent.
        tool_name: The requested tool.

    Returns:
        Whether the tool is in the destination agent's allowlist.
    """
    return tool_name in AGENT_TOOLS.get(agent_name, frozenset())


class VersionedSkillCatalog:
    """Store immutable Markdown skill revisions by name and version.

    Args:
        None.

    Returns:
        A catalog that parses a fresh Skill object on each load.
    """

    def __init__(self) -> None:
        self._skills: dict[tuple[str, str], tuple[str, str]] = {}

    def register(self, markdown: str, *, version: str) -> str:
        """Validate and register one immutable skill revision.

        Args:
            markdown: A complete SKILL.md document.
            version: An externally managed immutable version label.

        Returns:
            The validated skill name.
        """
        skill = load_skill_from_markdown(markdown)
        key = (skill.frontmatter.name, version)
        digest = hashlib.sha256(markdown.encode("utf-8")).hexdigest()
        existing = self._skills.get(key)
        if existing is not None and existing[0] != digest:
            raise ValueError(
                "A skill version cannot be overwritten with new content."
            )
        self._skills[key] = (digest, markdown)
        return skill.frontmatter.name

    def load(self, name: str, *, version: str) -> Skill:
        """Load a fresh ADK Skill object for a named revision.

        Args:
            name: The skill name from Markdown frontmatter.
            version: The immutable revision label.

        Returns:
            A parsed ADK Skill object.

        Raises:
            KeyError: If the requested name and version are not registered.
        """
        try:
            _, markdown = self._skills[(name, version)]
        except KeyError as error:
            raise KeyError(
                f"Unknown skill revision: {name}@{version}"
            ) from error
        return load_skill_from_markdown(markdown)


def estimate_cost_usd(
    input_tokens: float,
    output_tokens: float,
    *,
    input_usd_per_million: float,
    output_usd_per_million: float,
) -> float:
    """Estimate cost using caller-supplied per-token rates.

    Args:
        input_tokens: Number of input tokens.
        output_tokens: Number of output tokens.
        input_usd_per_million: Assumed input-token price per million.
        output_usd_per_million: Assumed output-token price per million.

    Returns:
        A cost estimate in USD.
    """
    return (
        input_tokens * input_usd_per_million
        + output_tokens * output_usd_per_million
    ) / 1_000_000


class SyntheticOptimizationSampler(
    Sampler[UnstructuredSamplingResult]
):
    """Score canned candidate metrics without a model or network call.

    Args:
        dataset: Synthetic examples and metrics loaded from JSON.

    Returns:
        A deterministic offline sampler for ADK's experimental optimizer.
    """

    def __init__(self, dataset: dict[str, Any]) -> None:
        self.dataset = dataset
        self.observed_temperatures: set[float] = set()

    def get_train_example_ids(self) -> list[str]:
        """Return synthetic training example identifiers.

        Args:
            None.

        Returns:
            The configured sample IDs.
        """
        return list(self.dataset["examples"])

    def get_validation_example_ids(self) -> list[str]:
        """Return synthetic validation example identifiers.

        Args:
            None.

        Returns:
            The configured sample IDs.
        """
        return list(self.dataset["examples"])

    async def sample_and_score(
        self,
        candidate: Agent,
        example_set: str = Sampler.VALIDATION_SET,
        batch: list[str] | None = None,
        capture_full_eval_data: bool = False,
    ) -> UnstructuredSamplingResult:
        """Return synthetic accuracy, duration, and token metrics.

        Args:
            candidate: The candidate agent being evaluated.
            example_set: The optimizer-selected data split.
            batch: Example IDs to score.
            capture_full_eval_data: Whether full metric data was requested.

        Returns:
            Per-example synthetic scores in ADK's expected telemetry shape.
        """
        del example_set, capture_full_eval_data
        temperature = float(
            candidate.generate_content_config.temperature
        )
        self.observed_temperatures.add(temperature)
        candidate_data = self.dataset["candidates"][str(temperature)]
        example_ids = batch or self.get_validation_example_ids()
        scores: dict[str, float] = {}
        data: dict[str, dict[str, Any]] = {}

        for index, example_id in enumerate(example_ids):
            example = self.dataset["examples"][example_id]
            input_tokens = candidate_data["input_tokens"]
            output_tokens = candidate_data["output_tokens"]
            scores[example_id] = candidate_data["accuracy"][index]
            data[example_id] = {
                "invocations": [
                    {
                        "eval_metric_results": [
                            {
                                "metric_name": "accuracy",
                                "score": scores[example_id],
                            },
                            {
                                "metric_name": "invocation_duration_v1",
                                "score": candidate_data[
                                    "latency_sec"
                                ],
                            },
                            {
                                "metric_name": "token_usage_v1",
                                "score": input_tokens + output_tokens,
                                "details": {
                                    "token_usage_details": {
                                        "input_tokens": input_tokens,
                                        "output_tokens": output_tokens,
                                    }
                                },
                            },
                        ],
                        "input": example["request"],
                    }
                ]
            }

        return UnstructuredSamplingResult(scores=scores, data=data)


def load_optimization_dataset() -> dict[str, Any]:
    """Load the checked-in synthetic evaluation dataset.

    Args:
        None.

    Returns:
        The synthetic example and candidate metric data.
    """
    path = Path(__file__).with_name(
        "sample_optimization_dataset.json"
    )
    return json.loads(path.read_text(encoding="utf-8"))


async def run_synthetic_grid_search() -> (
    tuple[Any, SyntheticOptimizationSampler]
):
    """Run ADK's actual grid optimizer against synthetic offline metrics.

    Args:
        None.

    Returns:
        The optimizer result and sampler observation record.
    """
    dataset = load_optimization_dataset()
    sampler = SyntheticOptimizationSampler(dataset)
    agent = Agent(
        name="synthetic-benchmark-agent",
        model="gemini-2.0-flash",
        instruction="Handle a short business support request.",
        generate_content_config=types.GenerateContentConfig(
            temperature=0.1
        ),
    )
    optimizer = GridSearchAgentOptimizer(
        GridSearchAgentOptimizerConfig(
            param_grid={
                "generate_content_config.temperature": [0.1, 0.5, 0.9]
            },
            quality_metric="accuracy",
            min_quality_score=0.9,
            max_latency_sec=0.1,
            max_total_tokens=128,
            example_set="validation",
            max_concurrent_candidates=3,
        )
    )
    result = await optimizer.optimize(agent, sampler)
    return result, sampler
