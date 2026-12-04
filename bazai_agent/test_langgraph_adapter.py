"""Tests for the BazAI LangGraph vertical slice."""

import base64
import json

from bazai_agent.control_plane import (
    AgentRegistration,
    ControlPlane,
)
from bazai_agent.decision_intelligence import (
    DecisionEvaluation,
    DecisionEvaluationRequest,
)
from bazai_agent.langgraph_adapter import LangGraphVerticalSlice
from bazai_agent.portable_context import AgenticGraphRAGAdapter


def _control_plane() -> ControlPlane:
    """Create a registered test control plane."""
    plane = ControlPlane()
    plane.register_agent(
        "tenant-a",
        AgentRegistration(
            agent_id="agent-a",
            role="analyst",
            allowed_tools=["read_enterprise_policy"],
        ),
    )
    return plane


def test_langgraph_vertical_slice_runs_and_verifies() -> None:
    """Run an authorized task through the governed LangGraph graph."""
    plane = _control_plane()

    def model_caller(model, messages):
        assert model == "approved-fast-chat"
        assert messages[-1]["content"] == "Summarize public policy"
        return "The policy requires authorization.", {
            "input_tokens": 8,
            "output_tokens": 5,
            "total_tokens": 13,
        }, 0.0004

    slice = LangGraphVerticalSlice(plane, model_caller)
    report = slice.run(
        "tenant-a",
        "agent-a",
        "Summarize public policy",
    )

    assert report["approval_status"] == "approved"
    assert report["model_output"] == (
        "The policy requires authorization."
    )
    assert report["verification"]["verified"] is True
    assert report["usage"]["total_tokens"] == 13


def test_langgraph_blocks_unallowlisted_tool() -> None:
    """Block graph execution when the agent lacks tool permission."""
    plane = ControlPlane()
    plane.register_agent(
        "tenant-a",
        AgentRegistration(
            agent_id="agent-a",
            role="analyst",
            allowed_tools=[],
        ),
    )

    def model_caller(model, messages):
        raise AssertionError("Model must not run.")

    slice = LangGraphVerticalSlice(plane, model_caller)
    report = slice.run(
        "tenant-a",
        "agent-a",
        "Summarize public policy",
    )

    assert report["approval_status"] == "blocked"
    assert report["verification"]["verified"] is False
    assert "not authorized" in report["error"]


def test_langgraph_blocks_pending_high_risk_action() -> None:
    """Keep high-impact actions pending human approval."""
    plane = _control_plane()

    def model_caller(model, messages):
        raise AssertionError("Model must not run before approval.")

    slice = LangGraphVerticalSlice(plane, model_caller)
    report = slice.run(
        "tenant-a",
        "agent-a",
        "Delete a production customer record",
    )

    assert report["approval_status"] == "pending"
    assert report["report"]["output"] == ""
    assert report["verification"]["verified"] is False


def test_langgraph_comparison_runs_both_model_roles() -> None:
    """Measure fast and reasoning demonstrations on the same task."""
    plane = _control_plane()
    seen_models: list[str] = []

    def model_caller(model, messages):
        seen_models.append(model)
        return "Verified answer", {
            "input_tokens": 10,
            "output_tokens": 4,
            "total_tokens": 14,
        }, 0.001

    slice = LangGraphVerticalSlice(plane, model_caller)
    comparison = slice.run_comparison(
        "tenant-a",
        "agent-a",
        "Summarize public policy",
    )

    assert seen_models == [
        "approved-fast-chat",
        "approved-reasoning-chat",
    ]
    assert comparison["comparison"]["fast_total_tokens"] == 14
    assert comparison["comparison"]["reasoning_total_tokens"] == 14


def test_langgraph_retrieves_from_portable_context_adapter() -> None:
    """Use framework-independent context without changing graph policy."""
    plane = _control_plane()

    class StubPortableContext:
        def search(
            self,
            tenant_id,
            agent_id,
            query,
            limit=10,
        ):
            assert tenant_id == "tenant-a"
            assert agent_id == "agent-a"
            assert query == "Summarize the enterprise policy"
            return [
                {
                    "content": "GraphRAG evidence",
                    "source": "policy-source",
                    "classification": "T1",
                }
            ]

    def model_caller(model, messages):
        assert "GraphRAG evidence" in messages[0]["content"]
        return "Grounded answer", {
            "input_tokens": 20,
            "output_tokens": 8,
            "total_tokens": 28,
        }, 0.002

    slice = LangGraphVerticalSlice(
        plane,
        model_caller,
        StubPortableContext(),
    )
    report = slice.run(
        "tenant-a",
        "agent-a",
        "Summarize the enterprise policy",
    )

    assert report["verification"]["verified"] is True


def test_graphrag_session_declares_tenant_scope() -> None:
    """Encode tenant and agent scope in the GraphRAG MCP session."""
    adapter = AgenticGraphRAGAdapter(
        "https://graphrag.example/mcp",
        cwd="/tmp/bazai",
    )
    encoded = adapter._encode_session(
        "tenant-a",
        "agent-a",
    )
    decoded = json.loads(
        base64.urlsafe_b64decode(encoded).decode("utf-8")
    )

    assert decoded["settings"]["project_id"] == "tenant-a"
    assert decoded["settings"]["agent_id"] == "agent-a"
    assert decoded["settings"]["scope_document_keys"] == (
        "tenant/tenant-a/"
    )
    assert decoded["settings"]["read_only"] is True


def test_langgraph_includes_calibrated_decision_evidence() -> None:
    """Add narrow calibrated decision intelligence to agent evidence."""
    plane = _control_plane()

    class StubDecisionEvaluator:
        def evaluate(self, request):
            assert request.instructions == "Is this a defect?"
            return DecisionEvaluation(
                noul=0.91,
                confidence=0.88,
                label="Yes",
                threshold=request.threshold,
            )

    def model_caller(model, messages):
        return "A grounded verified answer", {
            "input_tokens": 12,
            "output_tokens": 6,
            "total_tokens": 18,
        }, 0.001

    slice = LangGraphVerticalSlice(
        plane,
        model_caller,
        decision_evaluator=StubDecisionEvaluator(),
    )
    report = slice.run(
        "tenant-a",
        "agent-a",
        "Review the damaged item",
        decision_request=DecisionEvaluationRequest(
            input="The item arrived cracked.",
            instructions="Is this a defect?",
            threshold=0.5,
        ),
    )

    assert report["verification"]["verified"] is True
    assert report["report"]["decision"]["noul"] == 0.91
    assert report["report"]["decision"]["confidence"] == 0.88
    assert report["report"]["decision"]["label"] == "Yes"
