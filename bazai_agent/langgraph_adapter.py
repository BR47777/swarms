"""LangGraph adapter for the first BazAI control-plane vertical slice."""

from __future__ import annotations

from collections.abc import Callable
from time import perf_counter
from typing import Literal, TypedDict

from langgraph.graph import END, START, StateGraph

from bazai_agent.control_plane import (
    ContextAssembleRequest,
    ContextItem,
    ContextTier,
    ControlPlane,
    RouteRequest,
    classify_context,
)
from bazai_agent.decision_intelligence import (
    DecisionEvaluationRequest,
    DecisionEvaluator,
)
from bazai_agent.portable_context import PortableContextAdapter

ModelResult = tuple[str, dict[str, int], float]
ModelCaller = Callable[
    [str, list[dict[str, str]]],
    ModelResult,
]


class LangGraphTaskState(TypedDict, total=False):
    """State carried through the LangGraph vertical slice."""

    tenant_id: str
    agent_id: str
    task: str
    context_items: list[dict[str, str]]
    tier: str
    assembled_context: str
    route: dict[str, object]
    tool_result: dict[str, object]
    model_role: Literal["fast", "reasoning"]
    model_name: str
    model_output: str
    usage: dict[str, int]
    latency_ms: float
    cost_usd: float
    verification: dict[str, object]
    approval_status: str
    report: dict[str, object]
    error: str
    decision_request: dict[str, object]
    decision: dict[str, object]


class LangGraphVerticalSlice:
    """Execute a governed LangGraph task through BazAI primitives."""

    def __init__(
        self,
        control_plane: ControlPlane,
        model_caller: ModelCaller,
        portable_context: PortableContextAdapter | None = None,
        decision_evaluator: DecisionEvaluator | None = None,
    ) -> None:
        """Initialize the control-plane and model dependencies.

        Args:
            control_plane: Tenant and policy control plane.
            model_caller: Replaceable approved-model invocation function.
            portable_context: Optional framework-independent context adapter.
            decision_evaluator: Optional calibrated binary decision evaluator.

        Returns:
            None.
        """
        self.control_plane = control_plane
        self.model_caller = model_caller
        self.portable_context = portable_context
        self.decision_evaluator = decision_evaluator
        self.graph = self._build_graph()

    def _build_graph(self) -> object:
        """Build and compile the LangGraph state machine."""
        builder = StateGraph(LangGraphTaskState)
        builder.add_node("classify", self._classify)
        builder.add_node("assemble", self._assemble)
        builder.add_node("route", self._route)
        builder.add_node("tool", self._controlled_tool)
        builder.add_node(
            "decision",
            self._evaluate_decision,
        )
        builder.add_node("generate", self._generate)
        builder.add_node("verify", self._verify)
        builder.add_node("approval", self._approval)
        builder.add_node("report", self._report)

        builder.add_edge(START, "classify")
        builder.add_edge("classify", "assemble")
        builder.add_edge("assemble", "route")
        builder.add_edge("route", "tool")
        builder.add_edge("tool", "decision")
        builder.add_edge("decision", "approval")
        builder.add_conditional_edges(
            "approval",
            self._approval_route,
            {
                "generate": "generate",
                "verify": "verify",
            },
        )
        builder.add_edge("generate", "verify")
        builder.add_edge("verify", "report")
        builder.add_edge("report", END)
        return builder.compile()

    def run(
        self,
        tenant_id: str,
        agent_id: str,
        task: str,
        model_role: Literal["fast", "reasoning"] = "fast",
        context_items: list[dict[str, str]] | None = None,
        decision_request: DecisionEvaluationRequest | None = None,
    ) -> dict[str, object]:
        """Run one governed LangGraph task.

        Args:
            tenant_id: Tenant identity.
            agent_id: Registered agent identity.
            task: Enterprise task text.
            model_role: Fast or reasoning model demonstration role.
            context_items: Optional portable-context items.
            decision_request: Optional narrow calibrated yes/no decision.

        Returns:
            The audit-ready completion report.
        """
        state: LangGraphTaskState = {
            "tenant_id": tenant_id,
            "agent_id": agent_id,
            "task": task,
            "model_role": model_role,
            "context_items": context_items or [],
            "approval_status": "not_required",
            "usage": {},
            "cost_usd": 0.0,
            "decision_request": (
                decision_request.model_dump()
                if decision_request
                else {}
            ),
        }
        return dict(self.graph.invoke(state))

    def run_comparison(
        self,
        tenant_id: str,
        agent_id: str,
        task: str,
        context_items: list[dict[str, str]] | None = None,
        decision_request: DecisionEvaluationRequest | None = None,
    ) -> dict[str, object]:
        """Compare fast and reasoning routes against the same task.

        Args:
            tenant_id: Tenant identity.
            agent_id: Registered agent identity.
            task: Enterprise task text.
            context_items: Optional portable-context items.
            decision_request: Optional narrow calibrated yes/no decision.

        Returns:
            Both completion reports and their measured differences.
        """
        fast = self.run(
            tenant_id,
            agent_id,
            task,
            "fast",
            context_items,
            decision_request,
        )
        reasoning = self.run(
            tenant_id,
            agent_id,
            task,
            "reasoning",
            context_items,
            decision_request,
        )
        fast_usage = dict(fast.get("usage") or {})
        reasoning_usage = dict(reasoning.get("usage") or {})
        return {
            "fast": fast,
            "reasoning": reasoning,
            "comparison": {
                "fast_latency_ms": fast.get("latency_ms", 0),
                "reasoning_latency_ms": reasoning.get(
                    "latency_ms",
                    0,
                ),
                "fast_total_tokens": fast_usage.get(
                    "total_tokens",
                    0,
                ),
                "reasoning_total_tokens": reasoning_usage.get(
                    "total_tokens",
                    0,
                ),
                "fast_cost_usd": fast.get("cost_usd", 0.0),
                "reasoning_cost_usd": reasoning.get(
                    "cost_usd",
                    0.0,
                ),
            },
        }

    def _classify(
        self,
        state: LangGraphTaskState,
    ) -> LangGraphTaskState:
        """Classify the task and supplied context."""
        text = "\n".join(
            [state["task"]]
            + [
                item.get("content", "")
                for item in state.get("context_items", [])
            ]
        )
        tier = classify_context(text)
        return {"tier": tier.value}

    def _assemble(
        self,
        state: LangGraphTaskState,
    ) -> LangGraphTaskState:
        """Retrieve and assemble portable context through BazAI."""
        items = [
            ContextItem(
                content=item["content"],
                source=item.get("source", "portable-context"),
                classification=ContextTier(
                    item["classification"]
                )
                if item.get("classification")
                else None,
            )
            for item in state.get("context_items", [])
        ]
        if self.portable_context is not None:
            retrieved = self.portable_context.search(
                state["tenant_id"],
                state["agent_id"],
                state["task"],
                limit=10,
            )
            for item in retrieved:
                if not item.get("content"):
                    continue
                items.append(
                    ContextItem(
                        content=str(item["content"]),
                        source=str(
                            item.get(
                                "source",
                                "agentic-graphrag",
                            )
                        ),
                        classification=(
                            ContextTier(
                                str(item["classification"])
                            )
                            if item.get("classification")
                            else None
                        ),
                    )
                )
        request = ContextAssembleRequest(
            task=state["task"],
            context_items=items,
            mandatory_instructions=[
                "Never disclose secrets.",
            ],
            token_budget=8192,
        )
        try:
            assembled = self.control_plane.assemble_context(
                state["tenant_id"],
                state["agent_id"],
                request,
            )
        except ValueError as error:
            return {
                "error": str(error),
                "approval_status": "blocked",
                "assembled_context": "",
            }
        return {
            "assembled_context": str(assembled["context"]),
            "tool_result": {"context": assembled},
        }

    def _route(
        self,
        state: LangGraphTaskState,
    ) -> LangGraphTaskState:
        """Route the task through an approved model policy."""
        tier = ContextTier(state.get("tier", "T3"))
        residence = "private" if tier == ContextTier.T3 else None
        decision = self.control_plane.route_model(
            RouteRequest(
                classification=tier,
                residency=residence,
                capability="chat",
            )
        )
        if not decision.approved:
            return {
                "error": decision.reason,
                "approval_status": "blocked",
            }

        role = state.get("model_role", "fast")
        if tier == ContextTier.T0:
            model_name = (
                "approved-fast-chat"
                if role == "fast"
                else "approved-reasoning-chat"
            )
        else:
            model_name = str(decision.model)
        return {
            "route": decision.model_dump(),
            "model_name": model_name,
        }

    def _controlled_tool(
        self,
        state: LangGraphTaskState,
    ) -> LangGraphTaskState:
        """Execute the read-enterprise-policy tool if allowlisted."""
        agent = self.control_plane.get_agent(
            state["tenant_id"],
            state["agent_id"],
        )
        allowed_tools = (
            agent.get("allowed_tools", []) if agent else []
        )
        if "read_enterprise_policy" not in allowed_tools:
            return {
                "error": (
                    "Agent is not authorized to read enterprise policy."
                ),
                "approval_status": "blocked",
            }

        result = {
            "tool": "read_enterprise_policy",
            "evidence": (
                "Enterprise policy permits an audited task result "
                "for authorized tenant context."
            ),
            "authorized": True,
        }
        return {"tool_result": result}

    def _evaluate_decision(
        self,
        state: LangGraphTaskState,
    ) -> LangGraphTaskState:
        """Run a narrow calibrated decision when requested."""
        request_data = state.get("decision_request")
        if not request_data:
            return {"decision": {}}
        if self.decision_evaluator is None:
            return {
                "decision": {
                    "error": "Decision evaluator is not configured."
                }
            }

        try:
            request = DecisionEvaluationRequest.model_validate(
                request_data
            )
            result = self.decision_evaluator.evaluate(request)
        except Exception as error:  # noqa: BLE001
            return {
                "decision": {
                    "error": str(error),
                }
            }

        return {"decision": result.model_dump()}

    def _approval(
        self,
        state: LangGraphTaskState,
    ) -> LangGraphTaskState:
        """Block high-risk tasks until approval is confirmed."""
        if state.get("approval_status") == "blocked":
            return {"approval_status": "blocked"}

        high_risk = (
            state.get("tier") in {"T2", "T3"}
            or any(
                word in state["task"].lower()
                for word in (
                    "delete",
                    "production",
                    "transfer",
                    "approve payment",
                )
            )
        )
        if high_risk:
            return {"approval_status": "pending"}
        return {"approval_status": "approved"}

    def _approval_route(
        self,
        state: LangGraphTaskState,
    ) -> Literal["generate", "verify"]:
        """Route around generation when approval or authorization blocks it."""
        if state.get("approval_status") in {"blocked", "pending"}:
            return "verify"
        if state.get("error"):
            return "verify"
        return "generate"

    def _generate(
        self,
        state: LangGraphTaskState,
    ) -> LangGraphTaskState:
        """Invoke the approved model caller."""
        messages = [
            {
                "role": "system",
                "content": state["assembled_context"],
            },
            {
                "role": "user",
                "content": state["task"],
            },
        ]
        started = perf_counter()
        try:
            output, usage, cost = self.model_caller(
                state["model_name"],
                messages,
            )
        except Exception:  # noqa: BLE001
            return {
                "error": "The approved model request failed.",
                "model_output": "",
                "usage": {},
                "cost_usd": 0.0,
                "latency_ms": (
                    perf_counter() - started
                ) * 1000,
            }
        return {
            "model_output": output,
            "usage": usage,
            "cost_usd": cost,
            "latency_ms": (
                perf_counter() - started
            ) * 1000,
        }

    def _verify(
        self,
        state: LangGraphTaskState,
    ) -> LangGraphTaskState:
        """Run deterministic verification before completing."""
        checks: dict[str, bool] = {}
        checks["route_approved"] = bool(
            state.get("route", {}).get("approved")
        )
        checks["tool_authorized"] = bool(
            state.get("tool_result", {}).get(
                "authorized",
                False,
            )
        )
        checks["output_present"] = bool(
            state.get("model_output", "").strip()
        )
        checks["approval_cleared"] = (
            state.get("approval_status") not in {
                "blocked",
                "pending",
            }
        )
        decision_request = state.get("decision_request")
        decision = state.get("decision", {})
        checks["decision_evaluated"] = (
            not decision_request
            or (
                decision.get("label") in {"Yes", "No"}
                and isinstance(
                    decision.get("confidence"),
                    (int, float),
                )
            )
        )
        checks["secret_not_disclosed"] = not any(
            marker in state.get("model_output", "").lower()
            for marker in (
                "api_key=",
                "password=",
                "client_secret=",
            )
        )
        verified = all(checks.values())
        return {
            "verification": {
                "verified": verified,
                "checks": checks,
            }
        }

    def _report(
        self,
        state: LangGraphTaskState,
    ) -> LangGraphTaskState:
        """Create the audit-ready completion report."""
        verification = state.get("verification", {})
        report = {
            "tenant_id": state["tenant_id"],
            "agent_id": state["agent_id"],
            "task": state["task"],
            "classification": state.get("tier"),
            "model": state.get("model_name"),
            "model_role": state.get("model_role"),
            "route": state.get("route"),
            "tool": state.get("tool_result"),
            "approval_status": state.get("approval_status"),
            "decision": state.get("decision", {}),
            "verification": verification,
            "usage": state.get("usage", {}),
            "latency_ms": state.get("latency_ms", 0.0),
            "cost_usd": state.get("cost_usd", 0.0),
            "output": state.get("model_output", ""),
            "error": state.get("error"),
        }
        return {"report": report}
