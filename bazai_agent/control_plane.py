"""Framework-neutral BazAI control-plane primitives."""

from __future__ import annotations

import re
from enum import Enum
from threading import Lock
from typing import Any
from uuid import uuid4

from pydantic import BaseModel, Field, field_validator


class ContextTier(str, Enum):
    """Data sensitivity tiers supported by the control plane."""

    T0 = "T0"
    T1 = "T1"
    T2 = "T2"
    T3 = "T3"


class ContextItem(BaseModel):
    """One tenant-scoped context item."""

    content: str = Field(min_length=1, max_length=100_000)
    source: str = Field(min_length=1, max_length=500)
    classification: ContextTier | None = None


class ContextAssembleRequest(BaseModel):
    """Validate a context assembly request."""

    task: str = Field(min_length=1, max_length=10_000)
    context_items: list[ContextItem] = Field(default_factory=list)
    mandatory_instructions: list[str] = Field(default_factory=list)
    token_budget: int = Field(default=8192, ge=256, le=1_000_000)

    @field_validator("task")
    @classmethod
    def reject_blank_task(cls, task: str) -> str:
        """Reject blank task text."""
        if not task.strip():
            raise ValueError("Task must not contain only whitespace.")
        return task.strip()


class ContextSearchRequest(BaseModel):
    """Validate a framework-independent memory search."""

    query: str = Field(min_length=1, max_length=10_000)
    limit: int = Field(default=10, ge=1, le=100)


class RouteRequest(BaseModel):
    """Validate a context-aware model route request."""

    classification: ContextTier
    residency: str | None = None
    capability: str = Field(default="chat", max_length=100)


class RouteDecision(BaseModel):
    """Describe an approved or rejected model route."""

    approved: bool
    tier: ContextTier
    model: str | None = None
    provider: str | None = None
    region: str | None = None
    reason: str


class ApprovalRequest(BaseModel):
    """Validate a human approval request."""

    action: str = Field(min_length=1, max_length=5_000)
    reason: str = Field(min_length=1, max_length=5_000)


class AgentRegistration(BaseModel):
    """Register one tenant-scoped agent identity."""

    agent_id: str = Field(min_length=1, max_length=200)
    role: str = Field(min_length=1, max_length=200)
    allowed_tools: list[str] = Field(default_factory=list)
    permissions: list[str] = Field(default_factory=list)


class GenerateRequest(BaseModel):
    """Validate a governed model generation request."""

    model: str | None = None
    messages: list[dict[str, str]]
    temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    max_tokens: int | None = Field(default=None, ge=1, le=1_000_000)
    classification: ContextTier = ContextTier.T3


class AuthorizationRequest(BaseModel):
    """Validate an agent authorization decision."""

    permission: str = Field(min_length=1, max_length=200)
    resource: str = Field(min_length=1, max_length=500)


T3_MARKERS = re.compile(
    r"(?i)(api[_ -]?key|password|secret|credential|token|"
    r"private[_ -]?key|ssn|social security)"
)
T2_MARKERS = re.compile(
    r"(?i)(customer|confidential|private record|personal data)"
)
T1_MARKERS = re.compile(
    r"(?i)(internal|proprietary|employee)"
)


def classify_context(text: str) -> ContextTier:
    """Classify context deterministically; unknown data fails closed."""
    if not text.strip():
        return ContextTier.T3
    if T3_MARKERS.search(text):
        return ContextTier.T3
    if T2_MARKERS.search(text):
        return ContextTier.T2
    if T1_MARKERS.search(text):
        return ContextTier.T1
    return ContextTier.T0


class ControlPlane:
    """Maintain small in-process stores for the initial control plane."""

    def __init__(self) -> None:
        """Initialize tenant-scoped stores."""
        self._lock = Lock()
        self._memory: dict[
            tuple[str, str], list[dict[str, Any]]
        ] = {}
        self._agents: dict[
            tuple[str, str], dict[str, Any]
        ] = {}
        self._approvals: dict[
            tuple[str, str], dict[str, Any]
        ] = {}
        self._usage: dict[
            tuple[str, str], dict[str, Any]
        ] = {}

    def register_agent(
        self,
        tenant_id: str,
        registration: AgentRegistration,
    ) -> dict[str, Any]:
        """Register an agent without permitting cross-tenant access."""
        key = (tenant_id, registration.agent_id)
        record = registration.model_dump()
        with self._lock:
            self._agents[key] = record
        return record

    def get_agent(
        self,
        tenant_id: str,
        agent_id: str,
    ) -> dict[str, Any] | None:
        """Return an agent registration in the same tenant."""
        with self._lock:
            return self._agents.get((tenant_id, agent_id))

    def authorize(
        self,
        tenant_id: str,
        agent_id: str,
        permission: str,
        resource: str,
    ) -> dict[str, Any]:
        """Authorize one scoped agent action with fail-closed defaults."""
        registration = self.get_agent(tenant_id, agent_id)
        if registration is None:
            return {
                "approved": False,
                "reason": "Agent is not registered.",
            }

        granted = set(
            registration.get("permissions", [])
        )
        granted.update(
            f"tool:{tool}"
            for tool in registration.get("allowed_tools", [])
        )
        if permission not in granted and "*" not in granted:
            return {
                "approved": False,
                "reason": "Permission is not assigned to the agent.",
            }

        scope_prefix = f"tenant/{tenant_id}/"
        if resource and not (
            resource.startswith(scope_prefix)
            or resource == "*"
        ):
            return {
                "approved": False,
                "reason": "Resource is outside the tenant scope.",
            }

        return {
            "approved": True,
            "tenant_id": tenant_id,
            "agent_id": agent_id,
            "permission": permission,
            "resource": resource,
            "reason": "Authorization granted.",
        }

    def assemble_context(
        self,
        tenant_id: str,
        agent_id: str,
        request: ContextAssembleRequest,
    ) -> dict[str, Any]:
        """Assemble authorized, deduplicated context."""
        seen: set[str] = set()
        approved: list[dict[str, Any]] = []
        highest = ContextTier.T0

        for item in request.context_items:
            normalized = item.content.strip()
            if normalized in seen:
                continue
            seen.add(normalized)
            tier = item.classification or classify_context(normalized)
            if _tier_rank(tier) > _tier_rank(highest):
                highest = tier
            approved.append(
                {
                    "content": normalized,
                    "source": item.source,
                    "classification": tier.value,
                }
            )

        mandatory = list(dict.fromkeys(request.mandatory_instructions))
        mandatory_text = "\n".join(
            instruction.strip()
            for instruction in mandatory
            if instruction.strip()
        )
        context_text = "\n\n".join(
            f"[{item['classification']}] {item['source']}: "
            f"{item['content']}"
            for item in approved
        )
        assembled = "\n\n".join(
            part
            for part in (mandatory_text, context_text)
            if part
        )

        before = _estimate_tokens(request.task) + _estimate_tokens(
            "\n".join(
                item.content for item in request.context_items
            )
        )
        after = _estimate_tokens(
            request.task
        ) + _estimate_tokens(assembled)
        if after > request.token_budget:
            raise ValueError(
                "Optimized context exceeds the mandatory token budget."
            )

        return {
            "tenant_id": tenant_id,
            "agent_id": agent_id,
            "classification": highest.value,
            "context": assembled,
            "provenance": [
                {
                    "source": item["source"],
                    "classification": item["classification"],
                }
                for item in approved
            ],
            "mandatory_instructions": mandatory,
            "tokens": {
                "before": before,
                "after": after,
            },
        }

    def search_memory(
        self,
        tenant_id: str,
        agent_id: str,
        request: ContextSearchRequest,
    ) -> list[dict[str, Any]]:
        """Search only memory owned by the tenant and agent."""
        if self.get_agent(tenant_id, agent_id) is None:
            raise PermissionError("Agent is not registered.")

        query = request.query.lower()
        with self._lock:
            entries = list(
                self._memory.get((tenant_id, agent_id), [])
            )
        matches = [
            entry
            for entry in entries
            if query in entry["content"].lower()
        ]
        return matches[: request.limit]

    def route_model(
        self,
        request: RouteRequest,
    ) -> RouteDecision:
        """Return a deterministic policy-approved route."""
        if request.residency not in (None, "private"):
            return RouteDecision(
                approved=False,
                tier=request.classification,
                reason="Requested residency is not approved.",
            )
        if request.classification == ContextTier.T3:
            if request.residency != "private":
                return RouteDecision(
                    approved=False,
                    tier=request.classification,
                    reason="T3 context requires a private route.",
                )
            return RouteDecision(
                approved=True,
                tier=request.classification,
                model="approved-private-chat",
                provider="private",
                region="approved-region",
                reason="Private route satisfies T3 policy.",
            )
        if request.classification == ContextTier.T2:
            return RouteDecision(
                approved=True,
                tier=request.classification,
                model="approved-confidential-chat",
                provider="enterprise",
                region="approved-region",
                reason="Enterprise route satisfies T2 policy.",
            )
        if request.classification == ContextTier.T1:
            return RouteDecision(
                approved=True,
                tier=request.classification,
                model="approved-internal-chat",
                provider="enterprise",
                region="approved-region",
                reason="Enterprise route satisfies T1 policy.",
            )
        return RouteDecision(
            approved=True,
            tier=ContextTier.T0,
            model="approved-public-chat",
            provider="hosted",
            region="approved-region",
            reason="Hosted route satisfies T0 policy.",
        )

    def create_approval(
        self,
        tenant_id: str,
        agent_id: str,
        request: ApprovalRequest,
    ) -> dict[str, Any]:
        """Create a pending human approval record."""
        approval_id = str(uuid4())
        record = {
            "approval_id": approval_id,
            "tenant_id": tenant_id,
            "agent_id": agent_id,
            "action": request.action,
            "reason": request.reason,
            "status": "pending",
        }
        with self._lock:
            self._approvals[(tenant_id, approval_id)] = record
        return record

    def get_approval(
        self,
        tenant_id: str,
        approval_id: str,
    ) -> dict[str, Any] | None:
        """Return an approval only inside its tenant."""
        with self._lock:
            return self._approvals.get((tenant_id, approval_id))

    def record_usage(
        self,
        tenant_id: str,
        agent_id: str,
        request_id: str,
        usage: dict[str, Any],
    ) -> dict[str, Any]:
        """Record tenant-scoped usage and return its audit view."""
        record = {
            "request_id": request_id,
            "tenant_id": tenant_id,
            "agent_id": agent_id,
            "usage": usage,
        }
        with self._lock:
            self._usage[(tenant_id, request_id)] = record
        return record

    def get_usage(
        self,
        tenant_id: str,
        request_id: str,
    ) -> dict[str, Any] | None:
        """Return usage only within the matching tenant."""
        with self._lock:
            return self._usage.get((tenant_id, request_id))


def _tier_rank(tier: ContextTier) -> int:
    """Return an ordering rank for context tiers."""
    return {
        ContextTier.T0: 0,
        ContextTier.T1: 1,
        ContextTier.T2: 2,
        ContextTier.T3: 3,
    }[tier]


def _estimate_tokens(text: str) -> int:
    """Estimate tokens without introducing a provider-specific tokenizer."""
    if not text:
        return 0
    return max(1, len(text) // 4)
