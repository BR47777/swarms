# BazAI Initial Specification

## Scope

Phase 1 establishes the BazAI control plane in the existing
bazai_agent application. Agent frameworks remain execution
engines. BazAI owns tenant identity, context classification,
policy decisions, model routing, usage records, and approvals.

## FR-01: Framework independence

Purpose: Keep shared governance independent of Swarms, OpenAI Agents
SDK, LangGraph, or future adapters.

Inputs: Agent identity, tenant identity, task, and context items.

Outputs: Framework-neutral context and routing decisions.

Business rules:

- Framework-specific code must not implement authorization or
  cross-tenant memory policy.
- A framework adapter may execute only a route approved by BazAI.

Security requirements: Tenant and agent identity are mandatory.

Error behavior: A missing tenant or agent identity returns HTTP 422.

Acceptance criteria:

- Context assembly exposes tenant-scoped results.
- The Swarms and OpenAI Agents adapters remain execution-only.

## FR-02: Context classification

Purpose: Deterministically classify submitted context.

Inputs: Task text and context items.

Outputs: T0, T1, T2, or T3 classification plus policy evidence.

Business rules:

- T3 is selected for credentials, secrets, or restricted records.
- T2 is selected for confidential or customer data.
- T1 is selected for internal data.
- T0 is selected for public data.
- Unknown classification defaults to T3.

Security requirements: Classification must not be performed by an
LLM. Secret-like patterns must not be logged.

Error behavior: Unclassified or ambiguous input is T3.

Acceptance criteria:

- A password or API-key marker is classified T3.
- An internal-marked item is T1.
- Public text is T0.

## FR-03: Context retrieval and memory

Purpose: Return only tenant-authorized memory and context.

Inputs: Tenant, agent, task, and optional search filters.

Outputs: Authorized context items with source provenance.

Business rules:

- Retrieval is filtered by tenant and agent authorization.
- Cross-tenant retrieval is always rejected.
- Memory entries contain classification and source metadata.

Security requirements: Retrieval must fail closed.

Error behavior: Unauthorized or missing scope returns HTTP 403.

Acceptance criteria:

- Agent A cannot retrieve tenant B memory.
- Search responses contain only authorized entries.

## FR-04: Context optimization and token budgets

Purpose: Assemble relevant context within a caller-provided budget.

Inputs: Task, context items, mandatory instructions, token budget.

Outputs: Optimized context, token counts before and after, provenance.

Business rules:

- Mandatory instructions are never removed.
- Budget overflow is an explicit error rather than silent truncation.
- Duplicate context is removed before assembly.

Security requirements: Higher-classification context cannot be added
without a policy-approved route.

Acceptance criteria:

- Before and after token counts are recorded.
- Mandatory instructions remain in every assembly.

## FR-05: Context-aware model routing

Purpose: Select an approved model and region for a classification.

Inputs: Classification, task requirements, and residency.

Outputs: Model, provider, region, and policy decision.

Business rules:

- T3 is never routed to a public hosted endpoint.
- Unapproved failover is rejected.
- Unknown provider routes are rejected.

Acceptance criteria:

- T3 public-provider routes return HTTP 403.
- An approved private route is selected.

## FR-06: Provider gateway integration

Purpose: Route governed model requests through a replaceable gateway.

Inputs: Approved route, messages, and request metadata.

Outputs: Model response and provider usage metadata.

Business rules:

- No governed generate endpoint may call a provider directly.
- Failed model requests are never cached.
- Provider failures return a safe error.
- Nebius may serve only a T0 public route unless an organization adds
  a separately approved private or confidential route.
- Nebius fallback may not receive T2 or T3 context.
- Provider fallback preserves the original classification and correlation ID.

Acceptance criteria:

- Missing gateway configuration returns HTTP 503.
- Failed gateway requests do not create successful usage records.

## FR-07: Secure caching

Purpose: Cache only successful, policy-approved responses.

Inputs: Route, request fingerprint, and response.

Outputs: Cache hit metadata.

Business rules:

- T3 responses are not cached.
- Failed and incomplete responses are never cached.
- Cache entries are tenant-scoped.

Acceptance criteria:

- A cache hit reports cached true and cost zero.
- A failed request is not reusable as a cache hit.

## FR-08: Authentication and governance

Purpose: Authenticate callers and identify tenant and agent scope.

Inputs: Bearer credential, tenant header, and agent header.

Outputs: Authorized identity context.

Security requirements: The control API key is never returned or logged.

Acceptance criteria:

- Missing tenant or agent identity is rejected.
- Invalid control API credentials return HTTP 401.

## FR-09: Usage, cost and observability

Purpose: Provide correlated usage evidence.

Inputs: Request identifier and provider usage metadata.

Outputs: Usage and cost response.

Business rules:

- Every request receives a correlation identifier.
- Usage is tenant-scoped.

Acceptance criteria:

- Usage lookup returns only matching tenant usage.
- Generate responses include correlation ID and usage metadata.

## FR-10: Stateful workflow compatibility

Purpose: Preserve framework-neutral workflow checkpoints.

Inputs: Workflow, checkpoint, and state identity.

Outputs: Durable checkpoint metadata.

Business rules:

- BazAI owns shared context, not framework execution state.
- Checkpoint state is tenant-scoped.

Acceptance criteria:

- Phase 1 defines no framework-specific policy state.

## FR-11: Human approval and workflow resumption

Purpose: Gate high-risk or explicitly approval-required actions.

Inputs: Action, tenant, agent, and approver decision.

Outputs: Approval identifier and status.

Business rules:

- Approved status is required before gated execution.
- Rejected or pending approval blocks execution.

Acceptance criteria:

- An action cannot resume before approval.
- Approval and rejection preserve audit evidence.

## FR-12: Agent identity and tool permissions

Purpose: Register agents and their authorized capabilities.

Inputs: Agent identity, tenant, roles, and tool allowlist.

Outputs: Registered agent descriptor.

Business rules:

- Tool calls outside the allowlist are denied.
- Agent registration cannot grant cross-tenant access.

Acceptance criteria:

- Registration persists per tenant.
- Unauthorized tool names are rejected.

## FR-13: Audit logging and evidence

Purpose: Record policy, routing, approval, and usage decisions.

Inputs: Request, policy decision, and outcome.

Outputs: Correlation-linked audit evidence.

Security requirements: Prompts and secrets are excluded from ordinary
logs.

Acceptance criteria:

- Policy decisions include reason and route.
- Audit records do not contain control credentials.

## FR-14: Deterministic verification and risk review

Purpose: Verify security and routing with deterministic checks.

Inputs: Requests and execution evidence.

Outputs: Pass or fail verification result.

Business rules:

- Policy checks run before LLM judges.
- Repeated identical failed tool calls stop at five attempts.
- Human review is required for restricted or ambiguous decisions.

Acceptance criteria:

- Required policy checks pass before model generation.
- Tests have not been modified by the implementation.

## FR-15: Narrow decision intelligence

Purpose: Provide calibrated yes/no judgment for focused agent decisions.

Inputs: Subject text, binary instructions, optional yes/no descriptions,
and a configurable probability threshold.

Outputs: Probability, confidence, Yes or No label, and threshold.

Business rules:

- Decision intelligence is advisory and never authorizes access or policy.
- Deterministic policy and authorization run before decision evaluation.
- Missing credentials return HTTP 503.
- Provider or response failures return HTTP 502.
- Missing answers and invalid probability values are rejected.
- Nebius is evaluated first when configured.
- Gemini Decision 1 is used as the fallback provider.
- A decision result does not grant authorization or replace deterministic policy.

Security requirements: Gemini credentials remain server-side and are never
included in agent prompts, responses, or ordinary logs.

Acceptance criteria:

- A probability of 0.49 or lower returns No at a 0.5 threshold.
- A probability of 0.5 or higher returns Yes.
- Custom thresholds are reflected in the label.
- LangGraph agent reports contain calibrated decision evidence.
