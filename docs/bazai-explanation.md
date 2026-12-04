# How BazAI Works

## For executives

BazAI provides one governed place to deploy agents across an organization.
It helps leadership answer six operational questions:

- Which agent is performing this work?
- Which tenant and user owns the work?
- Which information was permitted into the model?
- Which model and provider received the request?
- Was the result checked?
- Was the action approved if it was high risk?

BazAI does not replace the agent framework. It adds an enterprise control
layer around the framework, with policy, context, provider routing, evidence,
and auditability.

## For application engineers

A framework such as LangGraph or Swarms builds and runs the agent. BazAI
provides APIs around that agent:

```text
Agent task
  -> Register and authenticate agent
  -> Assemble authorized context
  -> Route approved model
  -> Execute framework workflow
  -> Validate tool and output
  -> Apply approval policy
  -> Return verified report
```

Framework-specific code stays in an adapter. Shared authorization, memory,
provider routing, classification, and audit logic stays in BazAI.

The Agent Paradise workspace also exposes module-based connector scenarios.
Each scenario is registered, authorized for the current tenant and agent, and
run through an adapter. Google ADK 2.16 uses a native Nebius model adapter;
Waku MCP, GoModel, Redis, Milvus, and Agent Autoloop have separate connectors.
Their credentials are entered independently, sent per request, and not saved
to browser storage. These connector scenarios are distinct from the governed
LangGraph workflow and do not bypass its policy checks.

## For security teams

BazAI uses deterministic enforcement rather than asking an LLM to decide
whether it is allowed to access data.

- Tenant and agent identity come from control-plane headers.
- Tool access is checked against an agent allowlist.
- Context has explicit T0-T3 classification.
- T3 context cannot use a public hosted route.
- Retrieval scope is enforced outside the model.
- High-risk actions pause for human approval.
- Verification is deterministic before optional model judgments.
- Provider fallback cannot silently weaken policy.
- Connector credentials are request-scoped and omitted from audit records.
- Connector execution requires an explicit per-integration agent permission.

The control API is intended to be behind enterprise authentication, TLS,
network policy, and managed secrets in production.

## For model and platform teams

The model orchestration path supports:

- A primary LLM gateway
- A public Nebius fallback
- Fast or reasoning model roles
- Provider usage and latency metadata
- Correlated usage records
- Narrow calibrated binary decisions
- Evidence about route and verification decisions

The current provider configuration gives BazAI two independent capabilities:

| Provider | Use |
|---|---|
| Bifrost or another gateway | Primary governed model connectivity |
| Nebius GLM-5.4 | Public T0 chat fallback and optional decision judgment |
| Gemini Decision 1 | Calibrated yes/no judgment fallback |

The provider decision is separate from the context decision. A permitted
model route must still receive context assembled by BazAI.

Google ADK uses Nebius through a custom ADK `BaseLlm`; it does not use
LiteLLM or require a Gemini key. The ADK connector enables retry policy,
function-tool translation, in-memory session initialization, and provider
usage capture. Gemini remains optional only for the separate decision
fallback.

The connector modules support Waku MCP search/store, GoModel chat-completion
requests, Redis get/set/delete under tenant-agent namespaces, Milvus
search/insert with tenant-agent metadata, and Agent Autoloop events, messages,
and named rule runs. Configure a separate credential for each connector.

## For end users

A BazAI request can return more than a generated answer. The completion report
includes:

- Tenant and agent identity
- Task classification
- Model and provider route
- Controlled-tool evidence
- Approval state
- Deterministic verification checks
- Usage and latency
- Final output or a safe blocker

If the task is pending approval or fails verification, BazAI does not present
it as a completed authorized result.

## Baseline and measurement

Do not claim quality, cost, or token improvements without measurements.
Compare BazAI against the current framework-only baseline using:

- Input tokens per completed task
- Output tokens per completed task
- Cost per successful task
- Total request latency
- Context retrieval relevance
- Cache hit ratio
- Provider fallback rate
- Policy rejection rate
- Tool authorization failures
- Approval and escalation rates
- Verification precision and recall

The first implementation provides the instrumentation surfaces but should not
claim measured production outcomes until real traffic establishes baselines.
