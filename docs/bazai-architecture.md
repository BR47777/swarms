# BazAI Architecture

## System purpose

BazAI is an enterprise intelligence and trust control plane for autonomous
agents. It separates agent execution from governance:

- Agent frameworks execute tasks.
- BazAI authorizes context and tool access.
- BazAI chooses approved models and providers.
- BazAI validates evidence and risk.
- BazAI records correlation, usage, approval, and verification information.

The architecture is framework-independent. LangGraph is the first stateful
execution implementation, while Swarms and OpenAI Agents SDK remain supported
execution engines.

## Responsibility boundaries

```mermaid
flowchart LR
    UI[Google A2UI Workspace or API Client] --> GW[BazAI Agent Gateway]
    GW --> CP[Context and Governance Gateway]
    CP --> IAM[Tenant and Agent Identity]
    CP --> PC[Policy and Classification]
    CP --> CT[Context Assembly]
    CP --> RT[Model Routing]
    CT --> CM[Portable Context]
    CM --> GR[Agentic GraphRAG MCP]
    RT --> LG[Primary LLM Gateway]
    RT --> NE[Nebius OpenAI-compatible API]
    CP --> AP[Human Approval]
    CP --> VF[Verification Engine]
    CP --> OB[Observability and Usage]
    GW --> LGF[LangGraph Adapter]
    GW --> SW[Swarms Adapter]
    GW --> OA[OpenAI Agents SDK Adapter]
```

The gateway owns policy decisions. Execution adapters should contain framework
logic only. They must not infer authorization or call unapproved providers
directly.

## Processing pipeline

1. Authenticate the control-plane caller.
2. Validate tenant and agent identity.
3. Register or verify the agent and tool allowlist.
4. Classify task and context deterministically.
5. Retrieve only tenant-authorized portable context.
6. Deduplicate and assemble context within a token budget.
7. Select an approved model route.
8. Execute through a framework adapter.
9. Validate tool parameters and permissions.
10. Run a narrow calibrated decision where requested.
11. Verify output and workflow evidence.
12. Pause for approval when risk is high.
13. Produce a correlated audit report.

## Data classification

| Tier | Meaning | Default routing |
|---|---|---|
| T0 | Public or clearly public-facing | Hosted or Nebius public route |
| T1 | Internal but non-confidential | Approved internal provider |
| T2 | Confidential or customer data | Approved enterprise provider |
| T3 | Restricted, secret, credential, or highly sensitive | Private or isolated infrastructure only |

Unknown data fails closed at T3. A user cannot downgrade context with routing
parameters. Provider failover must preserve the same or stronger policy tier.
The current repository stores policy decisions and usage in memory for
development; production requires PostgreSQL or an equivalent durable store.

## LangGraph vertical slice

The current `/v1/workflows/langgraph/run` graph performs these nodes:

```mermaid
flowchart TD
    A[Task and Identity] --> B[Classify]
    B --> C[Assemble Portable Context]
    C --> D[Select Approved Route]
    D --> E[Validate Controlled Tool]
    E --> F[Optional Calibrated Decision]
    F --> G[Approval Gate]
    G -->|Approved| H[Generate Result]
    G -->|Pending or Blocked| I[Skip Model Generation]
    H --> J[Deterministic Verification]
    I --> J
    J --> K[Audit Completion Report]
```

The verification node checks route approval, tool authorization, output
presence, approval state, secret disclosure patterns, and optional decision
output shape.

## Agent workspace

The browser workspace is a React renderer for Google A2UI. FastAPI serves the
compiled frontend and exposes `/v1/ui/surface`, a versioned A2UI component
surface for the task, model profile, and optional decision inputs. The UI
registers the tenant-scoped agent before each run, then renders the LangGraph
report as execution evidence.

The Connection page validates OpenAI and Nebius API keys through provider
model-list endpoints. Keys entered in the UI remain in page memory, are never
written to local storage, and are sent in request headers only when validating
or running a task. The UI requires successful validation for the selected
provider before enabling agent runs. OpenAI is the default public T0 provider;
a supplied Nebius key can provide T0 fallback. T1-T3 tasks never use these
direct public keys and still require an approved enterprise/private gateway.
Use HTTPS whenever credentials are entered in the browser.

Build the frontend before starting FastAPI:

```bash
cd bazai_agent/ui
npm ci
npm run build
```

For frontend development, run the API on port 8000 and launch `npm run dev`
from the UI directory; the Vite server proxies control-plane requests.

## Portable context and Agentic GraphRAG

Agentic GraphRAG is a context retrieval and evidence adapter. It is not the
authorization system and it is not the model gateway.

Its MCP scope declaration includes:

- Tenant project identity
- Trusted agent identity
- Read-only access
- Document-key scope

The GraphRAG adapter should receive an explicit tenant folder or project
scope such as `tenant/<tenant-id>/`. BazAI validates tenant and agent identity
before opening or calling the adapter.

GraphRAG evidence can include exact passages, document provenance, entity
relationships, conversation history, and decision traces. BazAI records which
evidence was assembled rather than treating retrieved text as automatically
authorized.

## Model routing

Current provider priority:

1. Configured BazAI primary LLM gateway
2. Nebius for approved public chat fallback
3. Gemini Decision 1 or Nebius for optional narrow binary decisions

Nebius uses the OpenAI-compatible endpoint:

```text
https://api.tokenfactory.us-north1.nebius.com/v1/
```

Its default model is `zai-org/GLM-5.4`. Gemini remains a fallback for
calibrated decision judgments because it exposes the dedicated Decisions API
surface.

Provider fallback must stop if the route classification becomes stronger or
provider residency cannot be proved.

## Security controls

- No direct framework bypass of the control plane
- Tenant and agent scoped identity
- Tool allowlists
- T0-T3 classification
- Secret detection
- Human approval for high-risk actions
- Mandatory context protection
- No cache entries for failed or incomplete responses
- No sensitive prompts or credentials in ordinary logs
- Correlation IDs for usage and audit records

## Recommended production infrastructure

| Concern | Initial choice |
|---|---|
| Control API | FastAPI on Kubernetes or managed containers |
| Tenant and policy state | PostgreSQL |
| Short-lived state | Redis |
| Structured evidence | Agentic GraphRAG over Neo4j or FalkorDB |
| Vector retrieval | Existing vector infrastructure, then Milvus or Weaviate |
| Model connectivity | Bifrost or an evaluated replaceable gateway |
| Telemetry | OpenTelemetry, structured logs, metrics, and traces |
| Secrets | Managed secret store |
| Approval workflow | Durable queue and auditable approval service |

These services should be introduced only when their measurable scale,
reliability, or residency requirements justify them.
