# BazAI Changelog

Notable Agent Paradise and BazAI changes are tracked here. This changelog
covers the application in `bazai_agent/`; it does not describe Swarms package
release history.

## Unreleased

### Added

- Governed control-plane APIs for tenant/agent identity, context
  classification and assembly, provider routing, approvals, verification,
  usage records, and audit evidence.
- Swarms, LangGraph, and OpenAI Agents execution paths, plus A2A/ACP
  interoperability and optional Agentic GraphRAG retrieval.
- OpenAI and Nebius provider validation and the module-based React/A2UI
  Agent Paradise workspace.
- Integration Manager, adapter contract, registry, scenario execution,
  timing metrics, and sanitized audit records.
- Tenant- and agent-scoped integration permissions and API endpoints for
  listing adapter health, running scenarios, and reading recent audit data.
- Google ADK 2.16 runtime backed by Nebius through a native ADK `BaseLlm`
  adapter. ADK text and function-tool calls are translated to Nebius chat
  completions without LiteLLM or a Gemini key.
- Waku Memory MCP tool discovery and search/store execution.
- GoModel-compatible chat gateway connector.
- Redis get/set/delete connector with tenant and agent key namespaces.
- Milvus vector search/insert connector with tenant and agent metadata.
- Agent Autoloop event, tell, and named-rule execution connector.
- Module-based Agent Paradise UI walkthroughs with separate credential
  fields for each integration.
- Per-request connector credentials that remain in browser memory, are not
  written to local storage, and are excluded from integration audit records.

### Changed

- Google ADK uses its own Nebius connector key, independent of the Nebius key
  used by the general model-provider controls.
- ADK runtime and task execution share the same adapter implementation.
- Nebius model, endpoint, and API-key configuration use `NEBIUS_MODEL`,
  `NEBIUS_BASE_URL`, and `NEBIUS_API_KEY`.

### Fixed

- Use Python-identifier agent names accepted by Google ADK.
- Create each in-memory ADK session before starting its runner, preventing
  `SessionNotFoundError`.
- Keep ADK credentials out of process-global environment mutation and
  require a Nebius key rather than falling back to an OpenAI or Gemini key.

### Verification

- Added stubbed tests for connector credential forwarding, ADK function-call
  translation, usage metrics, valid agent naming, and session initialization.
