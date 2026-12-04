"""Tests for the initial BazAI control-plane API."""

from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from bazai_agent import app as app_module
from bazai_agent.control_plane import classify_context

client = TestClient(app_module.app)
HEADERS = {
    "X-Tenant-ID": "tenant-a",
    "X-Agent-ID": "agent-a",
}


def test_control_identity_requires_tenant_and_agent() -> None:
    """Reject control requests without tenant and agent scope."""
    response = client.post(
        "/v1/context/assemble",
        json={"task": "Summarize public documentation"},
    )

    assert response.status_code == 422


def test_provider_validation_never_returns_submitted_keys(
    monkeypatch,
) -> None:
    """Validate both provider keys without including them in the response."""
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("NEBIUS_API_KEY", raising=False)
    checked: list[tuple[str, str, str | None]] = []

    def validate(provider, api_key, base_url=None):
        checked.append((provider, api_key, base_url))
        return {"valid": True, "message": "Credentials accepted."}

    monkeypatch.setattr(
        app_module,
        "_validate_provider_key",
        validate,
    )
    response = client.post(
        "/v1/providers/validate",
        headers={
            **HEADERS,
            "X-OpenAI-Api-Key": "openai-test-secret",
            "X-Nebius-Api-Key": "nebius-test-secret",
        },
    )

    assert response.status_code == 200
    assert response.json()["openai"]["valid"] is True
    assert response.json()["nebius"]["valid"] is True
    assert {entry[0] for entry in checked} == {"OpenAI", "Nebius"}
    assert "openai-test-secret" not in response.text
    assert "nebius-test-secret" not in response.text


def test_langgraph_run_uses_validated_openai_key(
    monkeypatch,
) -> None:
    """Run a public task through LangGraph with the selected provider key."""
    monkeypatch.delenv("BAZAI_CONTROL_API_KEY", raising=False)
    monkeypatch.delenv("BAZAI_LLM_GATEWAY_URL", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("NEBIUS_API_KEY", raising=False)
    registration = client.post(
        "/v1/agents/register",
        headers=HEADERS,
        json={
            "agent_id": "agent-a",
            "role": "analyst",
            "allowed_tools": ["read_enterprise_policy"],
        },
    )
    assert registration.status_code == 200
    calls = []

    def call_openai(
        model_name,
        messages,
        *,
        provider,
        openai_api_key,
        nebius_api_key,
    ):
        calls.append(
            (model_name, provider, openai_api_key, nebius_api_key)
        )
        return "Public policy summary.", {"total_tokens": 12}, 0.01

    monkeypatch.setattr(
        app_module,
        "_call_approved_gateway_model",
        call_openai,
    )
    response = client.post(
        "/v1/workflows/langgraph/run",
        headers={
            **HEADERS,
            "X-Model-Provider": "openai",
            "X-OpenAI-Api-Key": "openai-test-secret",
        },
        json={
            "task": "Summarize public documentation.",
            "model_role": "fast",
        },
    )

    assert response.status_code == 200
    assert calls == [
        (
            "approved-fast-chat",
            "openai",
            "openai-test-secret",
            None,
        )
    ]
    assert response.json()["report"]["output"] == (
        "Public policy summary."
    )
    assert response.json()["report"]["verification"]["verified"]
    assert "openai-test-secret" not in response.text


def test_public_provider_key_is_not_used_for_internal_route(
    monkeypatch,
) -> None:
    """Do not send internal-tier tasks to a direct public provider."""
    monkeypatch.delenv("BAZAI_LLM_GATEWAY_URL", raising=False)

    def fail_if_called(*args, **kwargs):
        raise AssertionError("OpenAI must not receive internal data.")

    monkeypatch.setattr(
        app_module,
        "_call_openai_model",
        fail_if_called,
    )
    with pytest.raises(RuntimeError, match="No approved model provider"):
        app_module._call_approved_gateway_model(
            "approved-internal-chat",
            [{"role": "user", "content": "Internal data"}],
            provider="openai",
            openai_api_key="openai-test-secret",
        )


def test_openai_public_failure_uses_nebius_fallback(
    monkeypatch,
) -> None:
    """Fall back to the supplied Nebius key after an OpenAI failure."""
    def fail_openai(*args, **kwargs):
        raise RuntimeError("openai unavailable")

    monkeypatch.setattr(
        app_module,
        "_call_openai_model",
        fail_openai,
    )
    fallback_calls = []

    def call_nebius(model_name, messages, api_key=None):
        fallback_calls.append((model_name, api_key))
        return "Nebius result.", {"total_tokens": 8}, 0.0

    monkeypatch.setattr(
        app_module,
        "_call_nebius_model",
        call_nebius,
    )

    result = app_module._call_approved_gateway_model(
        "approved-fast-chat",
        [{"role": "user", "content": "Public task"}],
        provider="openai",
        openai_api_key="openai-test-secret",
        nebius_api_key="nebius-test-secret",
    )

    assert result[0] == "Nebius result."
    assert fallback_calls == [
        ("approved-fast-chat", "nebius-test-secret")
    ]


def test_ui_surface_returns_a2ui_agent_form() -> None:
    """Expose the versioned A2UI surface and governed task inputs."""
    response = client.get("/v1/ui/surface")

    assert response.status_code == 200
    message = response.json()[0]
    surface = message["createSurface"]
    assert message["version"] == "v0.9"
    assert surface["surfaceId"] == "agent-workspace"
    assert surface["catalogId"].endswith(
        "/specification/v0_9/catalogs/basic/catalog.json"
    )
    components = response.json()[1]["updateComponents"]["components"]
    component_ids = {component["id"] for component in components}
    assert {
        "task",
        "model_role",
        "decision_question",
        "decision_input",
        "submit",
        "status",
    }.issubset(component_ids)


def test_classification_defaults_unknown_to_restricted() -> None:
    """Fail closed for secrets and ambiguous context."""
    assert classify_context("API key: test-secret").value == "T3"
    assert classify_context("Internal architecture").value == "T1"
    assert classify_context("Public documentation").value == "T0"
    assert classify_context("").value == "T3"


def test_context_assembly_preserves_mandatory_context() -> None:
    """Deduplicate context and preserve mandatory instructions."""
    response = client.post(
        "/v1/context/assemble",
        headers=HEADERS,
        json={
            "task": "Summarize the policy",
            "context_items": [
                {
                    "content": "Internal policy",
                    "source": "policy.md",
                    "classification": "T1",
                },
                {
                    "content": "Internal policy",
                    "source": "policy.md",
                },
            ],
            "mandatory_instructions": [
                "Never disclose secrets",
            ],
            "token_budget": 8192,
        },
    )

    assert response.status_code == 200
    body = response.json()
    assert body["classification"] == "T1"
    assert body["mandatory_instructions"] == [
        "Never disclose secrets"
    ]
    assert body["context"].count("Internal policy") == 1
    assert body["tokens"]["after"] <= 8192
    assert body["tokens"]["before"] >= 0


def test_context_budget_rejects_expensive_assembly() -> None:
    """Reject assembly instead of silently dropping mandatory context."""
    response = client.post(
        "/v1/context/assemble",
        headers=HEADERS,
        json={
            "task": "test",
            "context_items": [
                {
                    "content": "x" * 20_000,
                    "source": "oversized.txt",
                }
            ],
            "mandatory_instructions": [
                "Preserve this instruction"
            ],
            "token_budget": 256,
        },
    )

    assert response.status_code == 422
    assert "token budget" in response.json()["detail"]


def test_t3_requires_private_model_route() -> None:
    """Block T3 context from public hosted model routing."""
    public = client.post(
        "/v1/models/route",
        headers=HEADERS,
        json={"classification": "T3"},
    )
    private = client.post(
        "/v1/models/route",
        headers=HEADERS,
        json={
            "classification": "T3",
            "residency": "private",
        },
    )

    assert public.status_code == 200
    assert public.json()["route"]["approved"] is False
    assert private.status_code == 200
    assert private.json()["route"]["approved"] is True


def test_agent_registration_and_tenant_search_isolation(
    monkeypatch,
) -> None:
    """Search memory only for the registered tenant and agent."""
    monkeypatch.delenv(
        "BAZAI_CONTROL_API_KEY",
        raising=False,
    )
    registration = client.post(
        "/v1/agents/register",
        headers=HEADERS,
        json={
            "agent_id": "agent-a",
            "role": "analyst",
            "allowed_tools": ["search"],
        },
    )
    assert registration.status_code == 200

    unauthorized = client.post(
        "/v1/context/search",
        headers={
            "X-Tenant-ID": "tenant-b",
            "X-Agent-ID": "agent-a",
        },
        json={"query": "policy"},
    )
    assert unauthorized.status_code == 403


def test_control_api_key_is_required_when_configured(monkeypatch) -> None:
    """Enforce the configured control API credential."""
    monkeypatch.setenv(
        "BAZAI_CONTROL_API_KEY",
        "control-test-key",
    )
    response = client.post(
        "/v1/context/assemble",
        headers={
            "X-Tenant-ID": "tenant-a",
            "X-Agent-ID": "agent-a",
        },
        json={"task": "Summarize public documentation"},
    )

    assert response.status_code == 401


def test_generate_requires_configured_llm_gateway(monkeypatch) -> None:
    """Do not call an unconfigured or unapproved provider directly."""
    monkeypatch.delenv(
        "BAZAI_LLM_GATEWAY_URL",
        raising=False,
    )
    response = client.post(
        "/v1/models/generate",
        headers=HEADERS,
        json={
            "messages": [
                {"role": "user", "content": "Hello"}
            ],
            "classification": "T0",
        },
    )

    assert response.status_code == 503


def test_nebius_public_chat_fallback(monkeypatch) -> None:
    """Use Nebius only when the public approved route needs fallback."""
    monkeypatch.setenv(
        "NEBIUS_API_KEY",
        "nebius-test-key",
    )
    monkeypatch.setenv(
        "NEBIUS_BASE_URL",
        "https://api.tokenfactory.us-north1.nebius.com/v1/",
    )
    monkeypatch.setenv(
        "NEBIUS_MODEL",
        "zai-org/GLM-5.4",
    )
    monkeypatch.delenv(
        "BAZAI_LLM_GATEWAY_URL",
        raising=False,
    )

    class FakeClient:
        def __init__(self, **kwargs):
            assert kwargs["base_url"] == (
                "https://api.tokenfactory.us-north1.nebius.com/v1/"
            )
            assert kwargs["api_key"] == "nebius-test-key"
            self.chat = SimpleNamespace(
                completions=SimpleNamespace(
                    create=self.create
                )
            )

        def create(self, *, model, messages):
            assert model == "zai-org/GLM-5.4"
            assert messages == [
                {"role": "user", "content": "Hello"}
            ]
            return SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(
                            content="Nebius answer"
                        )
                    )
                ],
                usage=SimpleNamespace(
                    prompt_tokens=10,
                    completion_tokens=5,
                    total_tokens=15,
                ),
            )

        def close(self):
            return None

    monkeypatch.setattr(
        "openai.OpenAI",
        FakeClient,
    )

    response, usage, cost = app_module._call_approved_gateway_model(
        "approved-fast-chat",
        [{"role": "user", "content": "Hello"}],
    )

    assert response == "Nebius answer"
    assert usage["prompt_tokens"] == 10
    assert cost == 0.0


def test_decision_endpoint_requires_configured_provider(monkeypatch) -> None:
    """Report unavailable decision intelligence without leaking credentials."""
    monkeypatch.delenv(
        "BAZAI_CONTROL_API_KEY",
        raising=False,
    )
    monkeypatch.delenv(
        "GEMINI_API_KEY",
        raising=False,
    )
    monkeypatch.delenv(
        "NEBIUS_API_KEY",
        raising=False,
    )
    response = client.post(
        "/v1/decisions/evaluate",
        headers=HEADERS,
        json={
            "input": "The item arrived damaged.",
            "instructions": "Is this a defect?",
        },
    )

    assert response.status_code == 503


def test_generate_gateway_success_records_usage(monkeypatch) -> None:
    """Call the gateway and return a tenant-scoped usage record."""
    monkeypatch.setenv(
        "BAZAI_LLM_GATEWAY_URL",
        "https://gateway.example",
    )
    monkeypatch.setenv(
        "BAZAI_LLM_GATEWAY_API_KEY",
        "gateway-test-key",
    )

    class FakeClient:
        def __init__(self, timeout):
            assert timeout == 60.0

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return None

        def post(self, url, json, headers):
            assert url == (
                "https://gateway.example/v1/chat/completions"
            )
            assert headers["Authorization"] == (
                "Bearer gateway-test-key"
            )

            class FakeResponse:
                def raise_for_status(self):
                    return None

                def json(self):
                    return {
                        "choices": [
                            {
                                "message": {
                                    "content": "Gateway answer"
                                }
                            }
                        ],
                        "usage": {
                            "input_tokens": 10,
                            "output_tokens": 5,
                        },
                    }

            return FakeResponse()

    monkeypatch.setattr(
        app_module.httpx,
        "Client",
        FakeClient,
    )

    response = client.post(
        "/v1/models/generate",
        headers=HEADERS,
        json={
            "messages": [
                {"role": "user", "content": "Hello"}
            ],
            "classification": "T0",
        },
    )

    assert response.status_code == 200
    body = response.json()
    assert body["response"] == "Gateway answer"
    assert body["usage"]["input_tokens"] == 10

    usage = client.get(
        f"/v1/usage/{body['request_id']}",
        headers=HEADERS,
    )
    assert usage.status_code == 200


def test_approval_cannot_be_bypassed(monkeypatch) -> None:
    """Keep approval pending until explicitly confirmed."""
    monkeypatch.delenv(
        "BAZAI_CONTROL_API_KEY",
        raising=False,
    )
    created = client.post(
        "/v1/approvals/request",
        headers=HEADERS,
        json={
            "action": "Delete restricted records",
            "reason": "High-impact operation",
        },
    )
    assert created.status_code == 200
    approval_id = created.json()["approval_id"]
    status = client.get(
        f"/v1/approvals/{approval_id}",
        headers=HEADERS,
    )
    assert status.status_code == 200
    assert status.json()["status"] == "pending"


def test_langgraph_endpoint_requires_gateway(monkeypatch) -> None:
    """Block LangGraph execution before model calls if gateway is absent."""
    monkeypatch.delenv(
        "BAZAI_CONTROL_API_KEY",
        raising=False,
    )
    monkeypatch.delenv(
        "BAZAI_LLM_GATEWAY_URL",
        raising=False,
    )
    registration = client.post(
        "/v1/agents/register",
        headers=HEADERS,
        json={
            "agent_id": "agent-a",
            "role": "analyst",
            "allowed_tools": ["read_enterprise_policy"],
        },
    )
    assert registration.status_code == 200

    response = client.post(
        "/v1/workflows/langgraph/run",
        headers=HEADERS,
        json={
            "task": "Summarize public policy",
            "model_role": "fast",
        },
    )

    assert response.status_code == 503


def test_rbac_authorization_is_tenant_scoped(monkeypatch) -> None:
    """Grant only registered permissions inside the matching tenant."""
    monkeypatch.delenv(
        "BAZAI_CONTROL_API_KEY",
        raising=False,
    )
    registration = client.post(
        "/v1/agents/register",
        headers=HEADERS,
        json={
            "agent_id": "agent-a",
            "role": "analyst",
            "allowed_tools": ["search_memory"],
            "permissions": ["memory:read"],
        },
    )
    assert registration.status_code == 200

    granted = client.post(
        "/v1/agents/authorize",
        headers=HEADERS,
        json={
            "permission": "memory:read",
            "resource": "tenant/tenant-a/private/report.md",
        },
    )
    assert granted.status_code == 200
    assert granted.json()["approved"] is True

    denied = client.post(
        "/v1/agents/authorize",
        headers=HEADERS,
        json={
            "permission": "memory:write",
            "resource": "tenant/tenant-a/private/report.md",
        },
    )
    assert denied.status_code == 200
    assert denied.json()["approved"] is False


def test_integration_keys_are_forwarded_per_request_only(
    monkeypatch,
) -> None:
    """Forward connector keys in request context, never the response."""
    monkeypatch.delenv(
        "BAZAI_CONTROL_API_KEY",
        raising=False,
    )
    registration = client.post(
        "/v1/agents/register",
        headers=HEADERS,
        json={
            "agent_id": "agent-a",
            "role": "connector-operator",
            "permissions": ["integration:waku-memory:execute"],
        },
    )
    assert registration.status_code == 200

    captured: dict[str, object] = {}

    from bazai_agent.integrations import ScenarioResult

    def fake_execute(request):
        captured.update(request.context["credentials"])
        return ScenarioResult(
            scenario=request.scenario,
            success=True,
            output={"connected": True},
            execution_seconds=0.01,
        )

    monkeypatch.setattr(
        app_module.integration_manager,
        "execute_scenario",
        fake_execute,
    )
    response = client.post(
        "/v1/integrations/scenarios/run",
        headers={
            **HEADERS,
            "X-Waku-Api-Key": "waku-ui-secret",
            "X-Waku-Url": "https://waku.example/mcp",
        },
        json={
            "scenario": "waku-memory",
            "task": "Find the deployment notes.",
            "context": {"operation": "search"},
        },
    )

    assert response.status_code == 200
    assert captured == {
        "waku_api_key": "waku-ui-secret",
        "waku_url": "https://waku.example/mcp",
    }
    assert "waku-ui-secret" not in response.text


def test_adk_receives_nebius_key_per_request_only(
    monkeypatch,
) -> None:
    """Forward the Nebius connector key without exposing it."""
    monkeypatch.delenv(
        "BAZAI_CONTROL_API_KEY",
        raising=False,
    )
    registration = client.post(
        "/v1/agents/register",
        headers=HEADERS,
        json={
            "agent_id": "agent-a",
            "role": "connector-operator",
            "permissions": ["integration:google-adk:execute"],
        },
    )
    assert registration.status_code == 200

    captured: dict[str, object] = {}
    from bazai_agent.integrations import ScenarioResult

    def fake_execute(request):
        captured.update(request.context["credentials"])
        return ScenarioResult(
            scenario=request.scenario,
            success=True,
            output={"connected": True},
            execution_seconds=0.01,
        )

    monkeypatch.setattr(
        app_module.integration_manager,
        "execute_scenario",
        fake_execute,
    )
    response = client.post(
        "/v1/integrations/scenarios/run",
        headers={
            **HEADERS,
            "X-Nebius-Api-Key": "nebius-ui-secret",
        },
        json={
            "scenario": "google-adk",
            "task": "Run an ADK task.",
            "context": {},
        },
    )

    assert response.status_code == 200
    assert captured == {"nebius_api_key": "nebius-ui-secret"}
    assert "nebius-ui-secret" not in response.text
