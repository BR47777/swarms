"""Tests for the Agent Paradise integration foundation."""

import asyncio
from types import SimpleNamespace
from typing import Any

from google.adk.models.llm_request import LlmRequest
from google.genai import types

from bazai_agent.integrations import (
    CredentialReference,
    IntegrationManager,
    IntegrationRegistration,
    IntegrationRegistry,
    ScenarioRequest,
)


class StubAdapter:
    """Small integration adapter used for scenario tests."""

    name = "stub"

    def health(self) -> dict[str, object]:
        """Return healthy status."""
        return {"name": self.name, "status": "healthy"}

    def execute(
        self,
        task: str,
        context: dict[str, object] | None = None,
    ) -> dict[str, object]:
        """Return the submitted task and context."""
        return {"task": task, "context": context or {}}


def test_integration_registry_and_scenario_execution() -> None:
    """Execute a registered scenario and retain an audit record."""
    registry = IntegrationRegistry()
    registration = IntegrationRegistration(
        name="stub",
        kind="test",
        credential=CredentialReference(
            name="Test credential",
            environment_variable="TEST_INTEGRATION_KEY",
            required=False,
        ),
    )
    registry.register(registration, StubAdapter())
    manager = IntegrationManager(registry)

    result = manager.execute_scenario(
        ScenarioRequest(
            scenario="stub",
            task="Run the integration",
            context={"tenant": "one"},
        )
    )

    assert result.success is True
    assert result.output == {
        "task": "Run the integration",
        "context": {"tenant": "one"},
    }
    assert manager.audit()[0]["scenario"] == "stub"


def test_unregistered_scenario_fails_without_execution() -> None:
    """Return a clear result for an unknown integration."""
    manager = IntegrationManager(IntegrationRegistry())

    result = manager.execute_scenario(
        ScenarioRequest(
            scenario="missing",
            task="Run it",
        )
    )

    assert result.success is False
    assert result.error == (
        "The requested integration is not registered."
    )


def test_enterprise_memory_adapter_health_is_safe() -> None:
    """Report Redis and Milvus configuration without credentials."""
    from bazai_agent.integrations import (
        MilvusMemoryAdapter,
        RedisMemoryAdapter,
    )

    redis_health = RedisMemoryAdapter().health()
    milvus_health = MilvusMemoryAdapter().health()

    assert redis_health["status"] == "not_configured"
    assert milvus_health["status"] == "not_configured"


def test_agent_autoloop_requires_hub_configuration(monkeypatch) -> None:
    """Keep autonomous execution disabled until configured."""
    from bazai_agent.integrations import AgentAutoloopAdapter

    monkeypatch.delenv(
        "BAZAI_AGENT_AUTOLOOP_URL",
        raising=False,
    )
    monkeypatch.delenv(
        "BAZAI_AGENT_AUTOLOOP_API_KEY",
        raising=False,
    )

    health = AgentAutoloopAdapter().health()
    assert health["status"] == "not_configured"


def test_nebius_adk_model_translates_tools_and_usage(
    monkeypatch,
) -> None:
    """Translate ADK function tools through a request-scoped Nebius client."""
    from bazai_agent import integrations

    captured: dict[str, object] = {}

    class FakeClient:
        def __init__(self, **kwargs):
            captured["client"] = kwargs
            self.chat = SimpleNamespace(
                completions=SimpleNamespace(create=self.create)
            )

        async def create(self, **kwargs):
            captured["request"] = kwargs
            return SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(
                            content=None,
                            tool_calls=[
                                SimpleNamespace(
                                    id="call-1",
                                    function=SimpleNamespace(
                                        name="lookup",
                                        arguments='{"query":"status"}',
                                    ),
                                )
                            ],
                        )
                    )
                ],
                usage=SimpleNamespace(
                    prompt_tokens=4,
                    completion_tokens=3,
                    total_tokens=7,
                ),
            )

        async def close(self):
            return None

    monkeypatch.setattr(integrations, "AsyncOpenAI", FakeClient)
    model = integrations.NebiusADKLlm(
        model="zai-org/GLM-5.4",
        api_key="nebius-test-secret",
        base_url="https://api.example/v1",
    )
    request = LlmRequest(
        model="zai-org/GLM-5.4",
        contents=[
            types.Content(
                role="user",
                parts=[types.Part(text="Look up status.")],
            )
        ],
        config=types.GenerateContentConfig(
            system_instruction="You are helpful.",
            tools=[
                types.Tool(
                    function_declarations=[
                        types.FunctionDeclaration(
                            name="lookup",
                            description="Look up a value.",
                            parameters=types.Schema(
                                type=types.Type.OBJECT,
                                properties={
                                    "query": types.Schema(
                                        type=types.Type.STRING
                                    )
                                },
                                required=["query"],
                            ),
                        )
                    ]
                )
            ],
        ),
    )

    async def consume_response():
        return [
            response
            async for response in model.generate_content_async(request)
        ]

    responses = asyncio.run(consume_response())

    assert captured["client"] == {
        "api_key": "nebius-test-secret",
        "base_url": "https://api.example/v1",
        "timeout": 60,
    }
    request_payload = captured["request"]
    assert request_payload["messages"] == [
        {"role": "system", "content": "You are helpful."},
        {"role": "user", "content": "Look up status."},
    ]
    assert request_payload["tools"][0]["function"]["name"] == "lookup"
    response_call = responses[0].content.parts[0].function_call
    assert response_call.name == "lookup"
    assert response_call.args == {"query": "status"}
    assert responses[0].usage_metadata.total_token_count == 7


def test_google_adk_adapter_builds_valid_agent_name(
    monkeypatch,
) -> None:
    """Run the ADK adapter without a provider call using a valid agent name."""
    from google.adk import runners

    from bazai_agent.integrations import GoogleADKAdapter

    captured: dict[str, str] = {}

    class FakeSessionService:
        async def create_session(self, **kwargs: Any) -> None:
            captured["session_id"] = kwargs["session_id"]

    class FakeRunner:
        def __init__(self, agent: Any) -> None:
            captured["agent_name"] = agent.name
            self.app_name = "InMemoryRunner"
            self.session_service = FakeSessionService()

        def run(self, **kwargs: Any) -> list[SimpleNamespace]:
            return [
                SimpleNamespace(
                    content=types.Content(
                        role="model",
                        parts=[types.Part(text="ADK response")],
                    ),
                    usage_metadata=None,
                )
            ]

    monkeypatch.setattr(runners, "InMemoryRunner", FakeRunner)

    result = GoogleADKAdapter().execute(
        "Run without calling Nebius.",
        context={
            "credentials": {"nebius_api_key": "test-key"},
        },
    )

    assert captured["agent_name"].isidentifier()
    assert captured["session_id"] == "agent-paradise-session"
    assert result["response"] == "ADK response"
