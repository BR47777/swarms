"""Tests for BazAI agent backends and outbound protocol tools."""

import asyncio
import json
from types import SimpleNamespace

from agents import Runner
from agents.tool import ToolContext

from bazai_agent import execution


def test_google_adk_backend_dispatches_registered_runtime(
    monkeypatch,
) -> None:
    """Route the Google ADK backend through its dedicated adapter."""
    captured: dict[str, object] = {}

    def fake_google_adk(task, api_key):
        captured["task"] = task
        captured["api_key"] = api_key
        return "Google ADK answer", {"total_tokens": 9}

    monkeypatch.setattr(
        execution,
        "_run_google_adk",
        fake_google_adk,
    )

    response, usage = execution.run_agent(
        task="Compare the release options.",
        api_key="gemini-test-key",
        backend="google_adk",
        workflow="single_agent",
    )

    assert response == "Google ADK answer"
    assert usage == {"total_tokens": 9}
    assert captured == {
        "task": "Compare the release options.",
        "api_key": "gemini-test-key",
    }


def test_openai_agents_uses_request_key_and_reports_usage(
    monkeypatch,
) -> None:
    """Run the SDK with a per-request client and return token usage."""
    monkeypatch.setattr(execution, "build_remote_tools", list)
    captured: dict[str, object] = {}

    async def stub_run(
        cls,
        agent,
        task,
        *,
        max_turns,
        run_config,
    ):
        provider = run_config.model_provider
        captured["agent"] = agent
        captured["task"] = task
        captured["max_turns"] = max_turns
        captured["api_key"] = provider._client.api_key
        usage = SimpleNamespace(
            input_tokens=10,
            output_tokens=5,
            total_tokens=15,
            input_tokens_details=SimpleNamespace(cached_tokens=2),
            output_tokens_details=SimpleNamespace(reasoning_tokens=1),
        )
        return SimpleNamespace(
            final_output="SDK answer",
            context_wrapper=SimpleNamespace(usage=usage),
        )

    monkeypatch.setattr(Runner, "run", classmethod(stub_run))

    response, usage = execution._run_openai_agents(
        "Summarize this.",
        "request-only-test-key",
    )

    assert response == "SDK answer"
    assert usage == {
        "input_tokens": 10,
        "output_tokens": 5,
        "cached_tokens": 2,
        "reasoning_tokens": 1,
        "total_tokens": 15,
    }
    assert captured["task"] == "Summarize this."
    assert captured["max_turns"] == 6
    assert captured["api_key"] == "request-only-test-key"


def test_swarms_workflow_passes_key_to_every_agent_and_aggregates_usage(
    monkeypatch,
) -> None:
    """Keep multi-agent keys per run and combine reported token usage."""
    import swarms

    captured_agents: list[dict[str, object]] = []
    captured_workflow: dict[str, object] = {}

    class FakeAgent:
        def __init__(self, **kwargs):
            captured_agents.append(kwargs)
            self.agent_name = kwargs["agent_name"]
            self.usage = {
                "input_tokens": 4,
                "output_tokens": 3,
                "total_tokens": 7,
            }

    class FakeSequentialWorkflow:
        def __init__(self, *, agents, max_loops, output_type):
            captured_workflow["agents"] = agents
            captured_workflow["max_loops"] = max_loops
            captured_workflow["output_type"] = output_type

        def run(self, task):
            captured_workflow["task"] = task
            return "Research-backed response"

    monkeypatch.setattr(swarms, "Agent", FakeAgent)
    monkeypatch.setattr(
        swarms,
        "SequentialWorkflow",
        FakeSequentialWorkflow,
    )

    response, usage = execution.run_agent(
        task="Explain the migration.",
        api_key="per-run-key",
        backend="swarms",
        workflow="sequential",
    )

    assert response == "Research-backed response"
    assert usage == {
        "input_tokens": 8,
        "output_tokens": 6,
        "total_tokens": 14,
    }
    assert len(captured_agents) == 2
    assert all(
        agent["llm_api_key"] == "per-run-key"
        for agent in captured_agents
    )
    assert captured_workflow["task"] == "Explain the migration."
    assert captured_workflow["max_loops"] == 1


def test_selectable_swarms_workflows_construct_without_model_calls(
    monkeypatch,
) -> None:
    """Build every selectable structure without making provider requests."""
    import swarms

    captured_configs: list[dict[str, object]] = []
    original_agent_init = swarms.Agent.__init__

    def capture_agent_init(self, *args, **kwargs):
        captured_configs.append(kwargs.copy())
        original_agent_init(self, *args, **kwargs)

    monkeypatch.setattr(
        swarms.Agent,
        "__init__",
        capture_agent_init,
    )
    monkeypatch.setattr(
        swarms.Agent,
        "run",
        lambda self, *args, **kwargs: "Mock answer",
    )

    workflow_classes = [
        swarms.SequentialWorkflow,
        swarms.ConcurrentWorkflow,
        swarms.AgentRearrange,
        swarms.GraphWorkflow,
        swarms.SwarmRouter,
        swarms.MixtureOfAgents,
        swarms.GroupChat,
        swarms.HierarchicalSwarm,
        swarms.SocialAlgorithms,
    ]
    for workflow_class in workflow_classes:
        monkeypatch.setattr(
            workflow_class,
            "run",
            lambda self, *args, **kwargs: "Mock answer",
        )

    workflows = [
        "single_agent",
        "sequential",
        "concurrent",
        "agent_rearrange",
        "graph",
        "swarm_router",
        "mixture_of_agents",
        "group_chat",
        "hierarchical",
        "social_algorithms",
    ]
    for workflow in workflows:
        response, _usage = execution.run_agent(
            task="Test task",
            api_key="per-request-key",
            backend="swarms",
            workflow=workflow,
        )
        assert response == "Mock answer"

    assert captured_configs
    assert all(
        config["llm_api_key"] == "per-request-key"
        for config in captured_configs
    )


def test_acp_remote_tool_sends_configured_auth_and_task(
    monkeypatch,
) -> None:
    """Send only the configured ACP agent task with its bearer token."""
    captured: dict[str, object] = {}

    class FakeResponse:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return None

        def read(self) -> bytes:
            return json.dumps(
                {
                    "status": "completed",
                    "output": [
                        {
                            "parts": [
                                {
                                    "content_type": "text/plain",
                                    "content": "Remote answer",
                                }
                            ]
                        }
                    ],
                }
            ).encode()

    def fake_urlopen(request, timeout):
        captured["request"] = request
        captured["timeout"] = timeout
        return FakeResponse()

    monkeypatch.setattr(execution, "urlopen", fake_urlopen)

    result = execution._call_acp_agent(
        base_url="https://acp.example",
        agent_name="researcher",
        task="Research this.",
        api_key="remote-test-token",
    )

    request = captured["request"]
    assert result == "Remote answer"
    assert (
        captured["timeout"] == execution.REMOTE_AGENT_TIMEOUT_SECONDS
    )
    assert request.full_url == "https://acp.example/runs"
    assert (
        request.get_header("Authorization")
        == "Bearer remote-test-token"
    )
    assert json.loads(request.data) == {
        "agent_name": "researcher",
        "mode": "sync",
        "input": [
            {
                "role": "user",
                "parts": [
                    {
                        "content_type": "text/plain",
                        "content": "Research this.",
                    }
                ],
            }
        ],
    }


def test_build_remote_tools_registers_only_configured_peers(
    monkeypatch,
) -> None:
    """Expose configured protocol peers as SDK tools without user URLs."""
    monkeypatch.setenv("BAZAI_A2A_AGENT_URL", "https://a2a.example")
    monkeypatch.setenv("BAZAI_ACP_AGENT_URL", "https://acp.example")
    monkeypatch.setenv("BAZAI_ACP_AGENT_NAME", "researcher")

    tools = execution.build_remote_tools()

    assert {tool.name for tool in tools} == {
        "call_a2a_agent",
        "call_acp_agent",
    }


def test_a2a_tool_calls_only_the_configured_remote(
    monkeypatch,
) -> None:
    """Call the configured A2A peer with its server-held bearer token."""
    captured: dict[str, object] = {}

    class StubA2AClient:
        def __init__(self, url, api_key, timeout):
            captured["url"] = url
            captured["api_key"] = api_key
            captured["timeout"] = timeout
            self.client = SimpleNamespace(close=lambda: None)

        def run(self, task):
            captured["task"] = task
            return "A2A response"

    monkeypatch.setenv("BAZAI_A2A_AGENT_URL", "https://a2a.example")
    monkeypatch.setenv("BAZAI_A2A_AGENT_API_KEY", "remote-a2a-token")
    import swarms

    monkeypatch.setattr(swarms, "A2AClient", StubA2AClient)
    a2a_tool = execution.build_remote_tools()[0]
    tool_context = ToolContext(
        context=None,
        tool_name="call_a2a_agent",
        tool_call_id="test-call",
        tool_arguments='{"task": "Delegate this."}',
    )

    response = asyncio.run(
        a2a_tool.on_invoke_tool(
            tool_context, json.dumps({"task": "Delegate this."})
        )
    )

    assert response == "A2A response"
    assert captured == {
        "url": "https://a2a.example",
        "api_key": "remote-a2a-token",
        "timeout": execution.REMOTE_AGENT_TIMEOUT_SECONDS,
        "task": "Delegate this.",
    }
