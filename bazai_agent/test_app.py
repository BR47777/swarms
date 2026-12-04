"""Tests for the isolated BazAI Agent UI/API."""

import httpx
from fastapi.testclient import TestClient
from openai import APIError

from bazai_agent import app as app_module

client = TestClient(app_module.app)


def test_home_page_contains_task_form() -> None:
    """Serve the A2UI bundle when built and the legacy fallback otherwise."""
    response = client.get("/")

    assert response.status_code == 200
    if (app_module.UI_DIST_DIR / "index.html").is_file():
        assert "BazAI | Agent Control Plane" in response.text
        assert "/ui-assets/assets/" in response.text
    else:
        assert "Explain how to design a secure 1 PB" in response.text
        assert 'type="password"' in response.text
        assert "OpenAI Agents SDK" in response.text
        assert "Swarms Agent" in response.text
        assert "SequentialWorkflow" in response.text
        assert "SocialAlgorithms" in response.text
        assert "/api/run" in response.text


def test_blank_task_is_rejected() -> None:
    """Reject blank tasks before agent execution."""
    response = client.post("/api/run", json={"task": "  \n "})

    assert response.status_code == 422


def test_google_adk_uses_nebius_key_without_openai_validation(
    monkeypatch,
) -> None:
    """Accept NEBIUS_API_KEY for Google ADK task execution."""
    monkeypatch.setenv("NEBIUS_API_KEY", "nebius-test-key")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    captured: dict[str, str] = {}

    def fake_run_agent(task, api_key, backend, workflow):
        captured["api_key"] = api_key
        return "Google answer", {"total_tokens": 7}

    monkeypatch.setattr(
        app_module,
        "run_agent",
        fake_run_agent,
    )

    response = client.post(
        "/api/run",
        json={
            "task": "Design a multi-agent workflow.",
            "backend": "google_adk",
            "workflow": "single_agent",
        },
    )

    assert response.status_code == 202
    run_id = response.json()["run_id"]
    status = client.get(f"/api/runs/{run_id}")
    assert status.json()["status"] == "completed"
    assert status.json()["result"]["response"] == "Google answer"
    assert status.json()["result"]["backend"] == "google_adk"
    assert captured["api_key"] == "nebius-test-key"


def test_missing_api_key_is_reported(monkeypatch) -> None:
    """Return a configuration error when the OpenAI key is absent."""
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    response = client.post(
        "/api/run", json={"task": "Summarize this."}
    )

    assert response.status_code == 503
    assert response.json()["error"] == (
        "Enter an OpenAI API key or configure OPENAI_API_KEY for the server."
    )


def test_google_adk_does_not_fall_back_to_openai_key(
    monkeypatch,
) -> None:
    """Require a Nebius key for ADK even when OpenAI is configured."""
    monkeypatch.delenv("NEBIUS_API_KEY", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "openai-test-key")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    response = client.post(
        "/api/run",
        json={
            "task": "Design a multi-agent workflow.",
            "backend": "google_adk",
            "workflow": "single_agent",
        },
    )

    assert response.status_code == 503
    assert "Nebius API key" in response.json()["error"]


def test_success_returns_async_run_result_and_usage(
    monkeypatch,
) -> None:
    """Enqueue the task and expose its output and token usage."""
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setattr(
        app_module,
        "_validate_openai_key",
        lambda api_key: (None, None),
    )
    monkeypatch.setattr(
        app_module,
        "run_agent",
        lambda task, api_key, backend, workflow: (
            "A short summary.",
            {
                "input_tokens": 12,
                "output_tokens": 8,
                "cached_tokens": 0,
                "reasoning_tokens": 0,
                "total_tokens": 20,
            },
        ),
    )

    response = client.post(
        "/api/run",
        json={
            "task": "Summarize this.",
            "api_key": "test-key",
            "backend": "swarms",
            "workflow": "sequential",
        },
    )

    assert response.status_code == 202
    run_id = response.json()["run_id"]
    status = client.get(f"/api/runs/{run_id}")
    assert status.status_code == 200
    assert status.json()["status"] == "completed"
    assert status.json()["result"]["success"] is True
    assert status.json()["result"]["response"] == "A short summary."
    assert status.json()["result"]["usage"]["total_tokens"] == 20
    assert status.json()["result"]["cost_usd"] is None
    assert status.json()["result"]["backend"] == "swarms"
    assert status.json()["result"]["workflow"] == "sequential"


def test_timeout_and_execution_failures_are_reported(
    monkeypatch,
) -> None:
    """Map timeout and unexpected agent failures to explicit run results."""
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setattr(
        app_module,
        "_validate_openai_key",
        lambda api_key: (None, None),
    )

    for failure, expected_error in (
        (
            TimeoutError("request exceeded timeout"),
            "The model request timed out. Please try again.",
        ),
        (
            APIError(
                "provider failed",
                httpx.Request("GET", "https://api.openai.com"),
                body=None,
            ),
            "The model provider could not complete the request.",
        ),
        (
            RuntimeError("agent failed"),
            "The agent failed to execute the task.",
        ),
    ):

        def fail_run(
            task,
            api_key,
            backend,
            workflow,
            failure=failure,
        ):
            raise failure

        monkeypatch.setattr(app_module, "run_agent", fail_run)
        response = client.post(
            "/api/run",
            json={
                "task": "Summarize this.",
                "api_key": "test-key",
                "backend": "swarms",
            },
        )

        assert response.status_code == 202
        run_id = response.json()["run_id"]
        result = client.get(f"/api/runs/{run_id}").json()["result"]
        assert result["success"] is False
        assert result["error"] == expected_error
        assert result["error_type"] == type(failure).__name__


def test_invalid_key_prevents_agent_execution(monkeypatch) -> None:
    """Reject an invalid key before constructing or running the agent."""
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setattr(
        app_module,
        "_validate_openai_key",
        lambda api_key: (401, "OpenAI rejected the API key."),
    )

    def unexpected_run(*args, **kwargs):
        raise AssertionError("Agent must not run for an invalid key.")

    monkeypatch.setattr(app_module, "run_agent", unexpected_run)

    response = client.post(
        "/api/run",
        json={"task": "Do the task.", "api_key": "invalid-test-key"},
    )

    assert response.status_code == 401
    assert response.json()["success"] is False
    assert response.json()["error"] == "OpenAI rejected the API key."


def test_swarms_workflow_requires_swarms_backend(monkeypatch) -> None:
    """Reject Swarms workflow selections on the SDK backend."""
    monkeypatch.setattr(
        app_module,
        "_validate_openai_key",
        lambda api_key: (None, None),
    )

    response = client.post(
        "/api/run",
        json={
            "task": "Do the task.",
            "api_key": "test-key",
            "backend": "openai_agents",
            "workflow": "sequential",
        },
    )

    assert response.status_code == 400
    assert response.json()["workflow"] == "sequential"


def test_protocol_routes_require_configured_bearer_token(
    monkeypatch,
) -> None:
    """Protect inbound protocol task execution from unauthenticated callers."""
    monkeypatch.delenv("BAZAI_PROTOCOL_API_KEY", raising=False)
    payload = {
        "jsonrpc": "2.0",
        "id": "test-id",
        "method": "SendMessage",
        "params": {
            "message": {
                "parts": [{"text": "Do the task."}],
            }
        },
    }

    response = client.post("/a2a", json=payload)

    assert response.status_code == 503


def test_inbound_a2a_runs_task_and_returns_jsonrpc_response(
    monkeypatch,
) -> None:
    """Execute an authorized A2A request through the configured backend."""
    monkeypatch.setenv("BAZAI_PROTOCOL_API_KEY", "protocol-test-key")
    monkeypatch.setattr(
        "bazai_agent.protocols.run_protocol_task",
        lambda task: f"Completed: {task}",
    )
    payload = {
        "jsonrpc": "2.0",
        "id": "test-id",
        "method": "SendMessage",
        "params": {
            "message": {
                "parts": [{"text": "Do the task."}],
            }
        },
    }

    response = client.post(
        "/a2a",
        json=payload,
        headers={"Authorization": "Bearer protocol-test-key"},
    )

    assert response.status_code == 200
    assert response.json()["id"] == "test-id"
    assert response.json()["result"]["message"]["parts"] == [
        {"text": "Completed: Do the task."}
    ]


def test_inbound_acp_runs_text_task(monkeypatch) -> None:
    """Execute a text-only legacy ACP run."""
    monkeypatch.setenv("BAZAI_PROTOCOL_API_KEY", "protocol-test-key")
    monkeypatch.setattr(
        "bazai_agent.protocols.run_protocol_task",
        lambda task: f"Completed: {task}",
    )
    payload = {
        "agent_name": "bazai-agent",
        "mode": "sync",
        "input": [
            {
                "role": "user",
                "parts": [
                    {
                        "content_type": "text/plain",
                        "content": "Do the task.",
                    }
                ],
            }
        ],
    }

    response = client.post(
        "/runs",
        json=payload,
        headers={"Authorization": "Bearer protocol-test-key"},
    )

    assert response.status_code == 200
    assert response.json()["status"] == "completed"
    assert response.json()["output"][0]["parts"][0]["content"] == (
        "Completed: Do the task."
    )


def test_inbound_acp_rejects_non_synchronous_mode(
    monkeypatch,
) -> None:
    """Reject ACP modes that this compatibility route does not implement."""
    monkeypatch.setenv("BAZAI_PROTOCOL_API_KEY", "protocol-test-key")
    response = client.post(
        "/runs",
        json={
            "agent_name": "bazai-agent",
            "mode": "stream",
            "input": [],
        },
        headers={"Authorization": "Bearer protocol-test-key"},
    )

    assert response.status_code == 422
