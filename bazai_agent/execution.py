"""Run BazAI tasks with Swarms or the OpenAI Agents SDK."""

import asyncio
import json
import os
from typing import Any, Literal
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from swarms import A2AClient, Agent

AgentBackend = Literal["swarms", "openai_agents"]
MODEL_NAME = "gpt-5.4"
AGENT_TIMEOUT_SECONDS = 60
REMOTE_AGENT_TIMEOUT_SECONDS = 60


def build_remote_tools() -> list[Any]:
    """Create tools for configured A2A and legacy ACP agents.

    Args:
        None.

    Returns:
        OpenAI Agents SDK tools for configured remote agents.
    """
    from agents import function_tool

    tools: list[Any] = []
    a2a_url = os.getenv("BAZAI_A2A_AGENT_URL", "").strip()
    if a2a_url:
        a2a_api_key = os.getenv("BAZAI_A2A_AGENT_API_KEY", "").strip()

        @function_tool
        def call_a2a_agent(task: str) -> str:
            """Delegate a task to the configured A2A agent.

            Args:
                task: The task for the remote A2A agent.

            Returns:
                The remote agent's response.
            """
            remote = A2AClient(
                a2a_url,
                api_key=a2a_api_key or None,
                timeout=REMOTE_AGENT_TIMEOUT_SECONDS,
            )
            try:
                return remote.run(task)
            finally:
                remote.client.close()

        tools.append(call_a2a_agent)

    acp_url = os.getenv("BAZAI_ACP_AGENT_URL", "").strip()
    acp_agent_name = os.getenv("BAZAI_ACP_AGENT_NAME", "").strip()
    if acp_url and acp_agent_name:
        acp_api_key = os.getenv("BAZAI_ACP_AGENT_API_KEY", "").strip()

        @function_tool
        def call_acp_agent(task: str) -> str:
            """Delegate a task to the configured legacy ACP agent.

            Args:
                task: The task for the remote ACP agent.

            Returns:
                The remote agent's response.
            """
            return _call_acp_agent(
                base_url=acp_url,
                agent_name=acp_agent_name,
                task=task,
                api_key=acp_api_key or None,
            )

        tools.append(call_acp_agent)

    return tools


def run_agent(
    task: str,
    api_key: str,
    backend: AgentBackend,
) -> tuple[str, dict[str, int] | None]:
    """Run a task with the selected agent backend.

    Args:
        task: The task submitted by the caller.
        api_key: The OpenAI key for this run.
        backend: The agent runtime to use.

    Returns:
        The final response and provider-reported token usage.
    """
    if backend == "openai_agents":
        return _run_openai_agents(task, api_key)

    agent = Agent(
        agent_name="BazAI-Agent",
        model_name=MODEL_NAME,
        max_loops=1,
        interactive=False,
        llm_api_key=api_key,
    )
    output = agent.run(
        task=task,
        timeout=AGENT_TIMEOUT_SECONDS,
    )
    return str(output), _swarms_usage(agent)


def run_protocol_task(task: str) -> str:
    """Run an inbound protocol task with the configured server backend.

    Args:
        task: The task received over A2A or ACP.

    Returns:
        The agent's final response.
    """
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError(
            "The server has no OpenAI API key configured."
        )

    backend_value = os.getenv(
        "BAZAI_DEFAULT_BACKEND", "openai_agents"
    ).strip()
    if backend_value == "swarms":
        backend: AgentBackend = "swarms"
    elif backend_value == "openai_agents":
        backend = "openai_agents"
    else:
        raise RuntimeError("The configured agent backend is invalid.")

    response, _usage = run_agent(
        task=task,
        api_key=api_key,
        backend=backend,
    )
    return response


def _run_openai_agents(
    task: str,
    api_key: str,
) -> tuple[str, dict[str, int] | None]:
    """Run a task with OpenAI Agents and configured remote-agent tools.

    Args:
        task: The task submitted by the caller.
        api_key: The OpenAI key for this run.

    Returns:
        The final response and provider-reported token usage.
    """
    from agents import Agent as OpenAIAgent
    from agents import RunConfig, Runner
    from agents.models.openai_provider import OpenAIProvider
    from openai import AsyncOpenAI

    agent = OpenAIAgent(
        name="BazAI-Director",
        instructions=(
            "Complete the user's task. Delegate to configured remote agents "
            "when their capabilities are relevant, then synthesize their "
            "results. Do not claim a remote agent was used unless its tool "
            "was called."
        ),
        model=MODEL_NAME,
        tools=build_remote_tools(),
    )

    async def run_with_request_key() -> Any:
        """Run the SDK workflow with a short-lived, timed client."""
        client = AsyncOpenAI(
            api_key=api_key,
            timeout=AGENT_TIMEOUT_SECONDS,
        )
        try:
            return await Runner.run(
                agent,
                task,
                max_turns=6,
                run_config=RunConfig(
                    model_provider=OpenAIProvider(
                        openai_client=client
                    )
                ),
            )
        finally:
            await client.close()

    result = asyncio.run(run_with_request_key())

    usage = result.context_wrapper.usage
    token_usage = {
        "input_tokens": usage.input_tokens,
        "output_tokens": usage.output_tokens,
        "cached_tokens": usage.input_tokens_details.cached_tokens,
        "reasoning_tokens": (
            usage.output_tokens_details.reasoning_tokens
        ),
        "total_tokens": usage.total_tokens,
    }
    return (
        str(result.final_output),
        token_usage if any(token_usage.values()) else None,
    )


def _swarms_usage(agent: Agent) -> dict[str, int] | None:
    """Return provider-reported Swarms token usage when available.

    Args:
        agent: The Swarms Agent used for the run.

    Returns:
        Token totals, or None when the provider reported none.
    """
    usage = agent.usage
    return usage if any(usage.values()) else None


def _call_acp_agent(
    base_url: str,
    agent_name: str,
    task: str,
    api_key: str | None,
) -> str:
    """Call a synchronous text-only legacy ACP agent.

    Args:
        base_url: The remote ACP server base URL.
        agent_name: The configured agent name on that server.
        task: The task to send to the remote agent.
        api_key: Optional bearer token for the remote ACP server.

    Returns:
        Text returned by the remote ACP agent.
    """
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    payload = {
        "agent_name": agent_name,
        "mode": "sync",
        "input": [
            {
                "role": "user",
                "parts": [
                    {
                        "content_type": "text/plain",
                        "content": task,
                    }
                ],
            }
        ],
    }
    request = Request(
        f"{base_url.rstrip('/')}/runs",
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )

    try:
        with urlopen(
            request,
            timeout=REMOTE_AGENT_TIMEOUT_SECONDS,
        ) as response:
            result = json.loads(response.read())
    except HTTPError as error:
        raise RuntimeError(
            f"ACP remote agent returned HTTP {error.code}."
        ) from None
    except (TimeoutError, URLError):
        raise RuntimeError(
            "ACP remote agent could not be reached."
        ) from None

    if result.get("status") != "completed":
        raise RuntimeError(
            "ACP remote agent did not complete the task."
        )

    output_text = [
        part["content"]
        for message in result.get("output", [])
        for part in message.get("parts", [])
        if part.get("content_type", "").startswith("text/")
        and isinstance(part.get("content"), str)
    ]
    if not output_text:
        raise RuntimeError(
            "ACP remote agent returned no text output."
        )

    return "\n".join(output_text)
