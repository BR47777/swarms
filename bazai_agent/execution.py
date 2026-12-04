"""Run BazAI tasks with Swarms or the OpenAI Agents SDK."""

from __future__ import annotations

import asyncio
import json
import os
from typing import TYPE_CHECKING, Any, Literal
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

if TYPE_CHECKING:
    from swarms import Agent

AgentBackend = Literal["swarms", "openai_agents", "google_adk"]
SwarmWorkflow = Literal[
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
        from swarms import A2AClient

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
    workflow: SwarmWorkflow = "single_agent",
) -> tuple[str, dict[str, int] | None]:
    """Run a task with the selected agent backend.

    Args:
        task: The task submitted by the caller.
        api_key: The OpenAI key for this run.
        backend: The agent runtime to use.
        workflow: The Swarms structure to use when selected.

    Returns:
        The final response and provider-reported token usage.
    """
    if backend == "google_adk":
        if workflow != "single_agent":
            raise ValueError(
                "Google ADK workflows require the google_adk backend "
                "with a registered scenario."
            )
        return _run_google_adk(task, api_key)

    if backend == "openai_agents":
        if workflow != "single_agent":
            raise ValueError(
                "Swarms workflows require the Swarms backend."
            )

        return _run_openai_agents(task, api_key)

    return _run_swarms(task, api_key, workflow)


def _create_swarms_agent(
    agent_name: str,
    system_prompt: str,
    api_key: str,
    tools: list[Any] | None = None,
) -> Agent:
    """Create one Swarms Agent using only the current run's key.

    Args:
        agent_name: A unique name within the selected workflow.
        system_prompt: The agent's task-specific role.
        api_key: The OpenAI key submitted for this run.
        tools: Optional tools made available to the agent.

    Returns:
        A configured Swarms Agent.
    """
    from swarms import Agent

    return Agent(
        agent_name=agent_name,
        system_prompt=system_prompt,
        model_name=MODEL_NAME,
        max_loops=1,
        interactive=False,
        tools_list_dictionary=tools,
        llm_api_key=api_key,
    )


def _run_swarms(
    task: str,
    api_key: str,
    workflow: SwarmWorkflow,
) -> tuple[str, dict[str, int] | None]:
    """Run a task through a per-request-key-compatible Swarms workflow.

    Args:
        task: The task submitted by the caller.
        api_key: The OpenAI key submitted for this run.
        workflow: The Swarms structure to execute.

    Returns:
        The final response and aggregate provider-reported token usage.
    """
    from swarms import (
        RESPOND_TOOL,
        AgentRearrange,
        ConcurrentWorkflow,
        Edge,
        GraphWorkflow,
        GroupChat,
        HierarchicalSwarm,
        MixtureOfAgents,
        SequentialWorkflow,
        SocialAlgorithms,
        SwarmRouter,
    )

    if workflow == "single_agent":
        agent = _create_swarms_agent(
            "BazAI-Agent",
            "Complete the user's task clearly and accurately.",
            api_key,
        )
        output = agent.run(
            task=task,
            timeout=AGENT_TIMEOUT_SECONDS,
        )
        agents = [agent]
    elif workflow == "sequential":
        agents = [
            _create_swarms_agent(
                "Researcher",
                "Research the topic and provide a detailed summary.",
                api_key,
            ),
            _create_swarms_agent(
                "Writer",
                "Turn the previous agent's research into a clear, engaging answer.",
                api_key,
            ),
        ]
        output = SequentialWorkflow(
            agents=agents,
            max_loops=1,
            output_type="final",
        ).run(task)
    elif workflow == "concurrent":
        agents = [
            _create_swarms_agent(
                "Market-Analyst",
                "Analyze the topic and identify relevant trends.",
                api_key,
            ),
            _create_swarms_agent(
                "Financial-Analyst",
                "Analyze the financial implications of the topic.",
                api_key,
            ),
            _create_swarms_agent(
                "Risk-Analyst",
                "Assess risks and practical mitigations for the topic.",
                api_key,
            ),
        ]
        output = ConcurrentWorkflow(
            agents=agents,
            max_loops=1,
            output_type="final",
        ).run(task)
    elif workflow == "agent_rearrange":
        agents = [
            _create_swarms_agent(
                "researcher",
                "Research the topic and list key findings.",
                api_key,
            ),
            _create_swarms_agent(
                "writer",
                "Write a clear response from the preceding research.",
                api_key,
            ),
            _create_swarms_agent(
                "editor",
                "Review the response for clarity and accuracy.",
                api_key,
            ),
        ]
        output = AgentRearrange(
            agents=agents,
            flow="researcher -> writer -> editor",
            max_loops=1,
            output_type="final",
        ).run(task)
    elif workflow == "graph":
        agents = [
            _create_swarms_agent(
                "Researcher",
                "Research the topic and list key findings.",
                api_key,
            ),
            _create_swarms_agent(
                "Writer",
                "Write a clear response from the preceding research.",
                api_key,
            ),
            _create_swarms_agent(
                "Reviewer",
                "Review the response for clarity and accuracy.",
                api_key,
            ),
        ]
        graph = GraphWorkflow()
        for agent in agents:
            graph.add_node(agent)
        graph.add_edge(Edge(source="Researcher", target="Writer"))
        graph.add_edge(Edge(source="Writer", target="Reviewer"))
        graph.set_entry_points(["Researcher"])
        graph.set_end_points(["Reviewer"])
        output = graph.run(task)
    elif workflow == "swarm_router":
        agents = [
            _create_swarms_agent(
                "Router-Researcher",
                "Research the task and identify key findings.",
                api_key,
            ),
            _create_swarms_agent(
                "Router-Writer",
                "Write a concise answer using the previous agent's findings.",
                api_key,
            ),
        ]
        output = SwarmRouter(
            agents=agents,
            swarm_type="SequentialWorkflow",
            max_loops=1,
            output_type="final",
        ).run(task)
    elif workflow == "mixture_of_agents":
        agents = [
            _create_swarms_agent(
                "Financial-Analyst",
                "Analyze financial data and implications.",
                api_key,
            ),
            _create_swarms_agent(
                "Market-Analyst",
                "Analyze market trends and relevant context.",
                api_key,
            ),
            _create_swarms_agent(
                "Risk-Analyst",
                "Analyze risks and practical mitigations.",
                api_key,
            ),
        ]
        aggregator = _create_swarms_agent(
            "Investment-Advisor",
            "Synthesize the analyses into one balanced final answer.",
            api_key,
        )
        output = MixtureOfAgents(
            agents=agents,
            aggregator_agent=aggregator,
            layers=1,
            max_loops=1,
            output_type="final",
        ).run(task)
        agents.append(aggregator)
    elif workflow == "group_chat":
        agents = [
            _create_swarms_agent(
                "Tech-Optimist",
                "Argue for the potential benefits of the topic.",
                api_key,
                tools=[RESPOND_TOOL],
            ),
            _create_swarms_agent(
                "Tech-Critic",
                "Examine risks and downsides of the topic.",
                api_key,
                tools=[RESPOND_TOOL],
            ),
        ]
        output = GroupChat(
            agents=agents,
            max_loops=4,
            threshold=0.5,
            output_type="final",
        ).run(task)
    elif workflow == "hierarchical":
        director = _create_swarms_agent(
            "Director",
            "Delegate the task to specialists and synthesize their findings.",
            api_key,
        )
        agents = [
            _create_swarms_agent(
                "Research-Worker",
                "Research the task and report key facts.",
                api_key,
            ),
            _create_swarms_agent(
                "Analysis-Worker",
                "Analyze the task and provide useful conclusions.",
                api_key,
            ),
            _create_swarms_agent(
                "Review-Worker",
                "Review the findings for gaps and risks.",
                api_key,
            ),
        ]
        output = HierarchicalSwarm(
            director=director,
            agents=agents,
            max_loops=1,
        ).run(task)
        agents.append(director)
    elif workflow == "social_algorithms":
        agents = [
            _create_swarms_agent(
                "Researcher",
                "Research the topic and provide key findings.",
                api_key,
            ),
            _create_swarms_agent(
                "Analyst",
                "Analyze the research and identify implications.",
                api_key,
            ),
            _create_swarms_agent(
                "Synthesizer",
                "Synthesize the research and analysis into a final answer.",
                api_key,
            ),
        ]

        def research_analysis_synthesis(
            workflow_agents: list[Agent],
            workflow_task: str,
            **kwargs: Any,
        ) -> str:
            """Run research, analysis, then synthesis in order.

            Args:
                workflow_agents: The agents participating in the workflow.
                workflow_task: The task submitted by the caller.
                kwargs: Additional workflow arguments.

            Returns:
                The synthesizer's final response.
            """
            research = workflow_agents[0].run(
                f"Research: {workflow_task}"
            )
            analysis = workflow_agents[1].run(
                f"Analyze this research: {research}"
            )
            return str(
                workflow_agents[2].run(
                    f"Synthesize: {research}\n\n{analysis}"
                )
            )

        output = SocialAlgorithms(
            name="Research-Analysis-Synthesis",
            agents=agents,
            social_algorithm=research_analysis_synthesis,
            output_type="final",
        ).run(task)
    else:
        raise ValueError("The selected Swarms workflow is invalid.")

    return str(output), _swarms_usage(agents)


def run_protocol_task(task: str) -> str:
    """Run an inbound protocol task with the configured server backend.

    Args:
        task: The task received over A2A or ACP.

    Returns:
        The agent's final response.
    """
    backend_value = os.getenv(
        "BAZAI_DEFAULT_BACKEND", "openai_agents"
    ).strip()
    api_key = (
        os.getenv("NEBIUS_API_KEY", "").strip()
        if backend_value == "google_adk"
        else os.getenv("OPENAI_API_KEY", "").strip()
    )
    if not api_key:
        required = (
            "NEBIUS_API_KEY"
            if backend_value == "google_adk"
            else "OPENAI_API_KEY"
        )
        raise RuntimeError(
            f"The server has no {required} configured."
        )
    if backend_value == "swarms":
        backend: AgentBackend = "swarms"
    elif backend_value == "openai_agents":
        backend = "openai_agents"
    elif backend_value == "google_adk":
        backend = "google_adk"
    else:
        raise RuntimeError("The configured agent backend is invalid.")

    response, _usage = run_agent(
        task=task,
        api_key=api_key,
        backend=backend,
    )
    return response


def _run_google_adk(
    task: str,
    api_key: str,
) -> tuple[str, dict[str, int] | None]:
    """Run one task with Google ADK 2.16 and Nebius.

    Args:
        task: The task submitted by the caller.
        api_key: The Nebius API key for this run.

    Returns:
        The final response and provider-reported token usage.
    """
    from bazai_agent.integrations import GoogleADKAdapter

    result = GoogleADKAdapter().execute(
        task,
        context={
            "credentials": {"nebius_api_key": api_key},
        },
    )
    usage = result.get("usage")
    return (
        str(result["response"]),
        usage if isinstance(usage, dict) else None,
    )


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


def _swarms_usage(agents: list[Agent]) -> dict[str, int] | None:
    """Aggregate provider-reported usage from participating agents.

    Args:
        agents: The Swarms Agents used for the run.

    Returns:
        Aggregate token totals, or None when providers reported none.
    """
    usage_totals: dict[str, int] = {}
    for agent in agents:
        usage = getattr(agent, "usage", None)
        if not isinstance(usage, dict):
            continue
        for key, value in usage.items():
            if isinstance(value, int):
                usage_totals[key] = usage_totals.get(key, 0) + value

    return usage_totals if any(usage_totals.values()) else None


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
