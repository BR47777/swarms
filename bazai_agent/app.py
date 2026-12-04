"""Serve the isolated BazAI task UI and API."""

import hmac
import logging
import os
from pathlib import Path
from threading import Lock
from time import perf_counter
from typing import Any, Literal
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
from uuid import uuid4

import httpx
from dotenv import load_dotenv
from fastapi import (
    BackgroundTasks,
    Depends,
    FastAPI,
    Header,
    HTTPException,
)
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel, Field, SecretStr, field_validator

from bazai_agent.control_plane import (
    AgentRegistration,
    ApprovalRequest,
    ContextAssembleRequest,
    ContextSearchRequest,
    ContextTier,
    ControlPlane,
    GenerateRequest,
    RouteRequest,
)
from bazai_agent.decision_intelligence import (
    DecisionEvaluationRequest,
    FallbackDecisionEvaluator,
    GeminiDecisionEvaluator,
    NebiusDecisionEvaluator,
)
from bazai_agent.execution import (
    AgentBackend,
    SwarmWorkflow,
    run_agent,
)
from bazai_agent.langgraph_adapter import LangGraphVerticalSlice
from bazai_agent.portable_context import AgenticGraphRAGAdapter
from bazai_agent.protocols import router as protocols_router

load_dotenv(Path(__file__).with_name(".env"), override=False)

logger = logging.getLogger(__name__)
KEY_VALIDATION_TIMEOUT_SECONDS = 10
RUNS: dict[str, dict[str, Any]] = {}
RUNS_LOCK = Lock()

app = FastAPI(title="BazAI Agent", version="1.0.0")
app.include_router(protocols_router)
control_plane = ControlPlane()


def require_control_identity(
    authorization: str | None = Header(default=None),
    tenant_id: str | None = Header(
        default=None,
        alias="X-Tenant-ID",
    ),
    agent_id: str | None = Header(
        default=None,
        alias="X-Agent-ID",
    ),
) -> tuple[str, str]:
    """Authenticate a control-plane caller and tenant identity."""
    tenant_id = tenant_id.strip() if tenant_id else ""
    agent_id = agent_id.strip() if agent_id else ""
    if not tenant_id or not agent_id:
        raise HTTPException(
            status_code=422,
            detail="X-Tenant-ID and X-Agent-ID are required.",
        )

    expected_key = os.getenv(
        "BAZAI_CONTROL_API_KEY", ""
    ).strip()
    if expected_key:
        provided_key = ""
        if authorization and authorization.startswith("Bearer "):
            provided_key = authorization.removeprefix(
                "Bearer "
            ).strip()
        if not provided_key or not hmac.compare_digest(
            provided_key,
            expected_key,
        ):
            raise HTTPException(
                status_code=401,
                detail="Invalid control-plane credentials.",
                headers={"WWW-Authenticate": "Bearer"},
            )

    return tenant_id, agent_id


class TaskRequest(BaseModel):
    """Validate a task submitted to the agent.

    Args:
        task: The non-empty task to run.

    Returns:
        A validated task request.
    """

    task: str = Field(min_length=1, max_length=10_000)
    api_key: SecretStr | None = None
    backend: Literal["swarms", "openai_agents"] = "openai_agents"
    workflow: SwarmWorkflow = "single_agent"

    @field_validator("task")
    @classmethod
    def reject_blank_task(cls, task: str) -> str:
        """Reject tasks containing only whitespace.

        Args:
            task: The submitted task.

        Returns:
            The task without surrounding whitespace.
        """
        if not task.strip():
            raise ValueError(
                "Task must contain at least one non-space character."
            )

        return task.strip()


class TaskResponse(BaseModel):
    """Report the result and execution details for one agent run.

    Args:
        success: Whether the agent completed successfully.
        response: The agent's answer, when available.
        error: A safe error summary, when the run failed.
        error_type: The exception class, when execution failed.
        execution_seconds: Total elapsed execution time.
        usage: Provider-reported token counts, when available.
        cost_usd: Provider-reported cost, when available.
        backend: The agent runtime used for this task.
        workflow: The Swarms structure used for this task, when selected.

    Returns:
        A structured run result.
    """

    success: bool
    response: str | None = None
    error: str | None = None
    error_type: str | None = None
    execution_seconds: float
    usage: dict[str, int] | None = None
    cost_usd: float | None = None
    backend: AgentBackend | None = None
    workflow: SwarmWorkflow | None = None


class RunStatusResponse(BaseModel):
    """Report the current state of a submitted task.

    Args:
        run_id: The identifier returned when the task was accepted.
        status: Whether the task is running, completed, or failed.
        result: The result after execution has finished.

    Returns:
        A structured run status.
    """

    run_id: str
    status: Literal["running", "completed", "failed"]
    result: TaskResponse | None = None


class LangGraphRunRequest(BaseModel):
    """Validate a governed LangGraph vertical-slice request."""

    task: str = Field(min_length=1, max_length=10_000)
    model_role: Literal["fast", "reasoning"] = "fast"
    context_items: list[dict[str, str]] = Field(default_factory=list)
    decision_request: DecisionEvaluationRequest | None = None

    @field_validator("task")
    @classmethod
    def reject_blank_langgraph_task(cls, task: str) -> str:
        """Reject LangGraph tasks containing only whitespace."""
        if not task.strip():
            raise ValueError(
                "Task must contain at least one non-space character."
            )
        return task.strip()


HTML_PAGE = """<!doctype html>
<html lang="en">
  <head>
    <meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <title>BazAI Agent</title>
    <style>
      body { font: 16px system-ui, sans-serif; margin: 3rem auto; max-width: 52rem; padding: 0 1rem; }
      textarea { box-sizing: border-box; min-height: 12rem; width: 100%; }
      input, select { display: block; margin: .4rem 0 1rem; max-width: 100%; padding: .45rem; }
      button { margin: 1rem 0; padding: .6rem 1rem; }
      pre { background: #f3f4f6; overflow-wrap: anywhere; padding: 1rem; white-space: pre-wrap; }
      #status { font-weight: 600; }
    </style>
  </head>
  <body>
    <h1>BazAI Agent</h1>
    <p>Submit a task to the OpenAI Agents SDK or the Swarms Agent backend.</p>
    <form id="task-form">
      <label for="api-key">OpenAI API key</label>
      <input id="api-key" name="api_key" type="password" autocomplete="off" autocapitalize="off" spellcheck="false">
      <label for="backend">Agent backend</label>
      <select id="backend" name="backend">
        <option value="openai_agents">OpenAI Agents SDK</option>
        <option value="swarms">Swarms Agent</option>
      </select>
      <label for="workflow">Swarms workflow</label>
      <select id="workflow" name="workflow" disabled>
        <option value="single_agent">Single Swarms Agent</option>
        <option value="sequential">SequentialWorkflow</option>
        <option value="concurrent">ConcurrentWorkflow</option>
        <option value="agent_rearrange">AgentRearrange</option>
        <option value="graph">GraphWorkflow</option>
        <option value="swarm_router">SwarmRouter</option>
        <option value="mixture_of_agents">MixtureOfAgents</option>
        <option value="group_chat">GroupChat</option>
        <option value="hierarchical">HierarchicalSwarm</option>
        <option value="social_algorithms">SocialAlgorithms</option>
      </select>
      <label for="task">Task</label>
      <textarea id="task" name="task" maxlength="10000" required>Explain how to design a secure 1 PB IBM Db2 to Snowflake and AWS migration architecture.</textarea>
      <button id="submit" type="submit">Run agent</button>
    </form>
    <p id="status" role="status" aria-live="polite"></p>
    <section id="details" hidden>
      <h2>Execution details</h2>
      <pre id="metadata"></pre>
      <h2>Response</h2>
      <pre id="answer"></pre>
    </section>
    <script>
      const form = document.querySelector("#task-form");
      const button = document.querySelector("#submit");
      const status = document.querySelector("#status");
      const details = document.querySelector("#details");
      const metadata = document.querySelector("#metadata");
      const answer = document.querySelector("#answer");
      const backend = document.querySelector("#backend");
      const workflow = document.querySelector("#workflow");

      backend.addEventListener("change", () => {
        workflow.disabled = backend.value !== "swarms";
      });

      form.addEventListener("submit", async (event) => {
        event.preventDefault();
        button.disabled = true;
        status.textContent = "Validating the key...";
        details.hidden = true;

        try {
          const startResponse = await fetch("/api/run", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
              task: document.querySelector("#task").value,
              api_key: document.querySelector("#api-key").value,
              backend: backend.value,
              workflow: workflow.value
            })
          });
          const started = await startResponse.json();
          if (!startResponse.ok) {
            showResult(started);
            return;
          }

          status.textContent = "Running the agent...";
          let result;
          while (true) {
            await new Promise((resolve) => setTimeout(resolve, 1000));
            const pollResponse = await fetch(`/api/runs/${encodeURIComponent(started.run_id)}`);
            if (!pollResponse.ok) {
              throw new Error("Could not retrieve the run status.");
            }
            const run = await pollResponse.json();
            if (run.status !== "running") {
              result = run.result;
              break;
            }
          }

          showResult(result);

        } catch (error) {
          status.textContent = "Failure";
          answer.textContent = "Could not reach the application API or read the run status.";
          metadata.textContent = "";
          details.hidden = false;
        } finally {
          document.querySelector("#api-key").value = "";
          button.disabled = false;
        }
      });

      function showResult(result) {
        status.textContent = result.success === true ? "Success" : "Failure";
        metadata.textContent = JSON.stringify({
          backend: result.backend ?? "Not started",
          workflow: result.workflow ?? null,
          error_type: result.error_type ?? null,
          execution_seconds: result.execution_seconds ?? null,
          usage: result.usage ?? "Not reported",
          cost_usd: result.cost_usd ?? "Not reported"
        }, null, 2);
        answer.textContent = result.response ?? result.error
          ?? (result.detail ? JSON.stringify(result.detail) : "Request failed.");
        details.hidden = false;
      }
    </script>
  </body>
</html>
"""


def _validate_openai_key(
    api_key: str,
) -> tuple[int | None, str | None]:
    """Validate an OpenAI key without exposing it in errors.

    Args:
        api_key: The key submitted for the current run.

    Returns:
        An HTTP status and safe error message, or None values on success.
    """
    request = Request(
        "https://api.openai.com/v1/models",
        headers={"Authorization": f"Bearer {api_key}"},
    )

    try:
        with urlopen(
            request,
            timeout=KEY_VALIDATION_TIMEOUT_SECONDS,
        ) as response:
            if response.status == 200:
                return None, None

            return 502, "OpenAI could not validate the API key."
    except HTTPError as error:
        if error.code == 401:
            return 401, "OpenAI rejected the API key."
        if error.code == 403:
            return (
                403,
                "The API key does not have permission to access OpenAI.",
            )
        if error.code == 429:
            return (
                429,
                "OpenAI rate-limited key validation. Please retry.",
            )

        return 502, "OpenAI could not validate the API key."
    except TimeoutError:
        return (
            504,
            "Timed out while validating the API key with OpenAI.",
        )
    except URLError as error:
        if isinstance(error.reason, TimeoutError):
            return (
                504,
                "Timed out while validating the API key with OpenAI.",
            )

        return (
            502,
            "Could not connect to OpenAI to validate the API key.",
        )


def _has_timeout_cause(error: BaseException) -> bool:
    """Check whether an exception chain contains a timeout.

    Args:
        error: The exception raised during agent execution.

    Returns:
        Whether the exception or one of its causes represents a timeout.
    """
    current: BaseException | None = error
    while current is not None:
        if (
            isinstance(current, TimeoutError)
            or "timeout" in type(current).__name__.lower()
        ):
            return True

        current = current.__cause__ or current.__context__

    return False


def _json_error(
    message: str,
    status_code: int,
    execution_seconds: float = 0.0,
    usage: dict[str, int] | None = None,
    backend: AgentBackend | None = None,
    workflow: SwarmWorkflow | None = None,
) -> JSONResponse:
    """Create a structured error response without exposing provider details.

    Args:
        message: A safe error summary for the caller.
        status_code: The HTTP status code for the failure.
        execution_seconds: Elapsed execution time, if a run was started.
        usage: Provider-reported token counts, when available.
        backend: The selected agent runtime, when available.
        workflow: The selected Swarms workflow, when available.

    Returns:
        A JSON response describing the failed run.
    """
    result = TaskResponse(
        success=False,
        error=message,
        execution_seconds=execution_seconds,
        usage=usage,
        backend=backend,
        workflow=workflow,
    )
    return JSONResponse(
        status_code=status_code, content=result.model_dump()
    )


@app.get("/", response_class=HTMLResponse)
def home() -> str:
    """Return the task-entry page.

    Args:
        None.

    Returns:
        The HTML interface for the agent.
    """
    return HTML_PAGE


@app.get("/v1/health")
def control_health() -> dict[str, str]:
    """Return a framework-neutral control-plane health status."""
    return {
        "status": "healthy",
        "service": "bazai-control-plane",
    }


@app.post("/v1/context/assemble")
def assemble_context(
    request: ContextAssembleRequest,
    identity: tuple[str, str] = Depends(require_control_identity),
) -> dict[str, Any]:
    """Retrieve and assemble authorized context for an agent."""
    tenant_id, agent_id = identity
    try:
        return control_plane.assemble_context(
            tenant_id,
            agent_id,
            request,
        )
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


@app.post("/v1/context/search")
def search_context(
    request: ContextSearchRequest,
    identity: tuple[str, str] = Depends(require_control_identity),
) -> dict[str, Any]:
    """Search tenant and agent authorized memory."""
    tenant_id, agent_id = identity
    try:
        matches = control_plane.search_memory(
            tenant_id,
            agent_id,
            request,
        )
    except PermissionError as error:
        raise HTTPException(status_code=403, detail=str(error)) from error
    return {
        "tenant_id": tenant_id,
        "agent_id": agent_id,
        "matches": matches,
    }


@app.post("/v1/models/route")
def route_model(
    request: RouteRequest,
    identity: tuple[str, str] = Depends(require_control_identity),
) -> dict[str, Any]:
    """Select a deterministic policy-approved model route."""
    decision = control_plane.route_model(request)
    return {
        "tenant_id": identity[0],
        "agent_id": identity[1],
        "route": decision.model_dump(),
    }


@app.post("/v1/models/generate")
def generate_model(
    request: GenerateRequest,
    identity: tuple[str, str] = Depends(require_control_identity),
) -> dict[str, Any]:
    """Execute one request through the replaceable LLM gateway."""
    tenant_id, agent_id = identity
    route = control_plane.route_model(
        RouteRequest(
            classification=request.classification,
            residency="private"
            if request.classification == ContextTier.T3
            else None,
        )
    )
    if not route.approved:
        raise HTTPException(
            status_code=403,
            detail=route.reason,
        )
    if request.model and request.model != route.model:
        raise HTTPException(
            status_code=403,
            detail="Requested model is not the approved route.",
        )

    gateway_url = os.getenv(
        "BAZAI_LLM_GATEWAY_URL",
        "",
    ).strip()
    if not gateway_url:
        raise HTTPException(
            status_code=503,
            detail="LLM gateway is not configured.",
        )

    request_id = str(uuid4())
    payload: dict[str, Any] = {
        "model": route.model,
        "messages": request.messages,
        "temperature": request.temperature,
    }
    if request.max_tokens is not None:
        payload["max_tokens"] = request.max_tokens

    headers = {
        "Content-Type": "application/json",
        "X-Correlation-ID": request_id,
    }
    gateway_key = os.getenv(
        "BAZAI_LLM_GATEWAY_API_KEY",
        "",
    ).strip()
    if gateway_key:
        headers["Authorization"] = f"Bearer {gateway_key}"

    try:
        with httpx.Client(timeout=60.0) as client:
            response = client.post(
                f"{gateway_url.rstrip('/')}/v1/chat/completions",
                json=payload,
                headers=headers,
            )
            response.raise_for_status()
            result = response.json()
    except httpx.HTTPError:
        raise HTTPException(
            status_code=502,
            detail="LLM gateway could not complete the request.",
        ) from None

    usage = result.get("usage")
    usage_record = usage if isinstance(usage, dict) else {}
    recorded = control_plane.record_usage(
        tenant_id,
        agent_id,
        request_id,
        usage_record,
    )
    choices = result.get("choices")
    content = ""
    if isinstance(choices, list) and choices:
        message = choices[0].get("message")
        if isinstance(message, dict):
            content = str(message.get("content") or "")

    return {
        "request_id": request_id,
        "tenant_id": tenant_id,
        "agent_id": agent_id,
        "route": route.model_dump(),
        "response": content,
        "usage": recorded["usage"],
    }


@app.post("/v1/decisions/evaluate")
def evaluate_decision(
    request: DecisionEvaluationRequest,
    identity: tuple[str, str] = Depends(require_control_identity),
) -> dict[str, Any]:
    """Evaluate a narrow binary decision with calibrated confidence."""
    evaluator = _configured_decision_evaluator()
    if not evaluator.evaluators:
        raise HTTPException(
            status_code=503,
            detail=(
                "Set NEBIUS_API_KEY or GEMINI_API_KEY "
                "to enable decision intelligence."
            ),
        )
    try:
        result = evaluator.evaluate(request)
    except Exception as error:
        raise HTTPException(
            status_code=502,
            detail="Decision intelligence providers failed.",
        ) from error

    return {
        "tenant_id": identity[0],
        "agent_id": identity[1],
        "decision": result.model_dump(),
    }


@app.post("/v1/approvals/request")
def request_approval(
    request: ApprovalRequest,
    identity: tuple[str, str] = Depends(require_control_identity),
) -> dict[str, Any]:
    """Create a pending human approval request."""
    tenant_id, agent_id = identity
    return control_plane.create_approval(
        tenant_id,
        agent_id,
        request,
    )


@app.get("/v1/approvals/{approval_id}")
def get_approval(
    approval_id: str,
    identity: tuple[str, str] = Depends(require_control_identity),
) -> dict[str, Any]:
    """Retrieve a tenant-scoped approval."""
    record = control_plane.get_approval(identity[0], approval_id)
    if record is None:
        raise HTTPException(
            status_code=404,
            detail="Approval not found.",
        )
    return record


@app.get("/v1/usage/{request_id}")
def get_usage(
    request_id: str,
    identity: tuple[str, str] = Depends(require_control_identity),
) -> dict[str, Any]:
    """Retrieve tenant-scoped usage evidence."""
    record = control_plane.get_usage(identity[0], request_id)
    if record is None:
        raise HTTPException(
            status_code=404,
            detail="Usage record not found.",
        )
    return record


@app.post("/v1/agents/register")
def register_agent(
    registration: AgentRegistration,
    identity: tuple[str, str] = Depends(require_control_identity),
) -> dict[str, Any]:
    """Register a tenant-scoped agent and its tool allowlist."""
    tenant_id, _agent_id = identity
    if registration.agent_id != _agent_id:
        raise HTTPException(
            status_code=403,
            detail="Registered agent ID must match X-Agent-ID.",
        )
    return control_plane.register_agent(
        tenant_id,
        registration,
    )


def _configured_decision_evaluator(
) -> FallbackDecisionEvaluator:
    """Build Nebius-first decision fallback chain."""
    evaluators = []
    if os.getenv("NEBIUS_API_KEY", "").strip():
        evaluators.append(NebiusDecisionEvaluator())
    if os.getenv("GEMINI_API_KEY", "").strip():
        evaluators.append(GeminiDecisionEvaluator())
    return FallbackDecisionEvaluator(evaluators)


def _call_nebius_model(
    model_name: str,
    messages: list[dict[str, str]],
) -> tuple[str, dict[str, int], float]:
    """Call Nebius for approved public routes."""
    from openai import OpenAI

    api_key = os.getenv("NEBIUS_API_KEY", "").strip()
    base_url = os.getenv(
        "NEBIUS_BASE_URL",
        "https://api.tokenfactory.us-north1.nebius.com/v1/",
    ).strip()
    nebius_model = os.getenv(
        "NEBIUS_MODEL",
        "zai-org/GLM-5.4",
    ).strip()
    if not api_key:
        raise RuntimeError("Nebius is not configured.")

    client = OpenAI(
        base_url=base_url,
        api_key=api_key,
        timeout=60.0,
    )
    try:
        response = client.chat.completions.create(
            model=nebius_model,
            messages=messages,
        )
    finally:
        client.close()

    content = (
        str(response.choices[0].message.content or "")
        if response.choices
        else ""
    )
    usage_value = getattr(response, "usage", None)
    usage = {}
    if usage_value is not None:
        prompt_tokens = getattr(
            usage_value,
            "prompt_tokens",
            None,
        )
        completion_tokens = getattr(
            usage_value,
            "completion_tokens",
            None,
        )
        total_tokens = getattr(
            usage_value,
            "total_tokens",
            None,
        )
        if isinstance(prompt_tokens, int):
            usage["prompt_tokens"] = prompt_tokens
        if isinstance(completion_tokens, int):
            usage["completion_tokens"] = completion_tokens
        if isinstance(total_tokens, int):
            usage["total_tokens"] = total_tokens
    return content, usage, 0.0


def _call_approved_gateway_model(
    model_name: str,
    messages: list[dict[str, str]],
) -> tuple[str, dict[str, int], float]:
    """Call the configured OpenAI-compatible approved model gateway."""
    gateway_url = os.getenv(
        "BAZAI_LLM_GATEWAY_URL",
        "",
    ).strip()
    actual_model = {
        "approved-fast-chat": os.getenv(
            "BAZAI_FAST_MODEL",
            "approved-fast-chat",
        ),
        "approved-reasoning-chat": os.getenv(
            "BAZAI_REASONING_MODEL",
            "approved-reasoning-chat",
        ),
    }.get(model_name, model_name)

    if gateway_url:
        headers = {"Content-Type": "application/json"}
        gateway_key = os.getenv(
            "BAZAI_LLM_GATEWAY_API_KEY",
            "",
        ).strip()
        if gateway_key:
            headers["Authorization"] = f"Bearer {gateway_key}"

        try:
            with httpx.Client(timeout=60.0) as client:
                response = client.post(
                    f"{gateway_url.rstrip('/')}/v1/chat/completions",
                    json={
                        "model": actual_model,
                        "messages": messages,
                    },
                    headers=headers,
                )
                response.raise_for_status()
                result = response.json()

            choices = result.get("choices")
            content = ""
            if isinstance(choices, list) and choices:
                message = choices[0].get("message")
                if isinstance(message, dict):
                    content = str(
                        message.get("content") or ""
                    )

            usage_value = result.get("usage")
            usage = (
                {
                    str(key): int(value)
                    for key, value in usage_value.items()
                    if isinstance(value, (int, float))
                }
                if isinstance(usage_value, dict)
                else {}
            )
            cost_value = result.get("cost_usd", 0.0)
            cost = (
                float(cost_value)
                if isinstance(cost_value, (int, float))
                else 0.0
            )
            return content, usage, cost
        except Exception as error:  # noqa: BLE001
            logger.warning(
                "Primary LLM provider failed: %s",
                type(error).__name__,
            )

    public_models = {
        "approved-public-chat",
        "approved-fast-chat",
        "approved-reasoning-chat",
    }
    if model_name in public_models:
        try:
            return _call_nebius_model(
                model_name,
                messages,
            )
        except Exception as error:  # noqa: BLE001
            logger.warning(
                "Nebius fallback failed: %s",
                type(error).__name__,
            )

    raise RuntimeError(
        "No approved model provider completed the request."
    )


@app.post("/v1/workflows/langgraph/run")
def run_langgraph_workflow(
    request: LangGraphRunRequest,
    identity: tuple[str, str] = Depends(require_control_identity),
) -> dict[str, Any]:
    """Run the first governed LangGraph enterprise task."""
    tenant_id, agent_id = identity
    if control_plane.get_agent(tenant_id, agent_id) is None:
        raise HTTPException(
            status_code=403,
            detail="Agent is not registered.",
        )
    gateway_configured = bool(
        os.getenv("BAZAI_LLM_GATEWAY_URL", "").strip()
    )
    nebius_configured = bool(
        os.getenv("NEBIUS_API_KEY", "").strip()
    )
    if not gateway_configured and not nebius_configured:
        raise HTTPException(
            status_code=503,
            detail=(
                "No LLM gateway or Nebius provider is configured."
            ),
        )
    try:
        graphrag_url = os.getenv(
            "BAZAI_GRAPHRAG_MCP_URL",
            "",
        ).strip()
        graphrag_api_key = os.getenv(
            "BAZAI_GRAPHRAG_API_KEY",
            "",
        ).strip() or None
        portable_context = (
            AgenticGraphRAGAdapter(
                graphrag_url,
                graphrag_api_key,
            )
            if graphrag_url
            else None
        )
        slice = LangGraphVerticalSlice(
            control_plane,
            _call_approved_gateway_model,
            portable_context,
            _configured_decision_evaluator(),
        )
        report = slice.run(
            tenant_id,
            agent_id,
            request.task,
            request.model_role,
            request.context_items,
            request.decision_request,
        )
    except httpx.HTTPError:
        raise HTTPException(
            status_code=502,
            detail="LLM gateway could not complete the request.",
        ) from None

    if report.get("error") == "LLM gateway is not configured.":
        raise HTTPException(
            status_code=503,
            detail="LLM gateway is not configured.",
        )
    return report


def _is_provider_failure(error: BaseException) -> bool:
    """Identify model-provider failures in an exception chain.

    Args:
        error: The exception raised during agent execution.

    Returns:
        Whether the error represents an OpenAI or Swarms provider failure.
    """
    from openai import APIError

    swarms_provider_errors = {
        "AgentLLMError",
        "NetworkConnectionError",
    }
    return any(
        isinstance(cause, APIError)
        or type(cause).__name__ in swarms_provider_errors
        for cause in _exception_chain(error)
    )


def _execute_task(
    run_id: str,
    task: str,
    api_key: str,
    backend: AgentBackend,
    workflow: SwarmWorkflow,
) -> None:
    """Execute an accepted task and save its result for polling.

    Args:
        run_id: The identifier assigned to this task.
        task: The validated task text.
        api_key: The key used for this run.
        backend: The selected agent runtime.
        workflow: The selected Swarms workflow.

    Returns:
        None.
    """
    started_at = perf_counter()
    try:
        output, usage = run_agent(
            task=task,
            api_key=api_key,
            backend=backend,
            workflow=workflow,
        )
        result = TaskResponse(
            success=True,
            response=output,
            execution_seconds=perf_counter() - started_at,
            usage=usage,
            backend=backend,
            workflow=workflow,
        )
    except Exception as error:  # noqa: BLE001
        logger.error(
            "BazAI %s execution failed (%s).",
            backend,
            type(error).__name__,
        )
        if _has_timeout_cause(error):
            message = "The model request timed out. Please try again."
            status_code = 504
        elif _is_provider_failure(error):
            message = (
                "The model provider could not complete the request."
            )
            status_code = 502
        else:
            message = "The agent failed to execute the task."
            status_code = 500

        result = TaskResponse(
            success=False,
            error=message,
            error_type=type(error).__name__,
            execution_seconds=perf_counter() - started_at,
            backend=backend,
            workflow=workflow,
        )
        logger.info(
            "BazAI run %s ended with status %s.", run_id, status_code
        )

    with RUNS_LOCK:
        RUNS[run_id] = {
            "status": "completed" if result.success else "failed",
            "result": result.model_dump(),
        }


@app.post("/api/run", status_code=202, response_model=None)
def run_task(
    request: TaskRequest,
    background_tasks: BackgroundTasks,
) -> dict[str, str] | JSONResponse:
    """Validate and enqueue a task for the selected agent backend.

    Args:
        request: The validated user task and backend selection.
        background_tasks: FastAPI's in-process background task queue.

    Returns:
        A run identifier, or a structured error before execution starts.
    """
    api_key = (
        request.api_key.get_secret_value()
        if request.api_key is not None
        else ""
    ).strip() or os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key:
        return _json_error(
            "Enter an OpenAI API key or configure OPENAI_API_KEY for the server.",
            status_code=503,
            backend=request.backend,
            workflow=request.workflow,
        )

    if (
        request.backend == "openai_agents"
        and request.workflow != "single_agent"
    ):
        return _json_error(
            "Select the Swarms backend to use a Swarms workflow.",
            status_code=400,
            backend=request.backend,
            workflow=request.workflow,
        )

    validation_started_at = perf_counter()
    validation_status, validation_error = _validate_openai_key(
        api_key
    )
    if validation_error is not None:
        return _json_error(
            validation_error,
            status_code=validation_status or 502,
            execution_seconds=perf_counter() - validation_started_at,
            backend=request.backend,
            workflow=request.workflow,
        )

    run_id = str(uuid4())
    with RUNS_LOCK:
        RUNS[run_id] = {"status": "running", "result": None}
    background_tasks.add_task(
        _execute_task,
        run_id,
        request.task,
        api_key,
        request.backend,
        request.workflow,
    )
    return {"run_id": run_id}


@app.get("/api/runs/{run_id}", response_model=RunStatusResponse)
def get_run_status(run_id: str) -> RunStatusResponse:
    """Return the state and result of an accepted task.

    Args:
        run_id: The identifier returned by the task submission endpoint.

    Returns:
        The task's current status and its result when complete.
    """
    with RUNS_LOCK:
        run = RUNS.get(run_id)
        if run is None:
            raise HTTPException(
                status_code=404, detail="Run not found."
            )
        return RunStatusResponse(run_id=run_id, **run)


def _exception_chain(error: BaseException) -> list[BaseException]:
    """Return an exception and its chained causes without duplicates.

    Args:
        error: The exception raised during agent execution.

    Returns:
        The ordered exception chain.
    """
    chain: list[BaseException] = []
    current: BaseException | None = error

    while current is not None and current not in chain:
        chain.append(current)
        current = current.__cause__ or current.__context__

    return chain
