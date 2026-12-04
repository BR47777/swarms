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
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, SecretStr, field_validator

from bazai_agent.control_plane import (
    AgentRegistration,
    ApprovalRequest,
    AuthorizationRequest,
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
from bazai_agent.integrations import (
    AgentAutoloopAdapter,
    CredentialReference,
    GoModelGatewayAdapter,
    GoogleADKAdapter,
    IntegrationManager,
    IntegrationRegistration,
    IntegrationRegistry,
    MilvusMemoryAdapter,
    RedisMemoryAdapter,
    ScenarioRequest,
    WakuMemoryAdapter,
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
integration_registry = IntegrationRegistry()
integration_manager = IntegrationManager(integration_registry)
integration_registry.register(
    IntegrationRegistration(
        name="google-adk",
        kind="runtime",
        version="2.16.0",
        credential=CredentialReference(
            name="Nebius API key",
            environment_variable="NEBIUS_API_KEY",
        ),
    ),
    GoogleADKAdapter(
        model=os.getenv(
            "NEBIUS_MODEL",
            "zai-org/GLM-5.4",
        )
    ),
)
integration_registry.register(
    IntegrationRegistration(
        name="gomodel",
        kind="model-gateway",
        credential=CredentialReference(
            name="GoModel gateway key",
            environment_variable="BAZAI_LLM_GATEWAY_API_KEY",
            required=False,
        ),
    ),
    GoModelGatewayAdapter(),
)
integration_registry.register(
    IntegrationRegistration(
        name="agent-autoloop",
        kind="autonomous-execution",
        credential=CredentialReference(
            name="agent-autoloop API key",
            environment_variable="BAZAI_AGENT_AUTOLOOP_API_KEY",
            required=False,
        ),
    ),
    AgentAutoloopAdapter(),
)
integration_registry.register(
    IntegrationRegistration(
        name="waku-memory",
        kind="memory",
        credential=CredentialReference(
            name="Waku MCP key",
            environment_variable="BAZAI_WAKU_API_KEY",
            required=False,
        ),
    ),
    WakuMemoryAdapter(),
)
integration_registry.register(
    IntegrationRegistration(
        name="redis",
        kind="session-state",
        credential=CredentialReference(
            name="Redis connection URL",
            environment_variable="REDIS_URL",
            required=False,
        ),
    ),
    RedisMemoryAdapter(
        key_prefix=os.getenv(
            "REDIS_KEY_PREFIX",
            "agent-paradise:",
        )
    ),
)
integration_registry.register(
    IntegrationRegistration(
        name="milvus",
        kind="vector-memory",
        credential=CredentialReference(
            name="Milvus token",
            environment_variable="MILVUS_TOKEN",
            required=False,
        ),
    ),
    MilvusMemoryAdapter(
        collection=os.getenv(
            "MILVUS_COLLECTION",
            "agent_paradise_memory",
        )
    ),
)
UI_DIST_DIR = Path(__file__).with_name("ui") / "dist"
if UI_DIST_DIR.is_dir():
    app.mount(
        "/ui-assets",
        StaticFiles(directory=UI_DIST_DIR),
        name="ui-assets",
    )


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
    backend: Literal[
        "swarms",
        "openai_agents",
        "google_adk",
    ] = "openai_agents"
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
    <p>Submit a task to the OpenAI Agents SDK, Google ADK 2.16, or Swarms.</p>
    <form id="task-form">
      <label for="api-key">Provider API key</label>
      <input id="api-key" name="api_key" type="password" autocomplete="off" autocapitalize="off" spellcheck="false">
      <label for="backend">Agent backend</label>
      <select id="backend" name="backend">
        <option value="openai_agents">OpenAI Agents SDK</option>
        <option value="google_adk">Google ADK 2.16</option>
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


@app.get("/", response_class=HTMLResponse, response_model=None)
def home() -> str | FileResponse:
    """Return the task-entry page.

    Args:
        None.

    Returns:
        The HTML interface for the agent.
    """
    built_ui = UI_DIST_DIR / "index.html"
    if built_ui.is_file():
        return FileResponse(built_ui)
    return HTML_PAGE


@app.get("/v1/ui/surface")
def get_ui_surface() -> list[dict[str, Any]]:
    """Return the A2UI definition for the governed agent workspace."""
    catalog_id = "https://a2ui.org/specification/v0_9/catalogs/basic/catalog.json"

    def binding(path: str) -> dict[str, str]:
        return {"path": path}

    components = [
        {
            "id": "root",
            "component": "Column",
            "children": [
                "heading",
                "description",
                "task",
                "model_role",
                "decision_question",
                "decision_input",
                "submit",
                "status",
            ],
        },
        {
            "id": "heading",
            "component": "Text",
            "text": "Start a governed run",
        },
        {
            "id": "description",
            "component": "Text",
            "text": (
                "Describe the task. BazAI classifies context, selects "
                "an approved route, and verifies the outcome."
            ),
        },
        {
            "id": "task",
            "component": "TextField",
            "label": "What should the agent do?",
            "variant": "longText",
            "value": binding("/task"),
        },
        {
            "id": "model_role",
            "component": "TextField",
            "label": "Model profile",
            "variant": "shortText",
            "value": binding("/model_role"),
        },
        {
            "id": "decision_question",
            "component": "TextField",
            "label": "Optional decision check",
            "variant": "shortText",
            "value": binding("/decision_question"),
        },
        {
            "id": "decision_input",
            "component": "TextField",
            "label": "Decision evidence (optional)",
            "variant": "longText",
            "value": binding("/decision_input"),
        },
        {
            "id": "submit",
            "component": "Button",
            "child": "submit_label",
            "variant": "primary",
            "action": {
                "event": {
                    "name": "run_agent_task",
                    "context": {
                        "task": binding("/task"),
                        "model_role": binding("/model_role"),
                        "decision_question": binding(
                            "/decision_question"
                        ),
                        "decision_input": binding("/decision_input"),
                    },
                }
            },
        },
        {
            "id": "submit_label",
            "component": "Text",
            "text": "Run agent",
        },
        {
            "id": "status",
            "component": "Text",
            "text": binding("/status"),
        },
    ]
    return [
        {
            "version": "v0.9",
            "createSurface": {
                "surfaceId": "agent-workspace",
                "catalogId": catalog_id,
            },
        },
        {
            "version": "v0.9",
            "updateComponents": {
                "surfaceId": "agent-workspace",
                "components": components,
            },
        },
        {
            "version": "v0.9",
            "updateDataModel": {
                "surfaceId": "agent-workspace",
                "path": "/",
                "value": {
                    "task": "",
                    "model_role": "fast",
                    "decision_question": "",
                    "decision_input": "",
                    "status": "Ready",
                },
            },
        },
    ]


@app.get("/v1/health")
def control_health() -> dict[str, str]:
    """Return a framework-neutral control-plane health status."""
    return {
        "status": "healthy",
        "service": "bazai-control-plane",
    }


@app.get("/v1/integrations")
def list_integrations(
    identity: tuple[str, str] = Depends(require_control_identity),
) -> dict[str, Any]:
    """List registered Agent Paradise integrations."""
    del identity
    entries = integration_registry.list()
    return {
        "integrations": entries,
        "health": {
            entry["name"]: integration_registry.get(
                entry["name"]
            ).adapter.health()
            for entry in entries
        },
    }


@app.post("/v1/integrations/scenarios/run")
def run_integration_scenario(
    request: ScenarioRequest,
    identity: tuple[str, str] = Depends(require_control_identity),
    nebius_api_key: str | None = Header(
        default=None,
        alias="X-Nebius-Api-Key",
    ),
    waku_api_key: str | None = Header(
        default=None,
        alias="X-Waku-Api-Key",
    ),
    waku_url: str | None = Header(
        default=None,
        alias="X-Waku-Url",
    ),
    gomodel_api_key: str | None = Header(
        default=None,
        alias="X-GoModel-Api-Key",
    ),
    gomodel_url: str | None = Header(
        default=None,
        alias="X-GoModel-Url",
    ),
    redis_url: str | None = Header(
        default=None,
        alias="X-Redis-Url",
    ),
    milvus_uri: str | None = Header(
        default=None,
        alias="X-Milvus-Uri",
    ),
    milvus_token: str | None = Header(
        default=None,
        alias="X-Milvus-Token",
    ),
    autoloop_url: str | None = Header(
        default=None,
        alias="X-Agent-Autoloop-Url",
    ),
    autoloop_api_key: str | None = Header(
        default=None,
        alias="X-Agent-Autoloop-Api-Key",
    ),
) -> dict[str, Any]:
    """Execute one registered integration scenario."""
    tenant_id, agent_id = identity
    registration = control_plane.get_agent(
        tenant_id,
        agent_id,
    )
    if registration is None:
        raise HTTPException(
            status_code=403,
            detail="Register the agent before running integrations.",
        )
    permission = f"integration:{request.scenario}:execute"
    authorization = control_plane.authorize(
        tenant_id,
        agent_id,
        permission,
        f"tenant/{tenant_id}/integrations/{request.scenario}",
    )
    if not authorization["approved"] and not control_plane.authorize(
        tenant_id,
        agent_id,
        "integrations:execute",
        f"tenant/{tenant_id}/integrations/{request.scenario}",
    )["approved"]:
        raise HTTPException(
            status_code=403,
            detail="Agent is not authorized to execute integrations.",
        )

    credentials = {
        key: value.strip()
        for key, value in {
            "nebius_api_key": nebius_api_key,
            "waku_api_key": waku_api_key,
            "waku_url": waku_url,
            "gomodel_api_key": gomodel_api_key,
            "gomodel_url": gomodel_url,
            "redis_url": redis_url,
            "milvus_uri": milvus_uri,
            "milvus_token": milvus_token,
            "autoloop_url": autoloop_url,
            "autoloop_api_key": autoloop_api_key,
        }.items()
        if value and value.strip()
    }
    request.context["tenant_id"] = tenant_id
    request.context["agent_id"] = agent_id
    request.context["credentials"] = credentials
    result = integration_manager.execute_scenario(request)
    if not result.success:
        raise HTTPException(
            status_code=404
            if "not registered" in (result.error or "")
            else 502,
            detail=result.error or "Scenario execution failed.",
        )
    return result.model_dump()


@app.get("/v1/integrations/audit")
def integration_audit(
    identity: tuple[str, str] = Depends(require_control_identity),
) -> dict[str, Any]:
    """Return recent integration scenario audit records."""
    del identity
    return {"records": integration_manager.audit()}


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


@app.post("/v1/agents/authorize")
def authorize_agent(
    request: AuthorizationRequest,
    identity: tuple[str, str] = Depends(require_control_identity),
) -> dict[str, Any]:
    """Authorize a tenant-scoped agent permission and resource."""
    tenant_id, agent_id = identity
    return control_plane.authorize(
        tenant_id,
        agent_id,
        request.permission,
        request.resource,
    )


def _validate_provider_key(
    provider: str,
    api_key: str,
    base_url: str | None = None,
) -> dict[str, Any]:
    """Validate an OpenAI-compatible provider key without exposing it."""
    from openai import (
        APIConnectionError,
        APIError,
        AuthenticationError,
        OpenAI,
        OpenAIError,
    )

    client_options: dict[str, Any] = {
        "api_key": api_key,
        "timeout": 15.0,
    }
    if base_url:
        client_options["base_url"] = base_url

    client = None
    try:
        client = OpenAI(**client_options)
        client.models.list()
    except AuthenticationError:
        return {
            "valid": False,
            "message": "The provider rejected this API key.",
        }
    except APIConnectionError as error:
        logger.warning(
            "%s credential validation connection failed: %s",
            provider,
            type(error).__name__,
        )
        return {
            "valid": False,
            "message": "Could not connect to the provider.",
        }
    except APIError as error:
        logger.warning(
            "%s credential validation failed with status %s.",
            provider,
            getattr(error, "status_code", "unknown"),
        )
        return {
            "valid": False,
            "message": "The provider could not validate this key.",
        }
    except OpenAIError as error:
        logger.warning(
            "%s credential validation failed: %s",
            provider,
            type(error).__name__,
        )
        return {
            "valid": False,
            "message": "The provider could not validate this key.",
        }
    finally:
        if client is not None:
            client.close()

    return {
        "valid": True,
        "message": "Credentials accepted.",
    }


@app.post("/v1/providers/validate")
def validate_provider_keys(
    _identity: tuple[str, str] = Depends(require_control_identity),
    openai_api_key: str | None = Header(
        default=None,
        alias="X-OpenAI-Api-Key",
    ),
    nebius_api_key: str | None = Header(
        default=None,
        alias="X-Nebius-Api-Key",
    ),
) -> dict[str, dict[str, Any]]:
    """Validate supplied or server-configured provider credentials."""
    openai_key = (
        openai_api_key or os.getenv("OPENAI_API_KEY", "")
    ).strip()
    nebius_key = (
        nebius_api_key or os.getenv("NEBIUS_API_KEY", "")
    ).strip()
    nebius_base_url = os.getenv(
        "NEBIUS_BASE_URL",
        "https://api.tokenfactory.us-north1.nebius.com/v1/",
    ).strip()

    return {
        "openai": (
            _validate_provider_key("OpenAI", openai_key)
            if openai_key
            else {
                "valid": False,
                "message": "Enter an OpenAI API key.",
            }
        ),
        "nebius": (
            _validate_provider_key(
                "Nebius",
                nebius_key,
                nebius_base_url,
            )
            if nebius_key
            else {
                "valid": False,
                "message": "Enter a Nebius API key.",
            }
        ),
    }


def _configured_decision_evaluator(
    nebius_api_key: str | None = None,
) -> FallbackDecisionEvaluator:
    """Build Nebius-first decision fallback chain."""
    evaluators = []
    if nebius_api_key or os.getenv("NEBIUS_API_KEY", "").strip():
        evaluators.append(
            NebiusDecisionEvaluator(api_key=nebius_api_key)
        )
    if os.getenv("GEMINI_API_KEY", "").strip():
        evaluators.append(GeminiDecisionEvaluator())
    return FallbackDecisionEvaluator(evaluators)


def _call_nebius_model(
    model_name: str,
    messages: list[dict[str, str]],
    api_key: str | None = None,
) -> tuple[str, dict[str, int], float]:
    """Call Nebius for approved public routes."""
    provider_key = (
        api_key or os.getenv("NEBIUS_API_KEY", "")
    ).strip()
    base_url = os.getenv(
        "NEBIUS_BASE_URL",
        "https://api.tokenfactory.us-north1.nebius.com/v1/",
    ).strip()
    nebius_model = os.getenv(
        "NEBIUS_MODEL",
        "zai-org/GLM-5.4",
    ).strip()
    if not provider_key:
        raise RuntimeError("Nebius is not configured.")

    return _call_openai_compatible_model(
        provider_key,
        nebius_model,
        messages,
        base_url,
    )


def _call_openai_compatible_model(
    api_key: str,
    model: str,
    messages: list[dict[str, str]],
    base_url: str | None = None,
) -> tuple[str, dict[str, int], float]:
    """Call a chat-completions provider and normalize usage."""
    from openai import OpenAI

    client_options: dict[str, Any] = {
        "api_key": api_key,
        "timeout": 60.0,
    }
    if base_url:
        client_options["base_url"] = base_url
    client = OpenAI(**client_options)
    try:
        response = client.chat.completions.create(
            model=model,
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


def _call_openai_model(
    model_name: str,
    messages: list[dict[str, str]],
    api_key: str | None = None,
) -> tuple[str, dict[str, int], float]:
    """Call OpenAI for approved public routes."""
    provider_key = (
        api_key or os.getenv("OPENAI_API_KEY", "")
    ).strip()
    if not provider_key:
        raise RuntimeError("OpenAI is not configured.")

    model_setting = (
        "BAZAI_OPENAI_REASONING_MODEL"
        if model_name == "approved-reasoning-chat"
        else "BAZAI_OPENAI_FAST_MODEL"
    )
    default_model = (
        "gpt-4.1"
        if model_name == "approved-reasoning-chat"
        else "gpt-4.1-mini"
    )
    model = os.getenv(model_setting, default_model).strip()
    return _call_openai_compatible_model(
        provider_key,
        model,
        messages,
    )


def _call_approved_gateway_model(
    model_name: str,
    messages: list[dict[str, str]],
    *,
    provider: Literal["openai", "nebius"] | None = None,
    openai_api_key: str | None = None,
    nebius_api_key: str | None = None,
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
    if model_name in public_models and provider == "openai":
        try:
            return _call_openai_model(
                model_name,
                messages,
                openai_api_key,
            )
        except Exception as error:
            fallback_key = (
                nebius_api_key
                or os.getenv("NEBIUS_API_KEY", "")
            ).strip()
            if not fallback_key:
                raise
            logger.warning(
                "OpenAI failed; using Nebius public-route fallback: %s",
                type(error).__name__,
            )
            return _call_nebius_model(
                model_name,
                messages,
                fallback_key,
            )
    if model_name in public_models and provider == "nebius":
        return _call_nebius_model(
            model_name,
            messages,
            nebius_api_key,
        )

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
    provider: Literal["openai", "nebius"] | None = Header(
        default=None,
        alias="X-Model-Provider",
    ),
    openai_api_key: str | None = Header(
        default=None,
        alias="X-OpenAI-Api-Key",
    ),
    nebius_api_key: str | None = Header(
        default=None,
        alias="X-Nebius-Api-Key",
    ),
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
    selected_key = ""
    if provider == "openai":
        selected_key = (
            openai_api_key or os.getenv("OPENAI_API_KEY", "")
        ).strip()
    elif provider == "nebius":
        selected_key = (
            nebius_api_key or os.getenv("NEBIUS_API_KEY", "")
        ).strip()
    elif not gateway_configured:
        selected_key = os.getenv("NEBIUS_API_KEY", "").strip()

    if provider and not selected_key:
        raise HTTPException(
            status_code=503,
            detail=f"No validated {provider} API key was supplied.",
        )
    if not gateway_configured and not selected_key:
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
            lambda model_name, messages: _call_approved_gateway_model(
                model_name,
                messages,
                provider=provider,
                openai_api_key=openai_api_key,
                nebius_api_key=nebius_api_key,
            ),
            portable_context,
            _configured_decision_evaluator(nebius_api_key),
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
    ).strip()
    if not api_key and request.backend == "google_adk":
        api_key = os.getenv("NEBIUS_API_KEY", "").strip()
    if not api_key and request.backend != "google_adk":
        api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key:
        expected = (
            "NEBIUS_API_KEY"
            if request.backend == "google_adk"
            else "OPENAI_API_KEY"
        )
        message = (
            f"Enter a Nebius API key or configure "
            f"{expected} for the server."
            if request.backend == "google_adk"
            else (
                "Enter an OpenAI API key or configure "
                "OPENAI_API_KEY for the server."
            )
        )
        return _json_error(
            message,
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
    if request.backend != "google_adk":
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
