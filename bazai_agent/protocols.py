"""Inbound A2A and legacy ACP compatibility routes."""

import hmac
import os
from typing import Any
from uuid import uuid4

from fastapi import APIRouter, Depends, Header, HTTPException
from fastapi.responses import JSONResponse
from starlette.concurrency import run_in_threadpool

from bazai_agent.execution import run_protocol_task

router = APIRouter()
ACP_AGENT_ID = "bazai-agent"


def require_protocol_key(
    authorization: str | None = Header(default=None),
) -> None:
    """Require the configured bearer token for protocol execution routes.

    Args:
        authorization: The incoming Authorization header.

    Returns:
        None when the caller is authorized.
    """
    expected_key = os.getenv("BAZAI_PROTOCOL_API_KEY", "").strip()
    if not expected_key:
        raise HTTPException(
            status_code=503,
            detail="Protocol endpoints are not configured.",
        )

    provided_key = ""
    if authorization and authorization.startswith("Bearer "):
        provided_key = authorization.removeprefix("Bearer ").strip()
    if not provided_key or not hmac.compare_digest(
        provided_key, expected_key
    ):
        raise HTTPException(
            status_code=401,
            detail="Invalid protocol credentials.",
            headers={"WWW-Authenticate": "Bearer"},
        )


def _public_base_url() -> str:
    """Return the externally reachable base URL advertised in protocol cards.

    Args:
        None.

    Returns:
        The configured public URL or a localhost development URL.
    """
    return os.getenv(
        "BAZAI_PUBLIC_URL", "http://localhost:8000"
    ).rstrip("/")


def _a2a_text(payload: dict[str, Any]) -> str | None:
    """Extract text from an A2A SendMessage request.

    Args:
        payload: A JSON-RPC request payload.

    Returns:
        Joined text content, or None when no text was provided.
    """
    params = payload.get("params")
    if not isinstance(params, dict):
        return None

    message = params.get("message")
    if not isinstance(message, dict):
        return None

    parts = message.get("parts")
    if not isinstance(parts, list):
        return None

    text = [
        part["text"]
        for part in parts
        if isinstance(part, dict)
        and isinstance(part.get("text"), str)
        and part["text"].strip()
    ]
    return "\n".join(text) or None


def _acp_text(payload: dict[str, Any]) -> str | None:
    """Extract text content from the legacy ACP run input.

    Args:
        payload: An ACP run request payload.

    Returns:
        Joined text content, or None when no text was provided.
    """
    messages = payload.get("input")
    if not isinstance(messages, list):
        return None

    text: list[str] = []
    for message in messages:
        if not isinstance(message, dict):
            continue
        parts = message.get("parts", [])
        if not isinstance(parts, list):
            continue
        for part in parts:
            if (
                isinstance(part, dict)
                and isinstance(part.get("content_type"), str)
                and part["content_type"].startswith("text/")
                and isinstance(part.get("content"), str)
                and part["content"].strip()
            ):
                text.append(part["content"])

    return "\n".join(text) or None


@router.get("/.well-known/agent-card.json")
def a2a_agent_card() -> dict[str, Any]:
    """Publish BazAI's A2A agent card.

    Args:
        None.

    Returns:
        An A2A-compatible agent card.
    """
    return {
        "name": "BazAI Agent",
        "description": "Runs tasks using the configured BazAI agent backend.",
        "url": f"{_public_base_url()}/a2a",
        "version": "1.0.0",
        "supportedInterfaces": [
            {
                "url": f"{_public_base_url()}/a2a",
                "protocolBinding": "JSONRPC",
                "protocolVersion": "1.0",
            }
        ],
        "capabilities": {
            "streaming": False,
            "pushNotifications": False,
        },
        "defaultInputModes": ["text/plain"],
        "defaultOutputModes": ["text/plain"],
        "skills": [
            {
                "id": "general-task",
                "name": "General task execution",
                "description": "Run a text task with the configured agent.",
                "tags": ["general"],
                "examples": [],
                "inputModes": ["text/plain"],
                "outputModes": ["text/plain"],
            }
        ],
    }


@router.post("/a2a", dependencies=[Depends(require_protocol_key)])
async def a2a_send_message(payload: dict[str, Any]) -> JSONResponse:
    """Handle a synchronous A2A SendMessage JSON-RPC request.

    Args:
        payload: A JSON-RPC request containing an A2A text message.

    Returns:
        A JSON-RPC result or protocol error.
    """
    request_id = payload.get("id")
    if (
        payload.get("jsonrpc") != "2.0"
        or payload.get("method") != "SendMessage"
    ):
        return JSONResponse(
            {
                "jsonrpc": "2.0",
                "id": request_id,
                "error": {
                    "code": -32600,
                    "message": "Expected a JSON-RPC SendMessage request.",
                },
            },
            status_code=400,
        )

    task = _a2a_text(payload)
    if task is None:
        return JSONResponse(
            {
                "jsonrpc": "2.0",
                "id": request_id,
                "error": {
                    "code": -32602,
                    "message": "The request must contain text input.",
                },
            },
            status_code=400,
        )

    try:
        response = await run_in_threadpool(run_protocol_task, task)
    except Exception as error:  # noqa: BLE001
        return JSONResponse(
            {
                "jsonrpc": "2.0",
                "id": request_id,
                "error": {
                    "code": -32000,
                    "message": "Agent execution failed.",
                    "data": {"type": type(error).__name__},
                },
            },
            status_code=502,
        )

    return JSONResponse(
        {
            "jsonrpc": "2.0",
            "id": request_id,
            "result": {
                "message": {
                    "role": "ROLE_AGENT",
                    "messageId": str(uuid4()),
                    "parts": [{"text": response}],
                }
            },
        }
    )


@router.get("/agents")
def acp_agents() -> dict[str, list[dict[str, Any]]]:
    """List the BazAI agent using the legacy ACP discovery shape.

    Args:
        None.

    Returns:
        A list containing the text-only BazAI agent descriptor.
    """
    return {
        "agents": [
            {
                "name": ACP_AGENT_ID,
                "description": "Runs tasks using the configured BazAI backend.",
                "input_content_types": ["text/plain"],
                "output_content_types": ["text/plain"],
            }
        ]
    }


@router.post(
    "/runs",
    dependencies=[Depends(require_protocol_key)],
)
def acp_run(payload: dict[str, Any]) -> JSONResponse:
    """Handle a synchronous text-only legacy ACP run request.

    Args:
        payload: An ACP run request containing a BazAI agent and text input.

    Returns:
        An ACP-compatible completed run or a safe error response.
    """
    if payload.get("agent_name") != ACP_AGENT_ID:
        raise HTTPException(
            status_code=404, detail="ACP agent not found."
        )
    if payload.get("mode", "sync") != "sync":
        raise HTTPException(
            status_code=422,
            detail="Only synchronous ACP runs are supported.",
        )

    task = _acp_text(payload)
    if task is None:
        raise HTTPException(
            status_code=422,
            detail="The request must contain text input.",
        )

    try:
        response = run_protocol_task(task)
    except Exception as error:  # noqa: BLE001
        return JSONResponse(
            {
                "run_id": str(uuid4()),
                "status": "failed",
                "error": {
                    "message": "Agent execution failed.",
                    "type": type(error).__name__,
                },
            },
            status_code=502,
        )

    return JSONResponse(
        {
            "run_id": str(uuid4()),
            "status": "completed",
            "output": [
                {
                    "role": "assistant",
                    "parts": [
                        {
                            "content_type": "text/plain",
                            "content": response,
                        }
                    ],
                }
            ],
        }
    )
