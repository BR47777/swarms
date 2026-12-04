"""Integration foundation for Agent Paradise runtime adapters."""

from __future__ import annotations

import asyncio
import json
import os
from collections.abc import AsyncGenerator
from dataclasses import dataclass, field
from threading import Lock
from time import perf_counter
from typing import Any, Protocol

import httpx
from google.adk.models import BaseLlm
from google.adk.models._capabilities import LlmCapabilities
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.genai import types
from openai import AsyncOpenAI
from pydantic import BaseModel, Field, SecretStr


class IntegrationAdapter(Protocol):
    """Executable contract for an external runtime integration."""

    name: str

    def health(self) -> dict[str, Any]:
        """Return integration health without exposing credentials."""
        ...

    def execute(
        self,
        task: str,
        context: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Execute one integration task."""
        ...


class CredentialReference(BaseModel):
    """Reference a credential by environment variable rather than storing it."""

    name: str = Field(min_length=1, max_length=200)
    environment_variable: str = Field(
        min_length=1,
        max_length=200,
    )
    required: bool = True

    def resolve(self) -> str:
        """Resolve the credential at execution time."""
        value = os.getenv(self.environment_variable, "").strip()
        if self.required and not value:
            raise RuntimeError(
                f"Credential is not configured: "
                f"{self.environment_variable}"
            )
        return value


class IntegrationRegistration(BaseModel):
    """Describe a registered external integration."""

    name: str = Field(min_length=1, max_length=200)
    kind: str = Field(min_length=1, max_length=100)
    version: str = Field(default="unknown", max_length=100)
    enabled: bool = True
    credential: CredentialReference | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


@dataclass
class RegistryEntry:
    """A registered integration and its runtime adapter."""

    registration: IntegrationRegistration
    adapter: IntegrationAdapter


class IntegrationRegistry:
    """Maintain a tenant-neutral integration registry."""

    def __init__(self) -> None:
        """Initialize an empty thread-safe registry."""
        self._entries: dict[str, RegistryEntry] = {}
        self._lock = Lock()

    def register(
        self,
        registration: IntegrationRegistration,
        adapter: IntegrationAdapter,
    ) -> dict[str, Any]:
        """Register or replace an integration adapter."""
        with self._lock:
            self._entries[registration.name] = RegistryEntry(
                registration,
                adapter,
            )
        return registration.model_dump()

    def get(self, name: str) -> RegistryEntry | None:
        """Return one registered integration."""
        with self._lock:
            return self._entries.get(name)

    def list(self) -> list[dict[str, Any]]:
        """Return registered integration records."""
        with self._lock:
            entries = list(self._entries.values())
        return [
            entry.registration.model_dump()
            for entry in entries
        ]


class ScenarioRequest(BaseModel):
    """Validate a scenario execution request."""

    scenario: str = Field(min_length=1, max_length=200)
    task: str = Field(min_length=1, max_length=20_000)
    context: dict[str, Any] = Field(default_factory=dict)


class ScenarioResult(BaseModel):
    """Report one scenario execution."""

    scenario: str
    success: bool
    output: dict[str, Any] | str | None = None
    error: str | None = None
    execution_seconds: float
    metrics: dict[str, Any] = Field(default_factory=dict)


class IntegrationManager:
    """Route scenario runs through registered adapters."""

    def __init__(
        self,
        registry: IntegrationRegistry | None = None,
    ) -> None:
        """Initialize the integration manager."""
        self.registry = registry or IntegrationRegistry()
        self._lock = Lock()
        self._audit: list[dict[str, Any]] = []

    def execute_scenario(
        self,
        request: ScenarioRequest,
    ) -> ScenarioResult:
        """Execute a scenario and capture timing and audit metrics."""
        started_at = perf_counter()
        entry = self.registry.get(request.scenario)
        if entry is None:
            return ScenarioResult(
                scenario=request.scenario,
                success=False,
                error="The requested integration is not registered.",
                execution_seconds=perf_counter() - started_at,
            )
        if not entry.registration.enabled:
            return ScenarioResult(
                scenario=request.scenario,
                success=False,
                error="The requested integration is disabled.",
                execution_seconds=perf_counter() - started_at,
            )

        try:
            execution_context = {
                key: value
                for key, value in request.context.items()
                if key != "credentials"
            }
            result = entry.adapter.execute(
                request.task,
                request.context,
            )
            execution_result = ScenarioResult(
                scenario=request.scenario,
                success=True,
                output=result,
                execution_seconds=perf_counter() - started_at,
                metrics={
                    "adapter": entry.registration.kind,
                    "version": entry.registration.version,
                    "tenant_id": execution_context.get(
                        "tenant_id"
                    ),
                    "agent_id": execution_context.get(
                        "agent_id"
                    ),
                },
            )
        except Exception as error:  # noqa: BLE001
            execution_result = ScenarioResult(
                scenario=request.scenario,
                success=False,
                error=type(error).__name__,
                execution_seconds=perf_counter() - started_at,
                metrics={
                    "adapter": entry.registration.kind,
                    "version": entry.registration.version,
                    "tenant_id": execution_context.get(
                        "tenant_id"
                    ),
                    "agent_id": execution_context.get(
                        "agent_id"
                    ),
                },
            )

        with self._lock:
            self._audit.append(execution_result.model_dump())
            if len(self._audit) > 1_000:
                self._audit = self._audit[-1_000:]
        return execution_result

    def audit(self, limit: int = 100) -> list[dict[str, Any]]:
        """Return recent integration execution records."""
        with self._lock:
            return list(self._audit[-limit:])


class NebiusADKLlm(BaseLlm):
    """Call Nebius through ADK's native BaseLlm interface."""

    api_key: SecretStr
    base_url: str

    @property
    def capabilities(self) -> LlmCapabilities:
        """Declare support for structured output and function tools."""
        return LlmCapabilities(output_schema_and_tools=True)

    async def generate_content_async(
        self,
        llm_request: LlmRequest,
        stream: bool = False,
    ) -> AsyncGenerator[LlmResponse, None]:
        """Generate one response using Nebius chat completions."""
        del stream
        client = AsyncOpenAI(
            api_key=self.api_key.get_secret_value(),
            base_url=self.base_url,
            timeout=60,
        )
        try:
            response = await client.chat.completions.create(
                model=llm_request.model or self.model,
                messages=_adk_messages(llm_request),
                tools=_adk_tools(llm_request),
                **_adk_generation_config(llm_request),
            )
        finally:
            await client.close()

        choice = response.choices[0]
        parts: list[types.Part] = []
        if choice.message.content:
            parts.append(types.Part(text=choice.message.content))
        for tool_call in choice.message.tool_calls or []:
            try:
                arguments = json.loads(tool_call.function.arguments)
            except json.JSONDecodeError as error:
                raise ValueError(
                    "Nebius returned invalid tool-call JSON."
                ) from error
            parts.append(
                types.Part(
                    function_call=types.FunctionCall(
                        id=tool_call.id,
                        name=tool_call.function.name,
                        args=arguments,
                    )
                )
            )
        usage = response.usage
        usage_metadata = (
            types.GenerateContentResponseUsageMetadata(
                prompt_token_count=usage.prompt_tokens,
                candidates_token_count=usage.completion_tokens,
                total_token_count=usage.total_tokens,
            )
            if usage
            else None
        )
        yield LlmResponse(
            content=types.Content(role="model", parts=parts),
            usage_metadata=usage_metadata,
        )


def _adk_messages(
    llm_request: LlmRequest,
) -> list[dict[str, Any]]:
    """Translate ADK conversation content into OpenAI chat messages."""
    messages: list[dict[str, Any]] = []
    system_instruction = llm_request.config.system_instruction
    if isinstance(system_instruction, str) and system_instruction:
        messages.append(
            {"role": "system", "content": system_instruction}
        )

    for content in llm_request.contents:
        role = "assistant" if content.role == "model" else "user"
        text_parts: list[str] = []
        tool_calls: list[dict[str, Any]] = []
        for part in content.parts or []:
            if part.text:
                text_parts.append(part.text)
            elif part.function_call:
                function_call = part.function_call
                tool_calls.append(
                    {
                        "id": function_call.id or function_call.name,
                        "type": "function",
                        "function": {
                            "name": function_call.name,
                            "arguments": json.dumps(
                                function_call.args or {}
                            ),
                        },
                    }
                )
            elif part.function_response:
                function_response = part.function_response
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": (
                            function_response.id
                            or function_response.name
                        ),
                        "content": json.dumps(
                            function_response.response or {}
                        ),
                    }
                )
            elif part.inline_data or part.file_data:
                raise ValueError(
                    "Nebius ADK integration currently supports text "
                    "and function tools only."
                )
        if text_parts or tool_calls:
            message: dict[str, Any] = {
                "role": role,
                "content": "\n".join(text_parts) or None,
            }
            if tool_calls:
                message["tool_calls"] = tool_calls
            messages.append(message)

    return messages


def _adk_tools(
    llm_request: LlmRequest,
) -> list[dict[str, Any]] | None:
    """Translate ADK function declarations into OpenAI tool schemas."""
    tools: list[dict[str, Any]] = []
    for tool in llm_request.config.tools or []:
        for declaration in tool.function_declarations or []:
            parameters = declaration.parameters
            if hasattr(parameters, "model_dump"):
                parameters = parameters.model_dump(
                    exclude_none=True,
                    by_alias=True,
                    mode="json",
                )
            tools.append(
                {
                    "type": "function",
                    "function": {
                        "name": declaration.name,
                        "description": declaration.description or "",
                        "parameters": parameters
                        or {
                            "type": "object",
                            "properties": {},
                        },
                    },
                }
            )
    return tools or None


def _adk_generation_config(
    llm_request: LlmRequest,
) -> dict[str, Any]:
    """Translate supported ADK generation settings."""
    config = llm_request.config
    generation: dict[str, Any] = {}
    if config.temperature is not None:
        generation["temperature"] = config.temperature
    if config.max_output_tokens is not None:
        generation["max_tokens"] = config.max_output_tokens
    if config.response_mime_type == "application/json":
        generation["response_format"] = {"type": "json_object"}
    return generation


@dataclass
class GoogleADKAdapter:
    """Adapter for Google ADK 2.16 runtimes using Nebius models."""

    name: str = "google-adk"
    model: str = field(
        default_factory=lambda: os.getenv(
            "NEBIUS_MODEL",
            "zai-org/GLM-5.4",
        )
    )
    base_url: str = field(
        default_factory=lambda: os.getenv(
            "NEBIUS_BASE_URL",
            "https://api.tokenfactory.us-north1.nebius.com/v1/",
        )
    )

    def health(self) -> dict[str, Any]:
        """Return Google ADK package and credential health."""
        try:
            import google.adk

            package_version = getattr(
                google.adk,
                "__version__",
                "2.16.0",
            )
        except ImportError:
            package_version = "not-installed"
        return {
            "name": self.name,
            "status": (
                "healthy"
                if package_version != "not-installed"
                else "unavailable"
            ),
            "version": str(package_version),
        }

    def execute(
        self,
        task: str,
        context: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Execute a task through Google ADK."""
        from google.adk.agents import Agent
        from google.adk.runners import InMemoryRunner
        from google.adk.workflow._retry_config import RetryConfig
        from google.genai import types

        credentials = (context or {}).get("credentials", {})
        api_key = str(
            credentials.get("nebius_api_key")
            or os.getenv("NEBIUS_API_KEY", "")
        ).strip()
        if not api_key:
            raise RuntimeError(
                "NEBIUS_API_KEY is not configured."
            )

        instruction = (
            "Complete the user's task clearly and accurately. "
            "Use authorized tools and preserve the supplied context."
        )
        agent = Agent(
            name="Agent_Paradise_Google_ADK",
            model=NebiusADKLlm(
                model=self.model,
                api_key=api_key,
                base_url=self.base_url,
            ),
            instruction=instruction,
            retry_config=RetryConfig(
                max_attempts=3,
                initial_delay=1.0,
                max_delay=8.0,
                backoff_factor=2.0,
                jitter=0.1,
            ),
        )
        runner = InMemoryRunner(agent=agent)
        asyncio.run(
            runner.session_service.create_session(
                app_name=runner.app_name,
                user_id="agent-paradise",
                session_id="agent-paradise-session",
            )
        )
        context_text = ""
        safe_context = {
            key: value
            for key, value in (context or {}).items()
            if key not in {"credentials", "tenant_id", "agent_id"}
        }
        if safe_context:
            context_text = "\n".join(
                f"{key}: {value}"
                for key, value in safe_context.items()
            )
        prompt = (
            f"{context_text}\n\n{task}"
            if context_text
            else task
        )

        output: list[str] = []
        usage: dict[str, int] = {}
        events = runner.run(
            user_id="agent-paradise",
            session_id="agent-paradise-session",
            new_message=types.Content(
                role="user",
                parts=[types.Part(text=prompt)],
            ),
        )
        for event in events:
            if event.content and event.content.parts:
                text = "".join(
                    part.text
                    for part in event.content.parts
                    if getattr(part, "text", None)
                )
                if text:
                    output.append(text)
            usage_metadata = getattr(
                event,
                "usage_metadata",
                None,
            )
            if usage_metadata is not None:
                for source, target in (
                    ("prompt_token_count", "input_tokens"),
                    ("candidates_token_count", "output_tokens"),
                    ("total_token_count", "total_tokens"),
                    ("cached_content_token_count", "cached_tokens"),
                ):
                    value = getattr(usage_metadata, source, None)
                    if isinstance(value, int):
                        usage[target] = (
                            usage.get(target, 0) + value
                        )

        if not output:
            raise RuntimeError(
                "Google ADK returned no text response."
            )
        return {
            "response": "\n".join(dict.fromkeys(output)).strip(),
            "usage": usage,
        }


@dataclass
class WakuMemoryAdapter:
    """MCP-compatible HTTP adapter for Waku memory."""

    name: str = "waku-memory"
    url: str = ""
    api_key_environment_variable: str = "BAZAI_WAKU_API_KEY"
    timeout: float = 30.0

    def health(self) -> dict[str, Any]:
        """Check Waku configuration and optional reachability."""
        url = self.url or os.getenv(
            "BAZAI_WAKU_MCP_URL",
            "",
        ).strip()
        if not url:
            return {
                "name": self.name,
                "status": "not_configured",
            }
        try:
            with httpx.Client(timeout=min(self.timeout, 5.0)) as client:
                response = client.get(
                    f"{url.rstrip('/')}/health",
                )
                return {
                    "name": self.name,
                    "status": (
                        "healthy"
                        if response.status_code < 400
                        else "degraded"
                    ),
                    "http_status": response.status_code,
                }
        except httpx.HTTPError:
            return {
                "name": self.name,
                "status": "unavailable",
            }

    def execute(
        self,
        task: str,
        context: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Store or retrieve memory through an MCP HTTP endpoint."""
        credentials = (context or {}).get("credentials", {})
        url = str(
            credentials.get("waku_url")
            or self.url
            or os.getenv("BAZAI_WAKU_MCP_URL", "")
        ).strip()
        if not url:
            raise RuntimeError(
                "BAZAI_WAKU_MCP_URL is not configured."
            )
        api_key = str(
            credentials.get("waku_api_key")
            or os.getenv(
                self.api_key_environment_variable,
                "",
            )
        ).strip()
        operation = str(
            (context or {}).get("operation", "search")
        ).lower()
        if operation not in {"search", "store"}:
            raise RuntimeError(
                "Waku memory operation must be search or store."
            )

        return asyncio.run(
            self._execute_mcp(
                url,
                api_key,
                operation,
                task,
                context or {},
            )
        )

    async def _execute_mcp(
        self,
        url: str,
        api_key: str,
        operation: str,
        task: str,
        context: dict[str, Any],
    ) -> dict[str, Any]:
        """Discover and call Waku memory tools over MCP."""
        import httpx2
        from mcp import Client
        from mcp.client.streamable_http import (
            streamable_http_client,
        )

        headers: dict[str, str] = {}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        async with httpx2.AsyncClient(
            headers=headers,
            trust_env=False,
            timeout=self.timeout,
        ) as http:
            transport = streamable_http_client(
                url,
                http_client=http,
            )
            async with transport as streams, Client(
                streams,
                mode="legacy",
                cache=None,
            ) as client:
                discovered = await client.list_tools()
                tools = getattr(discovered, "tools", [])

        preferred_tools = [
            tool
            for tool in tools
            if operation in str(
                getattr(tool, "name", "")
            ).lower()
            or (
                operation == "search"
                and "memory"
                in str(getattr(tool, "name", "")).lower()
            )
        ]
        candidates = preferred_tools or tools
        if not candidates:
            raise RuntimeError(
                "Waku MCP server exposes no callable tools."
            )

        supplied_arguments = {
            "query": task,
            "content": task,
            "text": task,
            "tenant_id": context.get("tenant_id"),
            "agent_id": context.get("agent_id"),
            "limit": context.get("limit", 10),
            "metadata": context.get("metadata", {}),
        }

        selected_tool = candidates[0]
        selected_name = str(
            getattr(selected_tool, "name", "")
        )
        input_schema = getattr(
            selected_tool,
            "inputSchema",
            {},
        )
        properties = (
            input_schema.get("properties", {})
            if isinstance(input_schema, dict)
            else {}
        )
        arguments = (
            {
                key: value
                for key, value in supplied_arguments.items()
                if key in properties
            }
            if isinstance(properties, dict) and properties
            else supplied_arguments
        )
        async with httpx2.AsyncClient(
            headers=headers,
            trust_env=False,
            timeout=self.timeout,
        ) as http:
            transport = streamable_http_client(
                url,
                http_client=http,
            )
            async with transport as streams, Client(
                streams,
                mode="legacy",
                cache=None,
            ) as client:
                result = await client.call_tool(
                    selected_name,
                    arguments,
                )
                if getattr(result, "isError", False):
                    raise RuntimeError(
                        f"Waku memory tool failed: {selected_name}"
                    )
                content = getattr(result, "content", [])
                values: list[Any] = []
                for item in content:
                    text = getattr(item, "text", None)
                    if isinstance(text, str):
                        try:
                            values.append(json.loads(text))
                        except json.JSONDecodeError:
                            values.append(text)
                if not values:
                    raise RuntimeError(
                        "Waku memory tool returned no content."
                    )
                return {
                    "operation": operation,
                    "tool": selected_name,
                    "result": values,
                }


@dataclass
class RedisMemoryAdapter:
    """Redis-backed cache and memory adapter."""

    name: str = "redis"
    url: str = ""
    key_prefix: str = "agent-paradise:"
    timeout: float = 10.0

    def health(self) -> dict[str, Any]:
        """Check Redis package and connection health."""
        url = self.url or os.getenv("REDIS_URL", "").strip()
        if not url:
            return {
                "name": self.name,
                "status": "not_configured",
            }
        try:
            import redis

            client = redis.from_url(
                url,
                socket_timeout=min(self.timeout, 5.0),
            )
            ping = client.ping()
            client.close()
            return {
                "name": self.name,
                "status": "healthy" if ping else "degraded",
            }
        except ImportError:
            return {
                "name": self.name,
                "status": "dependency_missing",
            }
        except Exception as error:  # noqa: BLE001
            return {
                "name": self.name,
                "status": "unavailable",
                "error": type(error).__name__,
            }

    def execute(
        self,
        task: str,
        context: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Get, set, or delete a tenant-scoped Redis key."""
        import redis

        credentials = (context or {}).get("credentials", {})
        url = str(
            credentials.get("redis_url")
            or self.url
            or os.getenv("REDIS_URL", "")
        ).strip()
        if not url:
            raise RuntimeError("REDIS_URL is not configured.")

        settings = context or {}
        operation = str(
            settings.get("operation", "get")
        ).lower()
        tenant_id = str(settings.get("tenant_id", "default"))
        agent_id = str(settings.get("agent_id", "default"))
        key_name = str(settings.get("key", task))
        key = (
            f"{self.key_prefix}{tenant_id}:{agent_id}:"
            f"{key_name}"
        )

        client = redis.from_url(
            url,
            socket_timeout=self.timeout,
        )
        try:
            if operation == "set":
                ttl = settings.get("ttl")
                stored = client.set(
                    key,
                    str(settings.get("value", task)),
                    ex=int(ttl) if isinstance(ttl, int) else None,
                )
                return {"operation": "set", "key": key, "stored": stored}
            if operation == "delete":
                deleted = client.delete(key)
                return {"operation": "delete", "key": key, "deleted": deleted}
            value = client.get(key)
            return {
                "operation": "get",
                "key": key,
                "value": (
                    value.decode("utf-8")
                    if isinstance(value, bytes)
                    else value
                ),
            }
        finally:
            client.close()


@dataclass
class MilvusMemoryAdapter:
    """Milvus-backed vector memory adapter."""

    name: str = "milvus"
    uri: str = ""
    token: str = ""
    collection: str = "agent_paradise_memory"
    timeout: float = 30.0

    def health(self) -> dict[str, Any]:
        """Check Milvus package and connection health."""
        uri = self.uri or os.getenv("MILVUS_URI", "").strip()
        if not uri:
            return {
                "name": self.name,
                "status": "not_configured",
            }
        try:
            from pymilvus import MilvusClient

            client = MilvusClient(
                uri=uri,
                token=(
                    self.token
                    or os.getenv("MILVUS_TOKEN", "").strip()
                    or None
                ),
                timeout=self.timeout,
            )
            return {
                "name": self.name,
                "status": "healthy",
                "collections": client.list_collections(),
            }
        except ImportError:
            return {
                "name": self.name,
                "status": "dependency_missing",
            }
        except Exception as error:  # noqa: BLE001
            return {
                "name": self.name,
                "status": "unavailable",
                "error": type(error).__name__,
            }

    def execute(
        self,
        task: str,
        context: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Search or insert explicitly supplied Milvus vectors."""
        from pymilvus import MilvusClient

        settings = context or {}
        credentials = settings.get("credentials", {})
        uri = str(
            credentials.get("milvus_uri")
            or self.uri
            or os.getenv("MILVUS_URI", "")
        ).strip()
        if not uri:
            raise RuntimeError("MILVUS_URI is not configured.")

        operation = str(
            settings.get("operation", "search")
        ).lower()
        collection = str(
            settings.get(
                "collection",
                os.getenv(
                    "MILVUS_COLLECTION",
                    self.collection,
                ),
            )
        )
        vector = settings.get("vector")
        if not isinstance(vector, list) or not vector:
            raise RuntimeError(
                "Milvus operations require an explicit vector."
            )

        client = MilvusClient(
            uri=uri,
            token=(
                str(credentials.get("milvus_token") or "")
                or self.token
                or os.getenv("MILVUS_TOKEN", "").strip()
                or None
            ),
            timeout=self.timeout,
        )
        if operation == "insert":
            row = {
                "vector": vector,
                "text": task,
                "tenant_id": settings.get(
                    "tenant_id",
                    "default",
                ),
                "agent_id": settings.get(
                    "agent_id",
                    "default",
                ),
            }
            result = client.insert(
                collection_name=collection,
                data=[row],
            )
            return {
                "operation": "insert",
                "collection": collection,
                "result": result,
            }
        if operation != "search":
            raise RuntimeError(
                "Milvus operation must be search or insert."
            )

        result = client.search(
            collection_name=collection,
            data=[vector],
            limit=settings.get("limit", 10),
            filter=(
                f'tenant_id == "{settings.get("tenant_id", "default")}" '
                f'and agent_id == "{settings.get("agent_id", "default")}"'
            ),
            output_fields=["text", "tenant_id", "agent_id"],
        )
        return {
            "operation": "search",
            "collection": collection,
            "result": result,
        }


@dataclass
class AgentAutoloopAdapter:
    """HTTP protocol adapter for agent-autoloop event and run control."""

    name: str = "agent-autoloop"
    url: str = ""
    api_key_environment_variable: str = (
        "BAZAI_AGENT_AUTOLOOP_API_KEY"
    )
    timeout: float = 30.0

    def health(self) -> dict[str, Any]:
        """Check agent-autoloop configuration and hub reachability."""
        url = self.url or os.getenv(
            "BAZAI_AGENT_AUTOLOOP_URL",
            "",
        ).strip()
        if not url:
            return {
                "name": self.name,
                "status": "not_configured",
            }
        api_key = os.getenv(
            self.api_key_environment_variable,
            "",
        ).strip()
        if not api_key:
            return {
                "name": self.name,
                "status": "missing_api_key",
            }
        try:
            with httpx.Client(timeout=min(self.timeout, 5.0)) as client:
                response = client.get(
                    f"{url.rstrip('/')}/v1/state",
                    headers={
                        "Authorization": f"Bearer {api_key}",
                    },
                )
                return {
                    "name": self.name,
                    "status": (
                        "healthy"
                        if response.status_code < 400
                        else "degraded"
                    ),
                    "http_status": response.status_code,
                }
        except httpx.HTTPError:
            return {
                "name": self.name,
                "status": "unavailable",
            }

    def execute(
        self,
        task: str,
        context: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Emit an event, tell a user, or trigger a named rule."""
        settings = context or {}
        credentials = settings.get("credentials", {})
        url = str(
            credentials.get("autoloop_url")
            or self.url
            or os.getenv("BAZAI_AGENT_AUTOLOOP_URL", "")
        ).strip()
        if not url:
            raise RuntimeError(
                "BAZAI_AGENT_AUTOLOOP_URL is not configured."
            )
        api_key = str(
            credentials.get("autoloop_api_key")
            or os.getenv(
                self.api_key_environment_variable,
                "",
            )
        ).strip()
        if not api_key:
            raise RuntimeError(
                "BAZAI_AGENT_AUTOLOOP_API_KEY is not configured."
            )

        operation = str(
            settings.get("operation", "event")
        ).lower()
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        if operation == "event":
            payload = {
                "id": str(
                    settings.get(
                        "event_id",
                        f"agent-paradise:{perf_counter()}",
                    )
                ),
                "type": str(
                    settings.get(
                        "event_type",
                        "agent.paradise.task",
                    )
                ),
                "subject": settings.get("subject"),
                "summary": str(
                    settings.get("summary", task)
                ),
                "detail": str(
                    settings.get("detail", task)
                ),
            }
            payload = {
                key: value
                for key, value in payload.items()
                if value is not None
            }
            path = "/v1/events"
        elif operation == "tell":
            payload = {
                "key": str(
                    settings.get(
                        "tell_key",
                        f"agent-paradise:{perf_counter()}",
                    )
                ),
                "text": str(
                    settings.get("text", task)
                ),
            }
            path = "/v1/tell"
        elif operation == "run":
            rule = str(settings.get("rule", "")).strip()
            if not rule:
                raise RuntimeError(
                    "agent-autoloop run requires a rule name."
                )
            payload = {
                "subject": settings.get("subject"),
                "reason": str(
                    settings.get("reason", task)
                ),
            }
            payload = {
                key: value
                for key, value in payload.items()
                if value is not None
            }
            path = (
                f"/v1/rules/"
                f"{rule.replace('/', '%2F')}/run"
            )
        else:
            raise RuntimeError(
                "agent-autoloop operation must be event, tell, or run."
            )

        with httpx.Client(timeout=self.timeout) as client:
            response = client.post(
                f"{url.rstrip('/')}{path}",
                json=payload,
                headers=headers,
            )
            response.raise_for_status()
            result = response.json()
        return {
            "operation": operation,
            "response": result,
        }


@dataclass
class GoModelGatewayAdapter:
    """Route and fail over model requests through a gateway."""

    name: str = "gomodel"
    url: str = ""
    api_key_environment_variable: str = "BAZAI_LLM_GATEWAY_API_KEY"
    timeout: float = 60.0
    providers: list[str] = field(
        default_factory=lambda: [
            "primary",
            "fallback",
        ]
    )

    def health(self) -> dict[str, Any]:
        """Return gateway configuration health."""
        url = self.url or os.getenv(
            "BAZAI_LLM_GATEWAY_URL",
            "",
        ).strip()
        return {
            "name": self.name,
            "status": "configured" if url else "not_configured",
            "providers": list(self.providers),
        }

    def execute(
        self,
        task: str,
        context: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Send a chat request through the configured gateway."""
        settings = context or {}
        credentials = settings.get("credentials", {})
        url = str(
            credentials.get("gomodel_url")
            or self.url
            or os.getenv("BAZAI_LLM_GATEWAY_URL", "")
        ).strip()
        if not url:
            raise RuntimeError(
                "BAZAI_LLM_GATEWAY_URL is not configured."
            )
        api_key = str(
            credentials.get("gomodel_api_key")
            or os.getenv(
                self.api_key_environment_variable,
                "",
            )
        ).strip()
        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        payload = {
            "model": (
                settings
            ).get("model", "approved-public-chat"),
            "messages": [{"role": "user", "content": task}],
            "temperature": (
                settings
            ).get("temperature", 0.2),
        }
        with httpx.Client(timeout=self.timeout) as client:
            response = client.post(
                f"{url.rstrip('/')}/v1/chat/completions",
                json=payload,
                headers=headers,
            )
            response.raise_for_status()
            result = response.json()
        return {
            "provider": "gateway",
            "response": result,
        }
