"""Portable context adapters for BazAI memory retrieval."""

from __future__ import annotations

import asyncio
import base64
import json
from pathlib import Path
from typing import Any, Protocol


class PortableContextAdapter(Protocol):
    """Retrieve tenant-authorized portable context."""

    def search(
        self,
        tenant_id: str,
        agent_id: str,
        query: str,
        limit: int = 10,
    ) -> list[dict[str, Any]]:
        """Search context permitted for one tenant and agent."""


class AgenticGraphRAGAdapter:
    """Connect BazAI to an Agentic GraphRAG MCP server."""

    def __init__(
        self,
        server_url: str,
        api_key: str | None = None,
        cwd: str | None = None,
    ) -> None:
        """Initialize the MCP adapter.

        Args:
            server_url: Agentic GraphRAG streamable HTTP MCP endpoint.
            api_key: Optional bearer credential for the MCP server.
            cwd: Trusted working directory for the MCP session.

        Returns:
            None.
        """
        self.server_url = server_url.rstrip("/")
        self.api_key = api_key
        self.cwd = cwd or str(Path.cwd())

    def search(
        self,
        tenant_id: str,
        agent_id: str,
        query: str,
        limit: int = 10,
    ) -> list[dict[str, Any]]:
        """Search evidence within the tenant document scope."""
        if not tenant_id.strip() or not agent_id.strip():
            raise PermissionError(
                "Tenant and agent identities are required."
            )

        return asyncio.run(
            self._search_async(
                tenant_id,
                agent_id,
                query,
                limit,
            )
        )

    async def _search_async(
        self,
        tenant_id: str,
        agent_id: str,
        query: str,
        limit: int,
    ) -> list[dict[str, Any]]:
        """Execute one scoped MCP search."""
        import httpx2
        from mcp import Client
        from mcp.client.streamable_http import (
            streamable_http_client,
        )

        declaration = self._encode_session(
            tenant_id,
            agent_id,
        )
        headers = {"x-agrag-session": declaration}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        async with httpx2.AsyncClient(
            headers=headers,
            trust_env=False,
            timeout=60.0,
        ) as http:
            transport = streamable_http_client(
                self.server_url,
                http_client=http,
            )
            async with transport as streams, Client(
                streams,
                mode="legacy",
                cache=None,
            ) as client:
                result = await client.call_tool(
                    "search_evidence",
                    {
                        "query": query,
                        "mode": "hybrid",
                        "limit": limit,
                    },
                )

        content = getattr(result, "content", [])
        for item in content:
            text = getattr(item, "text", None)
            if isinstance(text, str):
                parsed = json.loads(text)
                if isinstance(parsed, list):
                    return parsed
                if isinstance(parsed, dict):
                    hits = parsed.get("hits")
                    if isinstance(hits, list):
                        return [
                            self._normalize_hit(hit)
                            for hit in hits
                            if isinstance(hit, dict)
                        ]
        return []

    def _encode_session(
        self,
        tenant_id: str,
        agent_id: str,
    ) -> str:
        """Encode a trusted tenant, agent, and document scope."""
        body = {
            "settings": {
                "scope_document_keys": f"tenant/{tenant_id}/",
                "project_id": tenant_id,
                "agent_id": agent_id,
                "read_only": True,
                "max_hits": 100,
                "max_fetch_ids": 20,
            },
            "cwd": self.cwd,
        }
        encoded = json.dumps(
            body,
            separators=(",", ":"),
        ).encode("utf-8")
        return base64.urlsafe_b64encode(encoded).decode("ascii")

    def _normalize_hit(
        self,
        hit: dict[str, Any],
    ) -> dict[str, Any]:
        """Normalize GraphRAG evidence into BazAI context items."""
        return {
            "content": str(
                hit.get("preview")
                or hit.get("text")
                or ""
            ),
            "source": str(
                hit.get("document_key")
                or hit.get("evidence_id")
                or "agentic-graphrag"
            ),
            "classification": hit.get("classification"),
        }
