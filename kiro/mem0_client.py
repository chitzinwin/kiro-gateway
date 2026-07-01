"""
mem0 OSS API client for kiro-gateway.

Provides async HTTP client to the self-hosted mem0 server for
memory search and ingestion operations.
"""

from typing import Any, Dict, List, Optional

import httpx
from loguru import logger


class Mem0Client:
    """Async HTTP client for mem0 self-hosted OSS REST API."""

    def __init__(self, api_url: str, api_key: str, timeout: float = 10.0):
        """
        Initialize mem0 client.

        Args:
            api_url: Base URL of mem0 server (e.g., http://10.0.0.150:8888)
            api_key: API key for X-API-Key header
            timeout: Request timeout in seconds (default 2s for search, relaxed for add)
        """
        self.api_url = api_url.rstrip("/")
        self.api_key = api_key
        self.timeout = timeout
        self._headers = {"X-API-Key": api_key, "Content-Type": "application/json"}

    async def search(self, query: str, user_id: str, top_k: int = 9, threshold: float = 0.1) -> List[Dict[str, Any]]:
        """
        Search memories via POST /search.

        Args:
            query: Search query string
            user_id: User ID to scope search
            top_k: Maximum results to return
            threshold: Minimum similarity score (0-1, default 0.1)

        Returns:
            List of memory results, or empty list on failure.
        """
        payload = {"query": query, "user_id": user_id, "top_k": top_k, "threshold": threshold}
        try:
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                response = await client.post(
                    f"{self.api_url}/search", json=payload, headers=self._headers
                )
                response.raise_for_status()
                data = response.json()
                return data.get("results", [])
        except httpx.HTTPStatusError as e:
            detail = e.response.text[:200] if e.response else "no response"
            logger.warning(f"mem0 search failed: {e.response.status_code} {detail}")
            return []
        except Exception as e:
            logger.warning(f"mem0 search failed: {type(e).__name__}: {e}")
            return []

    async def add(self, messages: List[Dict[str, str]], user_id: str, metadata: Optional[Dict] = None) -> None:
        """
        Add memories via POST /memories. Fire-and-forget.

        Args:
            messages: List of message dicts with role/content
            user_id: User ID to scope memories
            metadata: Optional metadata to attach
        """
        payload: Dict[str, Any] = {"messages": messages, "user_id": user_id}
        if metadata:
            payload["metadata"] = metadata
        try:
            logger.info(f"mem0 add payload: {payload}")
            async with httpx.AsyncClient(timeout=30.0) as client:
                response = await client.post(
                    f"{self.api_url}/memories", json=payload, headers=self._headers
                )
                response.raise_for_status()
                data = response.json()
                results = data.get("results", [])
                logger.info(f"mem0 ingested {len(results)} memories for user={user_id}")
        except httpx.HTTPStatusError as e:
            detail = e.response.text[:200] if e.response else "no response"
            logger.warning(f"mem0 ingestion failed: {e.response.status_code} {detail}")
        except Exception as e:
            logger.warning(f"mem0 ingestion failed: {type(e).__name__}: {e}")

    async def queue(self, messages: List[Dict[str, str]], user_id: str, agent_id: Optional[str] = None, metadata: Optional[Dict] = None) -> None:
        """
        Post messages to mem0 queue for batch processing. Fire-and-forget.

        Args:
            messages: List of message dicts with role/content
            user_id: User ID to scope memories
            agent_id: Agent/client identifier
            metadata: Optional metadata to attach
        """
        payload: Dict[str, Any] = {"messages": messages, "user_id": user_id}
        if agent_id:
            payload["agent_id"] = agent_id
        if metadata:
            payload["metadata"] = metadata
        try:
            async with httpx.AsyncClient(timeout=5.0) as client:
                response = await client.post(
                    f"{self.api_url}/queue", json=payload, headers=self._headers
                )
                response.raise_for_status()
                logger.info(f"mem0 queued turn for user={user_id}")
        except httpx.HTTPStatusError as e:
            detail = e.response.text[:200] if e.response else "no response"
            logger.warning(f"mem0 queue failed: {e.response.status_code} {detail}")
        except Exception as e:
            logger.warning(f"mem0 queue failed: {type(e).__name__}: {e}")
