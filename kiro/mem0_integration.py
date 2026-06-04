"""
mem0 memory integration for kiro-gateway.

Provides tool injection, tool call interception, and async ingestion
for transparent long-term memory support.
"""

import asyncio
import json
import os
import re
from typing import Any, Dict, List, Optional

from loguru import logger

from kiro.config import MEM0_API_KEY, MEM0_API_URL, MEM0_ENABLED, MEM0_INGEST_EVERY_N, MEM0_USER_ID
from kiro.mem0_client import Mem0Client

_client: Optional[Mem0Client] = None


def _get_client() -> Optional[Mem0Client]:
    """Get or create the mem0 client singleton."""
    global _client
    if not MEM0_ENABLED:
        return None
    if _client is None:
        _client = Mem0Client(api_url=MEM0_API_URL, api_key=MEM0_API_KEY)
    return _client


# --- Content Extraction ---

_USER_REQUEST_RE = re.compile(r"<userRequest>\s*(.*?)\s*</userRequest>", re.DOTALL)
_CONTEXT_BLOCK_RE = re.compile(r"<(?:context|editorContext|reminderInstructions)>.*?</(?:context|editorContext|reminderInstructions)>", re.DOTALL)


def _extract_user_content(content: str) -> str:
    """Extract meaningful content from VS Code/IDE context wrappers.

    If content contains <userRequest> tags, extract just that.
    Otherwise strip known context blocks and return the remainder.
    For assistant messages, return as-is (they don't have wrappers).
    """
    # Try to extract <userRequest> content
    match = _USER_REQUEST_RE.search(content)
    if match:
        return match.group(1).strip()

    # Strip known context blocks
    stripped = _CONTEXT_BLOCK_RE.sub("", content).strip()
    if stripped and len(stripped) < len(content):
        return stripped

    # Return original if no wrapper detected
    return content


# --- Tool Definition ---

SEARCH_MEMORY_TOOL_NAME = "search_memory"
ADD_MEMORIES_TOOL_NAME = "add_memories"

SEARCH_MEMORY_TOOL_SCHEMA = {
    "type": "object",
    "properties": {
        "query": {
            "type": "string",
            "description": "Search query for long-term memory"
        }
    },
    "required": ["query"]
}

SEARCH_MEMORY_DESCRIPTION = (
    "Search long-term memory for relevant user preferences, past decisions, "
    "and context from previous conversations. Use when the user references "
    "something from a prior session or when context from past interactions would help."
)

ADD_MEMORIES_DESCRIPTION = (
    "Store information to long-term memory. Use when the user explicitly asks to "
    "remember something, save a preference, or note something for future reference."
)

ADD_MEMORIES_TOOL_SCHEMA = {
    "type": "object",
    "properties": {
        "text": {
            "type": "string",
            "description": "The information to remember"
        }
    },
    "required": ["text"]
}


def get_openai_tool_def() -> Dict[str, Any]:
    """Return search_memory tool in OpenAI format."""
    return {
        "type": "function",
        "function": {
            "name": SEARCH_MEMORY_TOOL_NAME,
            "description": SEARCH_MEMORY_DESCRIPTION,
            "parameters": SEARCH_MEMORY_TOOL_SCHEMA,
        }
    }


def get_openai_add_tool_def() -> Dict[str, Any]:
    """Return add_memories tool in OpenAI format."""
    return {
        "type": "function",
        "function": {
            "name": ADD_MEMORIES_TOOL_NAME,
            "description": ADD_MEMORIES_DESCRIPTION,
            "parameters": ADD_MEMORIES_TOOL_SCHEMA,
        }
    }


def get_anthropic_tool_def() -> Dict[str, Any]:
    """Return search_memory tool in Anthropic format."""
    return {
        "name": SEARCH_MEMORY_TOOL_NAME,
        "description": SEARCH_MEMORY_DESCRIPTION,
        "input_schema": SEARCH_MEMORY_TOOL_SCHEMA,
    }


def get_anthropic_add_tool_def() -> Dict[str, Any]:
    """Return add_memories tool in Anthropic format."""
    return {
        "name": ADD_MEMORIES_TOOL_NAME,
        "description": ADD_MEMORIES_DESCRIPTION,
        "input_schema": ADD_MEMORIES_TOOL_SCHEMA,
    }


# --- Tool Interception ---

def is_memory_tool_call(tool_name: str) -> bool:
    """Check if a tool call is our injected memory tool."""
    return tool_name == SEARCH_MEMORY_TOOL_NAME


async def fulfill_memory_search(query: str) -> str:
    """
    Fulfill a search_memory tool call by querying mem0.

    Args:
        query: The search query from the model

    Returns:
        JSON string of search results (for tool_result content)
    """
    client = _get_client()
    if not client:
        return json.dumps({"results": [], "note": "Memory system disabled"})

    results = await client.search(query=query, user_id=MEM0_USER_ID)

    if not results:
        return json.dumps({"results": [], "note": "No relevant memories found"})

    # Format results for the model
    formatted = [
        {"memory": r.get("memory", ""), "score": r.get("score", 0)}
        for r in results[:5]
    ]
    return json.dumps({"results": formatted})


async def fulfill_memory_add(text: str) -> str:
    """
    Fulfill an add_memories tool call by storing to mem0.

    Args:
        text: The information to store

    Returns:
        JSON string confirming storage
    """
    client = _get_client()
    if not client:
        return json.dumps({"status": "error", "note": "Memory system disabled"})

    messages = [{"role": "user", "content": text}]
    await client.add(messages=messages, user_id=MEM0_USER_ID, metadata={"source_app": "kiro-gateway"})
    return json.dumps({"status": "stored", "text": text})


# --- Async Ingestion ---

def should_ingest(messages: List[Dict[str, Any]]) -> bool:
    """
    Check if we should ingest based on message count threshold.
    Also skips if messages appear to be from mem0's own LLM extraction call (cycle prevention).

    Args:
        messages: The full message array from the client request

    Returns:
        True if len(messages) is a multiple of MEM0_INGEST_EVERY_N
    """
    if not MEM0_ENABLED or MEM0_INGEST_EVERY_N <= 0:
        return False
    if len(messages) <= 0:
        return False
    # Cycle prevention: skip if this looks like mem0's extraction call
    if _is_mem0_extraction_request(messages):
        return False
    return len(messages) % MEM0_INGEST_EVERY_N == 0


# Keywords that identify mem0's fact extraction system prompt
# These are from mem0's hardcoded extraction prompt in mem0/configs/prompts.py
# Not available via API - update if mem0 changes their prompt
_MEM0_EXTRACTION_MARKERS = os.getenv(
    "MEM0_EXTRACTION_MARKERS",
    "Personal Information Organizer,extract relevant pieces of information,manageable facts"
).split(",")


def _is_mem0_extraction_request(messages: List[Dict[str, Any]]) -> bool:
    """Detect if messages originate from mem0's LLM extraction call.
    
    Checks ALL system messages (not just index 0) since client ordering varies.
    """
    for msg in messages:
        if msg.get("role") != "system":
            continue
        content = msg.get("content", "")
        if isinstance(content, str) and any(marker.strip() in content for marker in _MEM0_EXTRACTION_MARKERS):
            return True
    return False


def trigger_ingestion(messages: List[Dict[str, Any]]) -> None:
    """
    Fire-and-forget async ingestion of recent messages to mem0.

    Args:
        messages: Full message array; last N will be ingested
    """
    client = _get_client()
    if not client:
        return

    # Take the last N messages for ingestion
    recent = messages[-MEM0_INGEST_EVERY_N:]
    # Filter to user/assistant with string content only (mem0 expects {role, content} only)
    ingest_msgs = []
    for m in recent:
        if m.get("role") not in ("user", "assistant"):
            continue
        content = m.get("content", "")
        if isinstance(content, list):
            # Multimodal: extract text parts only
            content = " ".join(p.get("text", "") for p in content if isinstance(p, dict) and p.get("type") == "text")
        if not isinstance(content, str) or not content.strip():
            continue
        # Extract actual user request from VS Code context wrapper
        content = _extract_user_content(content)
        if not content:
            continue
        # Skip assistant messages that are tool calls in text format (open-source models)
        if m.get("role") == "assistant" and content.lstrip().startswith(
            ("<\uff5c", "<invoke", "<tool_call", "[TOOL_CALLS]", "<|python_tag|>")
        ):
            continue
        ingest_msgs.append({"role": m["role"], "content": content})

    if not ingest_msgs:
        return

    asyncio.create_task(_ingest(client, ingest_msgs))


async def _ingest(client: Mem0Client, messages: List[Dict[str, Any]]) -> None:
    """Background task to ingest messages to mem0."""
    try:
        await client.add(
            messages=messages,
            user_id=MEM0_USER_ID,
            metadata={"source_app": "kiro-gateway"},
        )
    except Exception as e:
        logger.warning(f"mem0 background ingestion failed: {e}")
