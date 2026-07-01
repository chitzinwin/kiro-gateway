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

from kiro.config import MEM0_API_KEY, MEM0_API_URL, MEM0_ENABLED, MEM0_USER_ID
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


# --- Queue-Based Ingestion ---

# Keywords that identify mem0's fact extraction system prompt
_MEM0_EXTRACTION_MARKERS = os.getenv(
    "MEM0_EXTRACTION_MARKERS",
    "Personal Information Organizer,extract relevant pieces of information,manageable facts"
).split(",")


def _is_mem0_extraction_request(messages: List[Dict[str, Any]]) -> bool:
    """Detect if messages originate from mem0's LLM extraction call.

    Checks ALL system messages since client ordering varies.
    """
    for msg in messages:
        if msg.get("role") != "system":
            continue
        content = msg.get("content", "")
        if isinstance(content, str) and any(marker.strip() in content for marker in _MEM0_EXTRACTION_MARKERS):
            return True
    return False


def queue_turn(messages: List[Dict[str, Any]], user_agent: str = "kiro-gateway") -> None:
    """
    Extract the latest user+assistant pair and POST to mem0 /queue.
    Fire-and-forget — no impact on response latency.

    Args:
        messages: Full message array from the client request (contains history)
        user_agent: Client identifier from User-Agent header (fallback: "kiro-gateway")
    """
    logger.debug(f"queue_turn called with {len(messages)} messages, MEM0_ENABLED={MEM0_ENABLED}")
    
    if not MEM0_ENABLED:
        logger.debug("MEM0_ENABLED is False, skipping queue")
        return

    client = _get_client()
    if not client:
        logger.debug("mem0 client is None, skipping queue")
        return

    # Skip if this is mem0's own extraction call
    if _is_mem0_extraction_request(messages):
        logger.debug("This is a mem0 extraction request, skipping queue")
        return

    # Extract meaningful content from recent conversation history
    meaningful_content = _extract_latest_pair(messages)
    if not meaningful_content:
        logger.debug("No meaningful content found for mem0, skipping queue")
        return

    logger.debug(f"Creating queue task with {len(meaningful_content)} message(s)")
    asyncio.create_task(_queue(client, meaningful_content, user_agent))


def _extract_latest_pair(messages: List[Dict[str, Any]]) -> List[Dict[str, str]]:
    """Extract meaningful content for mem0 from recent conversation history."""
    logger.debug(f"_extract_latest_pair processing {len(messages)} messages")
    
    # Instead of requiring perfect user→assistant pairs, extract meaningful content
    # from recent conversation turns for mem0 to learn from
    
    recent_user = None
    recent_assistant = None
    recent_reasoning = None  # Capture reasoning/thinking content
    
    # Look through recent messages (last 10) to find meaningful content
    recent_messages = messages[-10:] if len(messages) > 10 else messages
    
    for msg in reversed(recent_messages):
        role = msg.get("role", "")
        content = msg.get("content", "")
        
        # Extract reasoning content from assistant messages
        reasoning_content = msg.get("reasoning_content", "")
        if reasoning_content and role == "assistant" and not recent_reasoning:
            recent_reasoning = reasoning_content
            logger.debug(f"Found reasoning content: {reasoning_content[:100]}...")
        
        # Extract text content from various formats
        if isinstance(content, list):
            # Anthropic format: extract text from content blocks
            text_parts = []
            for block in content:
                if isinstance(block, dict):
                    if block.get("type") == "text":
                        text_parts.append(block.get("text", ""))
                    # Also check for thinking/reasoning blocks in Anthropic format
                    elif block.get("type") == "thinking" and not recent_reasoning:
                        recent_reasoning = block.get("content", "")
                        logger.debug(f"Found Anthropic thinking content: {recent_reasoning[:100]}...")
                elif isinstance(block, str):
                    text_parts.append(block)
            content = " ".join(text_parts).strip()
        elif not isinstance(content, str):
            content = str(content) if content else ""
        
        # Skip empty content, tool calls, and system messages
        if not content or not content.strip():
            continue
        if content.lstrip().startswith(("<\uff5c", "<invoke", "<tool_call", "[TOOL_CALLS]", "<|python_tag|>")):
            continue
        if role in ("system", "tool"):
            continue
            
        # Collect meaningful user and assistant content
        if role == "user" and not recent_user:
            recent_user = _extract_user_content(content)
            logger.debug(f"Found recent user content: {recent_user[:100]}...")
        elif role == "assistant" and not recent_assistant:
            recent_assistant = content
            logger.debug(f"Found recent assistant content: {content[:100]}...")
            
        # Stop once we have both (ideal) or if we've found something meaningful
        if recent_user and recent_assistant:
            break
    
    # Build result - only if we have both user and assistant (complete interaction)
    result = []
    if recent_user and recent_assistant:
        result.append({"role": "user", "content": recent_user})
        # Include reasoning content with the assistant message for richer context
        assistant_content = recent_assistant
        if recent_reasoning:
            assistant_content = f"[Reasoning: {recent_reasoning}]\n\n{recent_assistant}"
            logger.debug("Combined assistant response with reasoning content")
        result.append({"role": "assistant", "content": assistant_content})
        logger.debug(f"Successfully extracted complete interaction for mem0 (reasoning: {bool(recent_reasoning)})")
    else:
        logger.debug(f"Incomplete interaction - user: {bool(recent_user)}, assistant: {bool(recent_assistant)} - skipping mem0 queue")
    
    return result


async def _queue(client: Mem0Client, messages: List[Dict[str, Any]], user_agent: str) -> None:
    """Background task to post messages to mem0 queue."""
    try:
        await client.queue(messages=messages, user_id=MEM0_USER_ID, agent_id=user_agent, metadata={"source_app": "kiro-gateway"})
    except Exception as e:
        logger.warning(f"mem0 queue posting failed: {e}")
