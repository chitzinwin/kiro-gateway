# mem0 Memory Integration

## 1. Purpose

Transparent long-term memory for all clients using Kiro Gateway. Conversations are automatically ingested and recalled without any client-side configuration.

## 2. Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                          Clients                                │
│  (Kiro CLI, Cursor, Cline, Continue, etc.)                     │
│  No memory configuration required                              │
└──────────────────────────────┬──────────────────────────────────┘
                               │
                               ▼
┌─────────────────────────────────────────────────────────────────┐
│                      Kiro Gateway                               │
│                                                                 │
│  ┌───────────────────────────────────────────────────────────┐  │
│  │  Tool Injection                                           │  │
│  │  Appends search_memory to toolConfig sent upstream        │  │
│  └───────────────────────────────────────────────────────────┘  │
│                               │                                 │
│                               ▼                                 │
│                        Kiro API (LLM)                           │
│                               │                                 │
│                               ▼                                 │
│  ┌───────────────────────────────────────────────────────────┐  │
│  │  Tool Interception                                        │  │
│  │  If model calls search_memory:                            │  │
│  │    → Fulfill via mem0 API                                 │  │
│  │    → Emit results as content                              │  │
│  └───────────────────────────────────────────────────────────┘  │
│                                                                 │
│  ┌───────────────────────────────────────────────────────────┐  │
│  │  Async Ingestion                                          │  │
│  │  Every N messages → fire-and-forget to mem0               │  │
│  └──────────────────────────────┬────────────────────────────┘  │
└─────────────────────────────────┼───────────────────────────────┘
                                  │
                                  ▼
┌─────────────────────────────────────────────────────────────────┐
│                    mem0 Server (self-hosted)                    │
│                    http://10.0.0.150:8888                       │
│                                                                 │
│  POST /search    — semantic + BM25 + entity boost              │
│  POST /memories  — LLM fact extraction + vector storage        │
└─────────────────────────────────────────────────────────────────┘
```

## 3. How It Works

### Tool Injection

On every request, if `MEM0_ENABLED=true`, the gateway appends a `search_memory` tool to the tools list sent to Kiro API. The model decides when to use it — no prompt engineering required.

### Tool Interception

When the model returns a `search_memory` tool_use, the gateway:
1. Extracts the query from the tool call arguments
2. Calls mem0 `POST /search` with the query and user_id
3. Emits the results as content in the response stream
4. Client sees the memory context as part of the response

### Async Ingestion

When `len(messages) % MEM0_INGEST_EVERY_N == 0`:
1. Gateway takes the last N messages from the request
2. Fires `asyncio.create_task` to call mem0 `POST /memories`
3. mem0 extracts facts via LLM, deduplicates via MD5 hash, stores vectors
4. Zero impact on response latency

## 4. Configuration

| Variable | Default | Description |
|----------|---------|-------------|
| `MEM0_ENABLED` | `false` | Master toggle |
| `MEM0_API_URL` | `http://10.0.0.150:8888` | mem0 server URL |
| `MEM0_API_KEY` | (empty) | API key for X-API-Key header |
| `MEM0_USER_ID` | `default` | User identity for memory scoping |
| `MEM0_INGEST_EVERY_N` | `10` | Ingest every N messages (0 to disable) |

## 5. Module Structure

```
kiro/
├── mem0_client.py         # Async HTTP client for mem0 OSS API
├── mem0_integration.py    # Tool defs, interception logic, ingestion
├── config.py              # MEM0_* env vars (added section)
├── routes_openai.py       # Hook: injection + ingestion trigger
├── routes_anthropic.py    # Hook: injection + ingestion trigger
├── streaming_openai.py    # Hook: search_memory interception
└── streaming_anthropic.py # Hook: search_memory interception
```

## 6. Design Principles

- **Modular**: Core logic in `mem0_client.py` and `mem0_integration.py`; existing files have thin hooks only
- **Non-breaking**: Disabled by default; when enabled, additive to existing tool lists
- **Graceful degradation**: mem0 timeout (2s) returns empty results; never blocks or errors the response
- **Both APIs**: Identical behavior across OpenAI and Anthropic endpoints
- **Model-driven**: The LLM decides when to recall memory — no heuristic injection into prompts

## 7. Deduplication & Cost

- mem0 deduplicates via MD5 hash of extracted facts — same sentence won't be stored twice
- Ingestion threshold (every N messages) limits LLM extraction calls
- Search is fast (vector similarity) with 2s timeout
- Entity linking (spaCy) boosts search quality at zero query-time cost

## 8. Future Considerations

- **Multi-tenancy**: Derive `user_id` from PROXY_API_KEY mapping when multiple users
- **Recency scoring**: Add time decay to search ranking (not in mem0 v3 yet)
- **Memory TTL**: PostgreSQL-level cleanup of old memories via pg_cron
- **Full tool loop**: Re-send tool_result to Kiro API for model to incorporate (vs current content injection)
