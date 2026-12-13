# MCP Server Module (`src/modules/mcp_server/`)

## Responsibility
Expose safe, user-scoped, guardrailed tools (`server.py`, `context.py`, `dependencies.py`, `router/<route>/`) for LLMs and agentic routes to invoke.

## Internal Flow (`router/<route>/`)
`tools.py (Tool Entry) -> *_guardrail.py (Validation) -> service.py / repository.py -> schema.py (Compact LLM Output)`
- Mirror conversational route tiers under `router/` (e.g., `router/single_step/`, future `multi_step/`, `agentic/`).
- Keep dedicated, single-purpose guardrails per risk surface (`sql_guardrail.py`, `vision_guardrail.py`, `retrieval_guardrail.py`, `memory_guardrail.py`).

## Rules & Conventions
- **Untrusted Caller Mindset:** Treat every tool argument from an LLM as untrusted input; validate strictly via Pydantic schemas and guardrails before running SQL, VLM calls, or lookups.
- **Server-Injected Tenant Context:** Resolve `user_id` exclusively from server/request `context.py` — **never** trust a `user_id` supplied by LLM tool arguments.
- **LLM-Friendly Bounded Outputs:** Return concise, structured, token-bounded schemas (`schema.py`) and translate failures into clean, non-leaking `exceptions.py` messages.
- **Reuse, Don't Duplicate:** Delegate retrieval, DuckDB, S3, and VLM operations to `src/modules/rag/` and `src/clients/`.

## Strict Boundaries (Do NOT)
- **No** unguarded SQL execution, arbitrary file/URL access, or cross-user queries.
- **No** re-implementing chunking, embedding, or reranking logic inside `mcp_server/`.
- **No** exposing raw stack traces, internal credentials, or unbounded database dumps to the model.
