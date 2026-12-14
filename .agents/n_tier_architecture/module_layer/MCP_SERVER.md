# MCP Server Module (`src/modules/mcp_server/`)

## Responsibility
Expose safe, user-scoped, guardrailed tools (`server.py`, `context.py`, `dependencies.py`, `<tool_domain>/`) for LLMs and agentic routes to invoke.

## Internal Flow (`<tool_domain>/`)
`tool.py (Tool Entry) -> guardrail.py (Validation) -> service.py / repository.py -> schema.py (Compact LLM Output)`
- Isolate each tool domain into its own package (`image_vision/`, `duckdb_sql/`, `document_retrieval/`, `turn_memory/`) mounted onto `rag_mcp` in `server.py`.
- Keep one dedicated guardrail per domain (`guardrail.py`) rather than coupling tools by route tier.

## Rules & Conventions
- **Untrusted Caller Mindset:** Treat every tool argument from an LLM as untrusted input; validate strictly via Pydantic schemas and guardrails before running SQL, VLM calls, or lookups.
- **Server-Injected Tenant Context:** Resolve `user_id` exclusively from server/request `context.py` — **never** trust a `user_id` supplied by LLM tool arguments.
- **LLM-Friendly Bounded Outputs:** Return concise, structured, token-bounded schemas (`schema.py`) and translate failures into clean, non-leaking `exceptions.py` messages.
- **Reuse, Don't Duplicate:** Delegate retrieval, DuckDB, S3, and VLM operations to `src/modules/rag/` and `src/clients/`.

## Strict Boundaries (Do NOT)
- **No** unguarded SQL execution, arbitrary file/URL access, or cross-user queries.
- **No** re-implementing chunking, embedding, or reranking logic inside `mcp_server/`.
- **No** exposing raw stack traces, internal credentials, or unbounded database dumps to the model.
