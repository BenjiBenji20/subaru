---
name: fastmcp-tools-and-guardrails
description: >-
  FastMCP server mounting, ContextVar tenant scoping, sqlglot read-only SQL guardrails, vision/retrieval/memory guardrails, and compact LLM-safe tool contracts in src/modules/mcp_server/.
---

# FastMCP Tools & Guardrails (`src/modules/mcp_server/`)

---

## 1. Server Setup & FastAPI Mounting (`server.py`)

- Create the server via `create_mcp_server()` (`FastMCP`), compose route toolsets with `rag_mcp.mount(<route>_mcp)` (e.g., `single_step_mcp`), and expose `mcp_http_app = rag_mcp.http_app(path="/")`.
- Mount in `src/main.py` via `app.mount("/mcp", mcp_http_app)` and wrap `yield` inside `async with mcp_http_app.lifespan(app):` so MCP startup/shutdown runs cleanly with FastAPI.

---

## 2. Server-Injected Request Scope (`context.py`)

- Bind tenant and execution metadata per route call using the sync/async context manager `tool_request_scope(ToolRequestScope(...))` backed by `ContextVar`, and read it inside tools via `get_request_scope()`.
- **Zero Trust on LLM Args:** Never accept or trust `user_id` or tenant boundaries supplied by an LLM tool call — always derive ownership from `get_request_scope()`.

---

## 3. Mandatory Guardrail Flow (`router/<route>/`)

Every tool follows: `tools.py -> *_guardrail.py -> service.py / repository.py -> schema.py`:
- **SQL (`sql_guardrail.py`):** Parse every LLM-generated DuckDB query with `sqlglot` AST validation; allow strictly read-only `SELECT` statements targeting only the user's authorized tables, enforcing row/result limits.
- **Vision (`vision_guardrail.py`):** Validate S3/image references belong to the active user/document scope and enforce VLM payload/size caps.
- **Retrieval & Memory (`retrieval_guardrail.py`, `memory_guardrail.py`):** Enforce chunk/neighbor bounds, user ownership, and token ceilings.

---

## 4. Tool Output & Error Contracts

- Return concise, structured Pydantic schemas (`schema.py`) sized for LLM context windows — never return unbounded rows, raw ORM models, or full base64 blobs.
- Catch internal failures and raise clean domain errors from `src/modules/mcp_server/exceptions.py` without leaking stack traces, credentials, or cross-user identifiers.
- Delegate core RAG, S3, DuckDB, and VLM operations to `src/modules/rag/` and `src/clients/` — do not duplicate retrieval/chunking logic inside `mcp_server/`.
