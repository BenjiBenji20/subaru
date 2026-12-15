---
name: langgraph-stategraph-pipelines
description: >-
  LangGraph StateGraph orchestration standards in Project Subaru: TypedDict state, compile-once graphs, per-call RunnableConfig dependency injection for DB sessions and FastMCP clients, custom SSE event streaming via get_stream_writer, bounded tool loops, and HIL/lock boundaries.
---

# LangGraph `StateGraph` Pipeline Standards

---

## 1. When to Use LangGraph vs. Plain Async

- **Use `StateGraph` for multi-stage stateful orchestration:**
  - Conversational memory read/write pipelines (`src/modules/model_memory/personal_chat/{read_graph,write_graph}.py`).
  - Grounded RAG + tool-calling & agentic routes (`src/modules/router/personal_chat/{single_step,multi_step,agentic}.py`).
- **Keep plain async for single-shot or pure compute components:**
  - `SnapshotRouter` (`snapshot.py` — single fast LLM call, zero branching).
  - Pure stateless sub-engines (`topic_drift.py`, `summarizer.py`, `pruner.py`) called *by* graph nodes.

---

## 2. State Modeling & Compile-Once Topology

- Define state as `class <Name>State(TypedDict, total=False)` carrying validated Pydantic DTOs (`request`, `result`/`response`, `chunks`, `messages`, counters).
- Always wire explicit `START` and `END` edges (`from langgraph.graph import END, START, StateGraph`) and type conditional routers with strict `Literal[...]` return annotations.
- **Compile once per service/router instance** (`self.graph = self._build_graph()` or lazy singleton), never re-compiling `StateGraph` on every HTTP request.

---

## 3. Per-Call `RunnableConfig` DI & Resource Ownership

- **Never bind a request-scoped `AsyncSession`, Redis lock, or live FastMCP `Client` inside a compiled graph closure.**
- Pass per-invocation handles via `config={"configurable": {...}}` and read them inside nodes from `config: RunnableConfig | None = None`:
  - `repository` (`PersonalMemoryRepository(db)` from a short-lived `postgres_session()()`).
  - `scope` (`ToolRequestScope`), `mcp_client`, and `openai_tools` (opened once around `astream(...)`).
- **Outer `try/finally` Ownership Rule:**
  - Acquire/release distributed Redis locks (Lua token release) in the outer service wrapper (`service.py`), never inside a graph node that could be skipped on error.
  - Open/close `async with tool_request_scope(scope):` and `async with Client(rag_mcp):` around `graph.astream(...)` so every tool round shares one tenant-scoped session.
  - Close read DB sessions before LLM SSE streaming begins.

---

## 4. Custom SSE Event Streaming (`get_stream_writer`)

- Emit typed `RouterStreamEvent` envelopes (`route_selected`, `step_started`, `step_completed`, `token`, `citations`, `document_updated`, `hil_required`, `done`, `error`) directly from nodes via `from langgraph.config import get_stream_writer`.
- Stream to callers with `async for event in self.graph.astream(initial_state, config=..., stream_mode="custom"): yield event`.
- Expose a thin `.run(request)` wrapper that consumes `stream(request)` and validates the final `done` payload for non-streaming callers and REST tests.

---

## 5. Bounded Loops, Transactions & HIL Safety

- **Guarantee termination:** Enforce explicit `max_tool_calls` / `max_steps` counters in state; once exhausted, pass `tools=None` on the final `generate` round to force synthesis.
- **Atomic commits inside write graphs:** Keep Postgres writes flush-only in repositories, commit once in a dedicated `commit_postgres` node with `await repo.db.rollback()` on exception, and sync Qdrant/Redis *after* commit (non-fatal warnings on cache/vector hiccups).
- **HIL Memory Boundary:** Never trigger `PersonalMemoryService.record_turn(...)` while an `agentic` graph is paused at `waiting_hil`.

---

## 6. Offline Unit Testing Conventions

- Assert compiled node topology directly (`{"retrieve_and_hydrate", "generate", ...}.issubset(router.graph.nodes.keys())`).
- Inject mock repositories, vector stores, and OpenAI streams via constructor or `config={"configurable": {...}}`, and zero out `tenacity` backoff with `wait_none()`.
