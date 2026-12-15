# Orchestrator Design Standards

## 1. Role of an Orchestrator
An **Orchestrator** (e.g., `QueryRouter`, LangGraph `StateGraph` pipelines, or chat turn coordinators) is the top-level control-flow director that routes, coordinates, and bounds large multi-component workflows:
- **Directs Flow, Never Heavy Compute:** Decides *which* route, engine, or tool runs next and merges their typed outputs. Delegates actual retrieval, ranking, SQL validation, summarization, and DB queries to dedicated engines and repositories.
- **Explicit Priority & Early-Exit Gates:** Evaluate deterministic safety/speed rules before invoking an LLM:
  1. Active state locks first (e.g., pending HIL approval resumes directly, bypassing greetings).
  2. `0 ms` deterministic fast-paths next (e.g., empty input or `public/greetings.txt`).
  3. Structured-output LLM classification with asymmetric safe fallback on low confidence or errors.

## 2. Typed Contracts & Streaming-First Interfaces
- **Narrow Request/Response DTOs:** Accept explicit Pydantic contracts (`RoutingRequest`, `SingleStepRequest`, `MemoryReadRequest`) tailored to each route's exact context budget (e.g., lightweight 2–3 turns for `snapshot` vs. full `MemoryReadContext` for working routes).
- **Event-Stream Primary, Sync Aggregator Secondary:** Working orchestrators emit typed `AsyncIterator[RouterStreamEvent]` (`route_selected`, `step_started`, `step_completed`, `token`, `citations`, `document_updated`, `hil_required`, `done`, `error`) directly consumable by SSE, with a thin `.run(...)` wrapper aggregating the `done` payload for non-streaming callers.

## 3. Resource, Scope & Termination Ownership
- **Outer Boundary Ownership:** Acquire/release distributed Redis locks (`try/finally`), open/close short-lived DB sessions, and wrap `tool_request_scope(scope)` + `Client(rag_mcp)` at the orchestrator boundary—never inside leaf nodes where an exception could skip cleanup.
- **Hard Execution Ceilings:** Every iterative or tool-calling orchestrator must enforce explicit caps (`max_tool_calls`, `max_steps`, timeouts) and force a final tool-free synthesis turn when the budget is exhausted.
- **LangGraph vs. Plain Async:** Use compiled LangGraph `StateGraph`s (`get_stream_writer()` / `stream_mode="custom"`) for multi-stage or looping orchestrators; keep single-call fast paths (`SnapshotRouter`) as plain async. See [../skills/langgraph/SKILL.md](../skills/langgraph/SKILL.md).
