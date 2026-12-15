# Factory & Dependency Injection Patterns

## 1. Client Factories (`src/clients/`)
- **Lifespan Singletons:** Every external service (Postgres, Redis, Qdrant, S3, DuckDB, OpenAI/VLM/Embedder/Reranker) is initialized in `src/main.py` lifespan via `init_*()`, closed via `close_*()`, and accessed through a getter (`get_llm_client()`, `qdrant_client()`, `redis_client()`, `postgres_session()`).
- **Loop-Local Factories:** When spawning worker threads or isolated event loops, provide an explicit `create_*()` factory closed in `try/finally` instead of sharing the main loop's singleton.
- **Provider & Environment Agnosticism:** Read all endpoints, credentials, and feature toggles (`ENABLE_*`) exclusively from `src/core/settings.py`—never hardcode provider URLs or cloud-only branches inside `modules/`.

## 2. Graph & Pipeline Factories
- **Compile-Once Graph Builders (`build_*_graph(...)`):** Accept optional injected dependencies (`repository`, `vector_store`, `summarizer`, `pruner`, `cache_utils`) for direct unit-test DI while compiling the `StateGraph` once per service/router instance.
- **Per-Call `RunnableConfig` Injection:** Pass request-scoped or short-lived handles (`repository`, `scope`, `mcp_client`, `openai_tools`) through `config={"configurable": {...}}` on every `ainvoke(...)` / `astream(...)` call so compiled graphs never capture stale sessions.

## 3. Service, FastAPI & FastMCP Dependency Injection
- **Lazy Accessors + Constructor DI:** Services and routers accept optional collaborators in `__init__(..., client=None, session_factory=None, ...)` and lazily resolve production defaults (`get_llm_client()`, `postgres_session()`) only when omitted—enabling 100% offline unit tests without monkeypatching globals.
- **Isolated Session Factory Pattern:** Background tasks and SSE orchestrators take `session_factory: SessionFactory | None = None` defaulting to `postgres_session()` (invoking `async with factory() as db:`), never accepting an open FastAPI request `AsyncSession`.
- **FastAPI vs. FastMCP DI:**
  - FastAPI endpoints use `Depends(get_async_db)` / `Depends(get_async_cache)` for short synchronous CRUD only.
  - FastMCP tools use `Depends(get_optional_db_session)` / `Depends(get_redis_client)` / `Depends(get_tool_request_scope)` for per-call resources and `Shared(...)` for stateless singletons (guardrails, retrievers, rerankers).
