# Modularity & Component Boundaries

## 1. Pragmatic Three-Tier Split Inside AI Subsystems
1. **Pure Compute / Sub-Engines** (e.g. `topic_drift.py`, `summarizer.py`, `pruner.py`, `chunkings/`):
   - Operate strictly in-memory on validated Pydantic DTOs.
   - **Zero** Postgres sessions, Qdrant RPCs, Redis I/O, or FastAPI `Request`/`Depends`.
   - **Pragmatic Reuse Allowed:** May call stateless utilities or shared AI helpers (`utils/tokenizer.py`, `DocumentReranker`, `clients/openai_client.py`) rather than duplicating logic.
2. **Data Access Components** (`repository.py`, `vector_store.py`, cache helpers):
   - **Postgres Repositories:** Async SQLAlchemy 2.0, **flush-only** (`await self.db.flush()`), strictly scoped by tenant/owner IDs. Commit and rollback remain owned by the calling pipeline/service.
   - **Vector Stores & Cache Helpers:** Own storage schema, payload indexes, key naming, and mandatory TTLs; never embed domain routing rules.
3. **Pipelines & Service Facades** (`read_graph.py`, `write_graph.py`, `service.py`):
   - Wire pure sub-engines and data access into atomic flows.
   - Expose narrow `Protocol` ports (e.g. `ConversationMemoryPort`) so callers depend on contracts, not internal graphs or storage engines.

## 2. Anti-Patterns to Avoid
- **No Wrapper Bloat:** Do not create a separate `*_cache_repository.py` or `*_lifecycle_service.py` if 2–3 methods fit cleanly onto an existing utility or facade (`MaintainCacheKeyUtils`, `PersonalMemoryService`).
- **No Leaking Internals:** Product routers and services must never reach past a subsystem's facade into its internal graphs, vector stores, or lock keys.
- **Refactor In-Place, Delete Dead Code:** When replacing an approach, refactor the existing module cleanly and delete unused helpers—never leave dormant parallel implementations behind.
