# RAG Module (`src/modules/rag/`)

## Responsibility
End-to-end knowledge ingestion, hybrid retrieval, reranking, asset hydration, and multi-tier conversational routing.

## Internal Separation of Concerns
- **Pure Stateless Engines** (`chunkings/`, `embeddings/`, `retriever/`): Perform parsing, chunking, vector/BM25 search, reranking, and score calibration. **No Postgres commits, no FastAPI `Request`/`Depends`, no HTTP status codes** — keep independently testable offline.
- **Orchestration Pipelines** (`ingestion_pipeline/`, `retrieval_pipeline/`): Follow `../access_layer/` to wire pure engines with Postgres repositories, atomic transactions, S3 storage, and Qdrant upserts.
- **Conversational Routing** (`router/`): One route per module (`snapshot`, `single_step`, `multi_step`, `agentic`) coordinated by `query_router.py`. Owns LLM flow control, greeting fast-path, and HIL locks — not MCP tool guardrails.

## Rules & Conventions
- **Per-User Isolation:** Scope all Postgres records and Qdrant collections strictly by `user_id`.
- **Provider-Agnostic & Resilient:** Consume AI/storage clients only through `src/clients/` and `src/core/settings.py`; enforce token budgets, timeouts, retries, and graceful fallbacks.
- **Prompt Discipline:** Inject compact summaries and hydrated chunks — never dump raw transcripts or unbounded tables into prompts.

## Strict Boundaries (Do NOT)
- **No** database writes or Alembic logic inside pure engines (`chunkings/`, `embeddings/`, `retriever/`).
- **No** provider-specific SDK exception catching outside `src/clients/` boundaries.
- **No** duplicating MCP tool guardrails inside `rag/router/` (delegate tool execution to `mcp_server/`).
