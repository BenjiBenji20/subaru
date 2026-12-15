# System Design & Macro Architecture

## 1. Macro Planes (`src/`)
- **Foundations (`core/`, `clients/`, `database/`, `base/`, `shares/`, `utils/`):** Environment-agnostic settings, client singletons, session helpers, shared base classes/enums, and pure utilities. **Never import `modules/`.**
- **Module Planes (`src/modules/`):**
  1. **`system/`** — Identity, auth, RBAC, sessions, profiles, and audit trail (N-Tier CRUD).
  2. **`rag/`** — Document ingestion, chunking, embeddings, hybrid Qdrant retrieval, reranking, and asset hydration.
  3. **`model_memory/`** — Scoped conversational memory subsystems isolated by interaction environment (e.g., `personal_chat/`, `workspace/`).
  4. **`router/`** — AI query classifiers and route executors isolated by interaction environment (e.g., `personal_chat/`, `workspace/`).
  5. **`personal_chat/`** *(and peer product domains)* — Product endpoints, conversations, messages, agent run/HIL tracking, and collaborative documents.
  6. **`mcp_server/`** — Guardrailed, tenant-scoped tools mounted onto `rag_mcp` (one folder per tool domain).

## 2. One-Way Dependency Direction
`Foundations ◄── system/ ◄── rag/ & model_memory/ ◄── router/ & mcp_server/ ◄── product domains (personal_chat/, ...)`
- **Zero circular imports:** Shared cross-plane types (e.g. `PipelineRoute`) belong in `src/shares/`, never cross-imported upward.
- **Strict Environment & Tenant Isolation:** Isolate data per owner/environment scope (`user_id`, `conversation_id`, or room/workspace scope) across Postgres, Qdrant collections, and Redis keys.

## 3. Core Engineering Principles
- **Separation of Concerns with Minimal Nested Abstraction:** Keep clear layer boundaries, but avoid unnecessary wrapper chains or deeply nested passthrough folders (prefer 1–2 direct layers over 4 thin abstractions).
- **Reuse First Over Duplication:** When an existing component solves the same technical problem (e.g., `DocumentReranker`, `DocumentEmbedder`, `_build_bm25_encoders`, `MaintainCacheKeyUtils`, `tokenizer`, `src/clients/`), reuse or parameterize it directly instead of re-implementing a parallel copy.
- **Short-Lived I/O Boundaries:** Never hold a request-scoped Postgres `AsyncSession` open across LLM SSE streams or pass it into `BackgroundTasks`—open short-lived isolated sessions per transactional unit.
