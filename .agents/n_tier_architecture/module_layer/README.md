# Module Layer (Modular Design & Separation of Concerns)

## Overview
Divides `src/modules/` into three distinct architectural planes so AI pipelines and LLM tools stay decoupled from deterministic CRUD:
1. **Control Plane (`system/`):** Classic N-Tier CRUD for identity, auth, RBAC, sessions, and audit logs.
2. **Intelligence & Data Plane (`rag/`):** Pure stateless AI engines separated from stateful orchestration pipelines.
3. **Tool & Guardrail Plane (`mcp_server/`):** Guardrailed, user-scoped tools exposed to untrusted LLM callers.

## Dependency Direction (One-Way Only)
`src/core, src/clients, src/base, src/database, src/exceptions` (Foundations — never import `modules/`)
`▲  system/ (CRUD)  ◄──  rag/ (reads user_id/models)  ◄──  mcp_server/ (wraps rag/ & clients/)`
- **Never reverse:** `system/` must never import `rag/` or `mcp_server/`; `rag/` must never import `mcp_server/` internals.
- **Router vs Tool split:** `modules/router/` owns conversational orchestration; `modules/mcp_server/<tool_domain>/` owns guardrailed, tool-isolated domains mounted onto `rag_mcp`.

## Navigational Index

| Module Plane | Document | Code Scope | Load When |
| --- | --- | --- | --- |
| **System** | [SYSTEM.md](./SYSTEM.md) | `src/modules/system/` | Working on auth, profile, RBAC, sessions, or audit trail |
| **RAG** | [RAG.md](./RAG.md) | `src/modules/rag/` | Working on chunking, embeddings, retrieval, ingestion, or routers |
| **MCP Server** | [MCP_SERVER.md](./MCP_SERVER.md) | `src/modules/mcp_server/` | Adding or modifying LLM tools, guardrails, or MCP server wiring |

For internal CRUD layer rules (`model`, `repository`, `schema`, `service`, `router`), see [../access_layer/README.md](../access_layer/README.md).
