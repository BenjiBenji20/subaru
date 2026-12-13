# N-Tier Architecture Navigation

## Overview
Architecture standards are split into two levels:
- **Module Layer:** Macro separation across `src/modules/` planes (`system`, `rag`, `mcp_server`) and one-way dependency rules.
- **Access Layer:** Micro 5-layer N-tier CRUD pattern (`Router -> Service -> Repository -> Model`, bounded by `Schema`).

## Navigational Index

| Level | Entrypoint | Scope | Load When |
| --- | --- | --- | --- |
| **Module Layer** | [module_layer/README.md](./module_layer/README.md) | `system/`, `rag/`, `mcp_server/` boundaries | Deciding where new code belongs, cross-module imports, or AI/MCP boundaries |
| **Access Layer** | [access_layer/README.md](./access_layer/README.md) | `MODEL`, `REPOSITORY`, `SCHEMA`, `SERVICE`, `ROUTER` | Implementing or refactoring endpoints, services, repositories, ORM models, or DTOs |
