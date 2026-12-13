# System Module (`src/modules/system/`)

## Responsibility
Deterministic enterprise control plane owning user identity, authentication, sessions, RBAC permissions, user profiles, and audit trails (`authentication/`, `profile/`, `rbac/`, `session/`, `audit_trail/`).

## Rules & Conventions
- **Strict N-Tier CRUD:** Every subdomain follows `../access_layer/` (`*_model.py`, `*_repository.py`, `*_schema.py`, `*_service.py`, `*_router.py`).
- **Schema Ownership:** Owns `auth` and `rbac` PostgreSQL schemas, JWT/cookie lifecycle, Redis session/rate-limit caching, and reusable auth/RBAC FastAPI dependencies (`src/dependencies/`).
- **Identity Contract:** Exposes verified `user_id` and role guards for downstream modules (`rag/`, `mcp_server/`) without coupling to them.
- **Cross-Subdomain Wiring:** Subdomains communicate through injected repositories/services (`Depends()`); guard cross-module ORM forward refs with `if TYPE_CHECKING:`.

## Strict Boundaries (Do NOT)
- **No** AI/LLM/VLM, Qdrant, Docling, or DuckDB imports inside `src/modules/system/`.
- **No** imports from `src/modules/rag/` or `src/modules/mcp_server/` (only read-only `TYPE_CHECKING` ORM type hints when required).
- **No** leaking raw passwords, token secrets, or unvalidated `user_id` inputs across module boundaries.
