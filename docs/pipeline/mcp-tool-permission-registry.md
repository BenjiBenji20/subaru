# MCP Tool Permission Registry & Runtime Scoping

The **MCP Tool Permission Registry** implements **2-tier governance** over all Model Context Protocol (MCP) tools—both built-in read-only RAG tools (`rag_mcp`) and external self-hosted or provider MCP servers. **Admins** control what exists in the catalog, its risk tier, and which RBAC permission unlocks it. **Users** connect their own encrypted credentials and configure per-tool preferences only for servers they are authorized to see. On every chat turn, the runtime resolver evaluates **4 live security gates** before exposing any tool to the LLM.

```mermaid
flowchart TD
    subgraph T1["Tier 1 — Admin Governance (/api/private/admin/mcp/...)"]
        Admin["Admin / SUPER_ADMIN\n(MCP:MCP_SERVER:* & MCP:MCP_TOOL:*)"]
        SSRF["SSRF Endpoint Guard\nBlocks localhost, private CIDRs,\n169.254.169.254, .local/.internal"]
        Reg["Register Server & Sync Tools\n• Auto-seeds built-in rag_mcp on startup\n• Assigns risk_level, default_approval_mode\n• Binds optional RBAC required_permission_id"]
        Admin --> SSRF --> Reg
    end

    subgraph T2["Tier 2 — User Plug-In (/api/private/mcp/...)"]
        Cat["GET /catalog\nLive RBAC filter via\nget_or_cache_user_permissions()"]
        Conn["POST /connections\nEncrypts API key / Bearer / OAuth2\nvia Fernet (MCPCredentialCipher)"]
        Pol["PUT /connections/{id}/policies/{tool_id}\nUser toggle & approval_mode\n(Forbids auto_approve on destructive tools)"]
        Cat --> Conn --> Pol
    end

    subgraph T3["Tier 3 — Runtime Agent Gate: resolve_user_tools(user_id)"]
        G1{"Gate 1: Global Switch\nserver.is_active &\ntool.is_enabled_globally?"}
        G2{"Gate 2: Live RBAC\nMCP:MCP_TOOL:EXECUTE +\nserver & tool permission?"}
        G3{"Gate 3: Connection\nBuilt-in open OR active\nUserMCPConnection?"}
        G4{"Gate 4: Policy & Risk Floor\nUser enabled? Destructive\nforces REQUIRE_HIL"}
        Out["ResolvedUserTools\n• allowed_tool_names -> LLM schema\n• approval_required_tools -> HIL pause\n• server_credentials -> Server memory only"]

        G1 -- "Pass" --> G2 -- "Pass" --> G3 -- "Pass" --> G4 --> Out
        G1 -- "Fail" --> Drop["Tool Excluded\n(Invisible to LLM)"]
        G2 -- "Fail (Instant Revocation)" --> Drop
        G3 -- "Fail" --> Drop
        G4 -- "Disabled" --> Drop
    end

    Reg -. "Catalog Stored in mcp.* Tables" .-> Cat
    Pol -. "Connections & Policies in mcp.* Tables" .-> G1
```

---

## 1. Two-Tier Governance Model & Data Tables

**Source:** `src/modules/mcp_server/model.py`, `src/modules/mcp_server/registry/`

| Table (`mcp` Schema) | Managed By | Purpose |
| --- | --- | --- |
| `mcp.mcp_servers` | Admin | Registered internal, self-hosted, or provider MCP servers, transport (`in_process`, `streamable_http`, `sse`), auth type, active switch, and optional `required_permission_id` FK to `rbac.permissions`. |
| `mcp.mcp_tools` | Admin (synced) | Individual tool definitions discovered from each server (`tool_name`, `input_schema`, `risk_level`, `default_approval_mode`, `is_enabled_globally`, and optional tool-level `required_permission_id`). |
| `mcp.user_mcp_connections` | User | Per-user binding to an authorized server holding Fernet-encrypted `encrypted_credentials` (`BYTEA`), `key_version`, connection status (`connected`, `expired`, `revoked`), and `is_enabled`. |
| `mcp.user_tool_policies` | User | Per-user, per-tool overrides (`is_enabled`, `approval_mode`: `auto_approve`, `require_hil`, `disabled`). |

### Built-In Server Startup Seeding
During FastAPI `lifespan` startup (`src/main.py`), right after `rbac_repo.sync_enums_to_db()`, `MCPRegistryService.seed_internal_rag_mcp()` idempotently registers the in-process `builtin-rag-mcp` server (`server_type=internal`, `transport=in_process`, `auth_type=none`) and syncs its 5 built-in read-only tools (`search_document_chunks`, `expand_chunk_context`, `run_duckdb_sql`, `inspect_image`, `inspect_prev_turns`) as `risk_level=read_only` and `default_approval_mode=auto_approve`.

---

## 2. Standard MCP RBAC Permissions (`MODULE:RESOURCE:ACTION`)

**Source:** `src/shares/rbac_enums.py`, `src/modules/mcp_server/registry/router.py`

MCP reuses the core `rbac.permissions` model with 11 default system permissions automatically synchronized on startup:

| Permission Code | Protected Scope | Default Roles |
| --- | --- | --- |
| `MCP:MCP_SERVER:CREATE` / `UPDATE` / `DELETE` | Admin server registration, updates, tool sync, deletion | `SUPER_ADMIN`, `ADMIN` |
| `MCP:MCP_SERVER:READ` | View registered MCP servers & user catalog | `SUPER_ADMIN`, `ADMIN`, `STAFF_USER`, `PUBLIC_USER` |
| `MCP:MCP_TOOL:READ` | View authorized tools in catalog | `SUPER_ADMIN`, `ADMIN`, `STAFF_USER`, `PUBLIC_USER` |
| `MCP:MCP_TOOL:UPDATE` / `DELETE` | Admin risk-tier, HIL default, permission gate & global toggle | `SUPER_ADMIN`, `ADMIN` |
| `MCP:MCP_TOOL:EXECUTE` | Baseline permission required by `resolve_user_tools()` to execute any MCP tool | `SUPER_ADMIN`, `ADMIN`, `STAFF_USER`, `PUBLIC_USER` |
| `MCP:MCP_CONNECTION:CREATE` / `READ` / `UPDATE` / `DELETE` | User connect, list, rotate credentials, disconnect & set tool policies | `SUPER_ADMIN`, `ADMIN`, `STAFF_USER`, `PUBLIC_USER` |

Admins can also create **custom RBAC permissions** via the RBAC API (e.g., `CUSTOM:JIRA:EXECUTE`) and bind them to `mcp_servers.required_permission_id` or `mcp_tools.required_permission_id` so only specific roles or users can discover, connect, or invoke sensitive enterprise integrations.

---

## 3. Runtime Resolution: The 4 Mandatory Security Gates

**Source:** `src/modules/mcp_server/registry/service.py` (`resolve_user_tools`)

On **every user turn**, before the router exposes tools to the LLM, `MCPRegistryService.resolve_user_tools(user_id)` evaluates all 4 gates in strict order:

1. **Gate 1 — Global Admin Kill-Switch:** Both `server.is_active` and `tool.is_enabled_globally` must be `True`. Disabling a server or tool immediately removes it for every user.
2. **Gate 2 — Live Redis-Cached RBAC Check (Instant Revocation):**
   - Loads live roles and permissions from `RBACService.get_or_cache_user_permissions(user_id)` (`SUPER_ADMIN` bypasses).
   - Verifies baseline `MCP:MCP_TOOL:EXECUTE`, plus `server.required_permission` and `tool.required_permission` (if set).
   - **Instant Revocation Guarantee:** If an admin revokes a user's role or permission, the RBAC cache invalidates immediately and Gate 2 drops those tools on the very next turn—**even if the user still has an active `UserMCPConnection` row (`status = connected`) in PostgreSQL**.
3. **Gate 3 — User Connection Check:** Built-in open servers (`transport = in_process` and `auth_type = none`) are available automatically; all external/authenticated servers require a user-owned `UserMCPConnection` with `status = connected` and `is_enabled = True`.
4. **Gate 4 — User Policy & Destructive Risk Floor:**
   - Excludes tools disabled by user policy (`is_enabled = False` or `approval_mode = disabled`) or by admin default (`disabled`).
   - **Non-Bypassable HIL Floor:** Any tool with `risk_level = destructive` **always** resolves to `effective_approval_mode = require_hil`, both at write time (HTTP `400 DESTRUCTIVE_AUTO_APPROVE_FORBIDDEN`) and at runtime (even if a database policy row were modified directly).

---

## 4. Credential Encryption & SSRF Guardrails

**Source:** `src/modules/mcp_server/crypto.py`, `src/core/settings.py`

- **Fernet Encryption at Rest (`MCPCredentialCipher`):** User API keys, bearer tokens, and OAuth2 token bundles are serialized and encrypted with `MCP_CREDENTIAL_ENCRYPTION_KEY` (AES-CBC + HMAC-SHA256) and tagged with `MCP_CREDENTIAL_KEY_VERSION`.
  - All HTTP response schemas expose only `hasCredentials: bool` and `keyVersion`—never raw secrets or ciphertext.
  - Decrypted credentials live strictly in server memory inside `ResolvedUserTools.server_credentials` and are never placed into LLM prompts or agent step logs.
  - If a connection's ciphertext fails decryption (e.g., key mismatch or corruption), only that server's tools are skipped cleanly without crashing the turn.
- **SSRF Protection (`validate_mcp_endpoint_url`):** Before saving or syncing any remote MCP server URL, the validator enforces `http`/`https`, rejects inline credentials (`user:pass@host`), and blocks `localhost`, `.localhost`, `.local`, `.internal`, cloud metadata IPs (`169.254.169.254`), and private/loopback/link-local/reserved CIDRs—unless explicitly matched by an admin-configured `MCP_SSRF_ALLOWED_HOSTS` allowlist for self-hosted internal MCP servers.

---

## Related Documentation
- **[Resource Gatekeeping: Hybrid RBAC/ABAC & Model Isolation](resource-access-and-abac.md)**
- **[Query Complexity Router](query-router.md)**
- **[Retrieval Pipeline](retrieval-pipeline.md)**
