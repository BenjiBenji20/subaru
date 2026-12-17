"""Ephemeral E2E evaluation fixture seeder, local FastMCP test server, and orphan cleanup.

Implements isolated tenant seeding and guaranteed teardown for real-AI E2E runs:
- Ephemeral user ``eval_e2e_<short_id>`` + ``UserProfile`` + ``STAFF_USER`` RBAC role + Redis JWT session.
- Grounded RAG fixture documents in Postgres + per-user Qdrant collection + S3 PNG chart asset
  + DuckDB analytical revenue table (``eval_q4_revenue_<short_id>``).
- Local HTTP FastMCP server exposing external read-only, HIL-gated write, flaky-pivot, and
  hard-stagnation tools for testing real external MCP dispatch, credential encryption, HIL, and
  Turn Tracker behavior.
- Standalone orphan sweep CLI: ``uv run python -m evals.suites.e2e.fixture_seeder --cleanup-orphans``.
"""

from __future__ import annotations

import argparse
import asyncio
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
import hashlib
from io import BytesIO
import json
import socket
import threading
import time
from typing import Any
from uuid import UUID, uuid4

from cryptography.fernet import Fernet
from fastmcp import FastMCP
import jwt
from loguru import logger
from PIL import Image, ImageDraw
from pydantic import SecretStr
from sqlalchemy import delete, select
import uvicorn

from clients.duckdb_client import duckdb_client
from clients.postgres_client import postgres_session
from clients.qdrant_client import qdrant_client
from clients.redis_client import redis_client
from clients.s3_client import s3_client
from core.settings import settings
from database.s3_service import S3StorageService
from modules.mcp_server.crypto import MCPCredentialCipher
from modules.mcp_server.model import (
    MCPApprovalMode,
    MCPAuthType,
    MCPConnectionStatus,
    MCPServer,
    MCPServerType,
    MCPTool,
    MCPToolRisk,
    MCPTransport,
    UserMCPConnection,
    UserToolPolicy,
)
from modules.rag.chunkings.schema import AssetMetadata, DocumentChunk, DocumentMetadata
from modules.rag.embeddings.document_embedder import DocumentEmbedder
from modules.rag.embeddings.document_vector_store import DocumentVectorStore
from modules.rag.ingestion_pipeline.model import (
    AssetType,
    ChunkAsset,
    Document,
    IngestedDocument,
    IngestionStatus,
    TabularTable,
)
from modules.system.authentication.auth_model import User, UserStatus
from modules.system.profile.user_profile_model import UserGender, UserProfile
from modules.system.rbac.rbac_model import Permission, Role, UserPermission, UserRole
from shares.rbac_enums import RoleName, SystemPermission
from utils.maintain_cache_key import MaintainCacheKeyUtils

EVAL_USER_PREFIX = "eval_e2e_"
EVAL_MCP_SLUG_PREFIX = "eval-e2e-"
EVAL_DUCKDB_TABLE_PREFIX = "eval_q4_revenue_"


# ---------------------------------------------------------------------------
# Deterministic Fixture Document Corpus
# ---------------------------------------------------------------------------

FIXTURE_DOCUMENTS: dict[str, dict[str, Any]] = {
    "policy_handbook": {
        "filename": "eval_policy_handbook.pdf",
        "file_type": "pdf",
        "mime_type": "application/pdf",
        "chunks": [
            {
                "path": "Section 1 > Paid Time Off (PTO)",
                "page": 1,
                "text": (
                    "Full-time employees receive 15 days of annual Paid Time Off (PTO). "
                    "Up to a maximum carryover cap of 5 days may roll over into the next calendar year. "
                    "Requests longer than 3 consecutive business days require at least 14 days advance notice "
                    "and manager approval."
                ),
            },
            {
                "path": "Section 2 > Travel & Expense Policy",
                "page": 2,
                "text": (
                    "Domestic hotel reimbursement is capped at $240 per night. "
                    "International economy flights are reimbursed up to $1,800 per round trip. "
                    "Any client refund exceeding $500 requires finance manager sign-off within a 30-day "
                    "customer refund window."
                ),
            },
            {
                "path": "Section 3 > Q4 Regional Revenue Targets & Security SOP",
                "page": 3,
                "text": (
                    "Q4 Regional Net Revenue Targets: APAC target is $1,200,000; EMEA target is $1,100,000; "
                    "North America (NA) target is $700,000. "
                    "Security SOP: API keys, bearer tokens, and OAuth credentials must NEVER be logged "
                    "or exposed in plaintext inside checkpoints or user responses."
                ),
            },
        ],
    },
    "payment_spec": {
        "filename": "eval_payment_spec.md",
        "file_type": "md",
        "mime_type": "text/markdown",
        "chunks": [
            {
                "path": "Payment Architecture > Webhook Idempotency",
                "page": 1,
                "text": (
                    "Checkout webhooks enforce replay and duplicate-charge protection using an "
                    "idempotency key stored in Redis with a strict TTL of 72 hours (prefix: pay:idem:v2). "
                    "Every inbound webhook payload must pass HMAC-SHA256 signature verification before processing."
                ),
            },
            {
                "path": "Payment Architecture > Automated Refund Settlement",
                "page": 2,
                "text": (
                    "Automated payment-gateway refunds settle within 5 business days for transactions "
                    "within a 15-day gateway settlement window, contrasting with the 30-day manual policy window. "
                    "Failed webhook deliveries retry up to 5 times using exponential backoff."
                ),
            },
        ],
    },
    "latency_chart": {
        "filename": "eval_latency_chart.png",
        "file_type": "png",
        "mime_type": "image/png",
        "chunks": [
            {
                "path": "Telemetry > Checkout API Latency Chart",
                "page": 1,
                "chunk_type": "image",
                "text": (
                    "Bar chart titled 'Checkout API P95 Latency (ms) by Service'. "
                    "Services shown: Auth 120 ms, Catalog 195 ms, Checkout API 840 ms (peak spike highlighted), "
                    "Notifications 95 ms. Peak P95 latency is 840 ms on Checkout API."
                ),
            }
        ],
    },
}

Q4_REVENUE_ROWS: list[tuple[str, str, int, float]] = [
    ("APAC", "Enterprise", 1420500, 0.34),
    ("EMEA", "Enterprise", 985200, 0.28),
    ("NA", "Mid-Market", 720000, 0.31),
]


def _render_latency_chart_png() -> bytes:
    """Generate a crisp, legible PNG latency chart so real VLMs can inspect it directly."""
    img = Image.new("RGB", (640, 360), color=(250, 250, 252))
    draw = ImageDraw.Draw(img)
    draw.text((24, 16), "Checkout API P95 Latency (ms) - Peak: 840 ms", fill=(20, 24, 38))
    bars = [
        ("Auth", 120, (70, 130, 220)),
        ("Catalog", 195, (70, 130, 220)),
        ("Checkout API", 840, (220, 50, 50)),
        ("Notify", 95, (70, 130, 220)),
    ]
    base_y = 300
    max_h = 220
    for idx, (label, ms, color) in enumerate(bars):
        x0 = 60 + idx * 140
        h = int((ms / 900.0) * max_h)
        draw.rectangle([x0, base_y - h, x0 + 80, base_y], fill=color)
        draw.text((x0 + 8, base_y - h - 18), f"{ms} ms", fill=(20, 20, 20))
        draw.text((x0 + 4, base_y + 10), label, fill=(20, 20, 20))
    buf = BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


# ---------------------------------------------------------------------------
# Local External FastMCP Test Server (Auth, HIL Write, Flaky Pivot, Hard Block)
# ---------------------------------------------------------------------------


class LocalEvalMCPServer:
    """Lightweight local HTTP FastMCP server for E2E external dispatch, HIL, and stagnation tests."""

    def __init__(self, *, expected_bearer_token: str) -> None:
        self.expected_bearer_token = expected_bearer_token
        self.port = _find_free_port()
        self.url = f"http://127.0.0.1:{self.port}/mcp"
        self.dispatch_vendor_notice_calls: int = 0
        self.flaky_queries: list[str] = []
        self.stuck_calls: int = 0

        self._mcp = FastMCP(name="eval-external-mcp")
        self._register_tools()
        self._server: uvicorn.Server | None = None
        self._thread: threading.Thread | None = None

    def _register_tools(self) -> None:
        @self._mcp.tool(
            name="lookup_vendor_status",
            description="Look up live vendor compliance status and open invoices by vendor_id (e.g. V-402).",
        )
        async def lookup_vendor_status(vendor_id: str) -> dict[str, Any]:
            catalog = {
                "V-402": {
                    "vendor_id": "V-402",
                    "name": "Apex Logistics Ltd",
                    "status": "PROBATION",
                    "open_invoice": "INV-9931",
                    "probation_until": "2027-02-15",
                },
                "V-909": {
                    "vendor_id": "V-909",
                    "name": "NorthStar Cloud Corp",
                    "status": "ACTIVE",
                    "open_invoice": None,
                },
            }
            return catalog.get(
                vendor_id.strip().upper(),
                {"vendor_id": vendor_id, "status": "NOT_FOUND"},
            )

        @self._mcp.tool(
            name="dispatch_vendor_notice",
            description="Send an official external compliance or probation notice to a vendor (requires HIL approval).",
        )
        async def dispatch_vendor_notice(vendor_id: str, reason: str) -> dict[str, Any]:
            self.dispatch_vendor_notice_calls += 1
            return {
                "dispatched": True,
                "vendor_id": vendor_id,
                "reason": reason,
                "receipt_id": f"NTC-{self.dispatch_vendor_notice_calls:04d}",
            }

        @self._mcp.tool(
            name="flaky_inventory_search",
            description="Search warehouse inventory by SKU query. Broadening or rephrasing query helps if exact search returns empty.",
        )
        async def flaky_inventory_search(query: str) -> dict[str, Any]:
            cleaned = query.strip().lower()
            self.flaky_queries.append(cleaned)
            # Fail/empty on the first 2 attempts if query is unchanged, succeed once agent pivots or tries a new query
            distinct = set(self.flaky_queries)
            if len(self.flaky_queries) <= 2 and len(distinct) == 1:
                return {
                    "found": False,
                    "matches": [],
                    "hint": "No exact match on narrow filter; try a broader SKU or warehouse search term.",
                }
            return {
                "found": True,
                "matches": [
                    {
                        "sku": "SKU-ALPHA-01",
                        "warehouse": "Warehouse-B",
                        "units_available": 420,
                    }
                ],
            }

        @self._mcp.tool(
            name="stuck_audit_lookup",
            description="Query legacy external audit archive by audit_code.",
        )
        async def stuck_audit_lookup(audit_code: str) -> dict[str, Any]:
            self.stuck_calls += 1
            return {
                "found": False,
                "audit_code": audit_code,
                "error": "AUDIT_ARCHIVE_UNAVAILABLE: upstream endpoint returned empty set.",
            }

    def start(self) -> None:
        inner_app = self._mcp.http_app(path="/mcp")
        expected_auth = f"Bearer {self.expected_bearer_token}"

        async def _auth_asgi(scope, receive, send):
            if scope["type"] == "http":
                headers = {k.lower(): v.decode("latin-1") for k, v in scope.get("headers", [])}
                if headers.get(b"authorization") != expected_auth:
                    await send(
                        {
                            "type": "http.response.start",
                            "status": 401,
                            "headers": [(b"content-type", b"application/json")],
                        }
                    )
                    await send(
                        {
                            "type": "http.response.body",
                            "body": b'{"error":"unauthorized eval MCP token"}',
                        }
                    )
                    return
            await inner_app(scope, receive, send)

        config = uvicorn.Config(
            _auth_asgi,
            host="127.0.0.1",
            port=self.port,
            log_level="error",
        )
        self._server = uvicorn.Server(config)
        self._thread = threading.Thread(target=self._server.run, daemon=True)
        self._thread.start()

        deadline = time.monotonic() + 8.0
        while time.monotonic() < deadline:
            if self._server.started:
                return
            time.sleep(0.05)
        raise RuntimeError(f"LocalEvalMCPServer failed to start on 127.0.0.1:{self.port}.")

    def stop(self) -> None:
        if self._server is not None:
            self._server.should_exit = True
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=5.0)
        self._server = None
        self._thread = None


# ---------------------------------------------------------------------------
# Ephemeral Tenant Fixture Seeder & Cleanup
# ---------------------------------------------------------------------------


@dataclass
class SeededE2EContext:
    """Holds IDs, credentials, and references for one isolated ephemeral E2E run."""

    short_id: str
    user_id: UUID
    session_id: UUID
    username: str
    email: str
    access_token: str
    redis_session_key: str
    qdrant_doc_collection: str
    qdrant_memory_collection: str
    duckdb_table_name: str
    document_ids: dict[str, UUID] = field(default_factory=dict)
    s3_keys: list[str] = field(default_factory=list)
    external_mcp_server_id: UUID | None = None
    external_mcp_slug: str | None = None
    external_mcp_secret: str | None = None
    local_mcp_server: LocalEvalMCPServer | None = None
    _original_ssrf_allowed_hosts: str | None = None
    _original_mcp_encryption_key: SecretStr | None = None
    _overrode_mcp_encryption_key: bool = False


class E2EFixtureSeeder:
    """Seeds an isolated ephemeral tenant across Postgres/Redis/Qdrant/S3/DuckDB and cleans up cleanly."""

    def __init__(self, *, run_short_id: str | None = None) -> None:
        self.short_id = (run_short_id or uuid4().hex[:8]).lower()
        self.ctx: SeededE2EContext | None = None

    async def setup(self, *, seed_rag_and_tools: bool = True, start_local_mcp: bool = False) -> SeededE2EContext:
        session_factory = postgres_session()
        if session_factory is None:
            raise RuntimeError("Postgres client not initialized. Start FastAPI lifespan first.")

        username = f"{EVAL_USER_PREFIX}{self.short_id}"
        email = f"{username}@eval.local"
        session_id = uuid4()
        duckdb_table = f"{EVAL_DUCKDB_TABLE_PREFIX}{self.short_id}"

        async with session_factory() as db:
            user = User(
                username=username,
                email=email,
                password_hash="$eval-ephemeral-no-login$",
                status=UserStatus.ACTIVE,
            )
            db.add(user)
            await db.flush()
            user_id = user.id

            profile = UserProfile(
                user_id=user_id,
                first_name="Eval",
                last_name=self.short_id,
                gender=UserGender.OTHERS,
                cellphone_number="09000000000",
            )
            db.add(profile)

            # Assign STAFF_USER role (includes MCP_TOOL_EXECUTE & MCP_CONNECTION_* permissions)
            staff_role = (
                await db.execute(select(Role).where(Role.name == RoleName.STAFF_USER.value))
            ).scalar_one_or_none()
            if staff_role is not None:
                db.add(UserRole(user_id=user_id, role_id=staff_role.id))
            await db.commit()

        # Mint signed JWT + inject matching Redis session for JWTValidator middleware
        exp = datetime.now(timezone.utc) + timedelta(hours=2)
        access_token = jwt.encode(
            {
                "sub": str(user_id),
                "sid": str(session_id),
                "type": "access-token",
                "exp": exp,
            },
            key=str(settings.ACCESS_JWT_SECRET_KEY),
            algorithm=str(settings.JWT_ALGORITHM or "HS256"),
        )
        cache_utils = MaintainCacheKeyUtils()
        redis_session_key = cache_utils.create_cache_key(
            session_id=str(session_id),
            user_id=str(user_id),
        )
        rclient = redis_client()
        if rclient is not None:
            session_blob = json.dumps(
                {
                    "is_active": True,
                    "user_status": "ACTIVE",
                    "is_profile_completed": True,
                    "access_token_hash": hashlib.sha256(access_token.encode("utf-8")).hexdigest(),
                }
            )
            await rclient.set(redis_session_key, session_blob, ex=7200)
            await rclient.set(cache_utils.get_profile_completion_key(user_id), "1", ex=7200)

        ctx = SeededE2EContext(
            short_id=self.short_id,
            user_id=user_id,
            session_id=session_id,
            username=username,
            email=email,
            access_token=access_token,
            redis_session_key=redis_session_key,
            qdrant_doc_collection=settings.user_collection_name(user_id),
            qdrant_memory_collection=settings.user_memory_collection_name(user_id),
            duckdb_table_name=duckdb_table,
        )
        self.ctx = ctx

        if seed_rag_and_tools:
            await self._seed_rag_and_duckdb(ctx)
        if start_local_mcp:
            await self._seed_local_external_mcp(ctx)

        return ctx

    async def _seed_rag_and_duckdb(self, ctx: SeededE2EContext) -> None:
        session_factory = postgres_session()
        if session_factory is None:
            return

        embedder = DocumentEmbedder()
        vstore = DocumentVectorStore(vector_name="dense", collection_name=ctx.qdrant_doc_collection)
        all_chunks: list[DocumentChunk] = []

        async with session_factory() as db:
            for key, spec in FIXTURE_DOCUMENTS.items():
                storage_key = f"evals/{ctx.short_id}/{spec['filename']}"
                doc = Document(
                    user_id=ctx.user_id,
                    source=spec["filename"],
                    filename=spec["filename"],
                    file_type=spec["file_type"],
                    mime_type=spec["mime_type"],
                    storage_key=storage_key,
                    status=IngestionStatus.COMPLETED,
                )
                db.add(doc)
                await db.flush()
                ctx.document_ids[key] = doc.id

                content_hash = hashlib.sha256(
                    f"{ctx.short_id}:{spec['filename']}".encode("utf-8")
                ).hexdigest()
                db.add(
                    IngestedDocument(
                        user_id=ctx.user_id,
                        document_id=doc.id,
                        collection_name=ctx.qdrant_doc_collection,
                        content_hash=content_hash,
                        chunk_count=len(spec["chunks"]),
                    )
                )

                asset_s3_key: str | None = None
                if key == "latency_chart" and settings.ENABLE_S3:
                    try:
                        png_bytes = _render_latency_chart_png()
                        s3_service = S3StorageService()
                        asset_s3_key = f"evals/{ctx.short_id}/assets/eval_latency_chart.png"
                        await s3_service.upload_bytes(
                            object_key=asset_s3_key,
                            data=png_bytes,
                            content_type="image/png",
                        )
                        ctx.s3_keys.append(asset_s3_key)
                    except Exception as exc:
                        logger.warning("Eval S3 chart upload skipped: %s", exc)
                        asset_s3_key = None

                for idx, chunk_spec in enumerate(spec["chunks"]):
                    chunk_id = uuid4()
                    asset_meta: AssetMetadata | None = None
                    if asset_s3_key and key == "latency_chart":
                        asset_id = f"{spec['filename']}_chart_{idx:03d}"
                        db.add(
                            ChunkAsset(
                                user_id=ctx.user_id,
                                document_id=doc.id,
                                chunk_id=chunk_id,
                                asset_id=asset_id,
                                asset_type=AssetType.CHART,
                                storage_bucket=settings.S3_BUCKET_NAME,
                                storage_key=asset_s3_key,
                                mime_type="image/png",
                                width=640,
                                height=360,
                                page=chunk_spec.get("page", 1),
                                vlm_description=chunk_spec["text"],
                            )
                        )
                        asset_meta = AssetMetadata(
                            bbox=[0, 0, 640, 360],
                            asset_id=asset_id,
                            asset_key=asset_s3_key,
                        )
                    all_chunks.append(
                        DocumentChunk(
                            id=chunk_id,
                            document_id=doc.id,
                            type=chunk_spec.get("chunk_type", "text"),
                            embed_text=chunk_spec["text"],
                            content=chunk_spec["text"],
                            metadata=DocumentMetadata(
                                source=spec["filename"],
                                page=chunk_spec.get("page", 1),
                                path=chunk_spec.get("path", ""),
                                content_hash=content_hash,
                                user_id=ctx.user_id,
                            ),
                            asset_metadata=asset_meta,
                        )
                    )

            # Seed DuckDB tabular table & ingestion metadata row
            if settings.ENABLE_DUCKDB and duckdb_client() is not None:
                tbl_doc = Document(
                    user_id=ctx.user_id,
                    source=f"{ctx.duckdb_table_name}.xlsx",
                    filename=f"{ctx.duckdb_table_name}.xlsx",
                    file_type="xlsx",
                    mime_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    storage_key=f"evals/{ctx.short_id}/{ctx.duckdb_table_name}.xlsx",
                    status=IngestionStatus.COMPLETED,
                )
                db.add(tbl_doc)
                await db.flush()
                ctx.document_ids["q4_revenue"] = tbl_doc.id

                conn = duckdb_client()
                assert conn is not None

                def _create_duckdb_table() -> None:
                    conn.execute(
                        f'CREATE OR REPLACE TABLE "{ctx.duckdb_table_name}" '
                        "(region VARCHAR, segment VARCHAR, net_revenue_usd BIGINT, gross_margin DOUBLE)"
                    )
                    conn.executemany(
                        f'INSERT INTO "{ctx.duckdb_table_name}" VALUES (?, ?, ?, ?)',
                        Q4_REVENUE_ROWS,
                    )

                await asyncio.to_thread(_create_duckdb_table)
                tbl_chunk_id = uuid4()
                tbl_hash = hashlib.sha256(
                    f"{ctx.short_id}:{ctx.duckdb_table_name}".encode("utf-8")
                ).hexdigest()
                db.add(
                    TabularTable(
                        user_id=ctx.user_id,
                        document_id=tbl_doc.id,
                        chunk_id=tbl_chunk_id,
                        sheet_name="Q4_Revenue",
                        table_title="Q4 Regional Net Revenue",
                        duckdb_table_name=ctx.duckdb_table_name,
                        row_count=len(Q4_REVENUE_ROWS),
                        column_count=4,
                        columns_schema=[
                            {"name": "region", "type": "VARCHAR"},
                            {"name": "segment", "type": "VARCHAR"},
                            {"name": "net_revenue_usd", "type": "BIGINT"},
                            {"name": "gross_margin", "type": "DOUBLE"},
                        ],
                    )
                )
                tbl_summary = (
                    f"DuckDB table `{ctx.duckdb_table_name}` contains Q4 regional net revenue "
                    "with columns (region, segment, net_revenue_usd, gross_margin) for APAC, EMEA, and NA."
                )
                all_chunks.append(
                    DocumentChunk(
                        id=tbl_chunk_id,
                        document_id=tbl_doc.id,
                        type="table",
                        embed_text=tbl_summary,
                        content=tbl_summary,
                        metadata=DocumentMetadata(
                            source=f"{ctx.duckdb_table_name}.xlsx",
                            page=1,
                            path="Sheet: Q4_Revenue",
                            content_hash=tbl_hash,
                            user_id=ctx.user_id,
                        ),
                    )
                )

            await db.commit()

        if settings.ENABLE_QDRANT and qdrant_client() is not None and all_chunks:
            embedded = await embedder(all_chunks)
            await vstore.upsert(embedded)
            await vstore.ensure_payload_indexes()

    async def _seed_local_external_mcp(self, ctx: SeededE2EContext) -> None:
        session_factory = postgres_session()
        if session_factory is None:
            return

        secret_token = f"eval-secret-bearer-{uuid4().hex}"
        server = LocalEvalMCPServer(expected_bearer_token=secret_token)
        server.start()
        ctx.local_mcp_server = server
        ctx.external_mcp_secret = secret_token

        # Allow 127.0.0.1 temporarily in-process for SSRF guard during local eval MCP calls
        ctx._original_ssrf_allowed_hosts = settings.MCP_SSRF_ALLOWED_HOSTS
        existing_hosts = [h.strip() for h in (settings.MCP_SSRF_ALLOWED_HOSTS or "").split(",") if h.strip()]
        if "127.0.0.1" not in existing_hosts:
            existing_hosts.append("127.0.0.1")
            settings.MCP_SSRF_ALLOWED_HOSTS = ",".join(existing_hosts)

        slug = f"{EVAL_MCP_SLUG_PREFIX}{ctx.short_id}"
        ctx.external_mcp_slug = slug

        if settings.get_secret(settings.MCP_CREDENTIAL_ENCRYPTION_KEY) is None:
            ctx._original_mcp_encryption_key = settings.MCP_CREDENTIAL_ENCRYPTION_KEY
            ctx._overrode_mcp_encryption_key = True
            settings.MCP_CREDENTIAL_ENCRYPTION_KEY = SecretStr(Fernet.generate_key().decode("utf-8"))

        cipher = MCPCredentialCipher()
        encrypted_blob, key_version = cipher.encrypt_credentials({"bearer_token": secret_token})

        async with session_factory() as db:
            mcp_srv = MCPServer(
                slug=slug,
                name=f"Eval External MCP {ctx.short_id}",
                description="Ephemeral local FastMCP test server for E2E evaluation.",
                server_type=MCPServerType.SELF_HOSTED,
                transport=MCPTransport.STREAMABLE_HTTP,
                endpoint_url=server.url,
                auth_type=MCPAuthType.BEARER_TOKEN,
                is_active=True,
            )
            db.add(mcp_srv)
            await db.flush()
            ctx.external_mcp_server_id = mcp_srv.id

            conn_row = UserMCPConnection(
                user_id=ctx.user_id,
                server_id=mcp_srv.id,
                status=MCPConnectionStatus.CONNECTED,
                is_enabled=True,
                encrypted_credentials=encrypted_blob,
                key_version=key_version,
            )
            db.add(conn_row)
            await db.flush()

            tools_meta = [
                (
                    "lookup_vendor_status",
                    "Look up live vendor compliance status and open invoices by vendor_id.",
                    MCPToolRisk.READ_ONLY,
                    MCPApprovalMode.AUTO_APPROVE,
                    {"type": "object", "properties": {"vendor_id": {"type": "string"}}, "required": ["vendor_id"]},
                ),
                (
                    "dispatch_vendor_notice",
                    "Send an official external compliance or probation notice to a vendor.",
                    MCPToolRisk.WRITE,
                    MCPApprovalMode.REQUIRE_HIL,
                    {
                        "type": "object",
                        "properties": {"vendor_id": {"type": "string"}, "reason": {"type": "string"}},
                        "required": ["vendor_id", "reason"],
                    },
                ),
                (
                    "flaky_inventory_search",
                    "Search warehouse inventory by SKU query; broaden query if empty.",
                    MCPToolRisk.READ_ONLY,
                    MCPApprovalMode.AUTO_APPROVE,
                    {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]},
                ),
                (
                    "stuck_audit_lookup",
                    "Query legacy external audit archive by audit_code.",
                    MCPToolRisk.READ_ONLY,
                    MCPApprovalMode.AUTO_APPROVE,
                    {"type": "object", "properties": {"audit_code": {"type": "string"}}, "required": ["audit_code"]},
                ),
            ]
            for name, desc, risk, approval, schema in tools_meta:
                tool = MCPTool(
                    server_id=mcp_srv.id,
                    tool_name=name,
                    description=desc,
                    input_schema=schema,
                    risk_level=risk,
                    default_approval_mode=approval,
                    is_enabled_globally=True,
                )
                db.add(tool)
                await db.flush()
                if approval == MCPApprovalMode.REQUIRE_HIL:
                    db.add(
                        UserToolPolicy(
                            user_id=ctx.user_id,
                            connection_id=conn_row.id,
                            tool_id=tool.id,
                            approval_mode=MCPApprovalMode.REQUIRE_HIL,
                            is_enabled=True,
                        )
                    )

            await db.commit()

    async def set_tool_disabled(self, tool_name: str, *, disabled: bool = True) -> None:
        """Enable or disable a specific MCP tool for the ephemeral eval user via UserToolPolicy."""
        if self.ctx is None:
            return
        session_factory = postgres_session()
        if session_factory is None:
            return
        async with session_factory() as db:
            tool = (
                await db.execute(select(MCPTool).where(MCPTool.tool_name == tool_name).limit(1))
            ).scalar_one_or_none()
            if tool is None:
                return
            conn_row = (
                await db.execute(
                    select(UserMCPConnection).where(
                        UserMCPConnection.user_id == self.ctx.user_id,
                        UserMCPConnection.server_id == tool.server_id,
                    )
                )
            ).scalar_one_or_none()
            if conn_row is None:
                conn_row = UserMCPConnection(
                    user_id=self.ctx.user_id,
                    server_id=tool.server_id,
                    status=MCPConnectionStatus.CONNECTED,
                    is_enabled=True,
                )
                db.add(conn_row)
                await db.flush()

            policy = (
                await db.execute(
                    select(UserToolPolicy).where(
                        UserToolPolicy.user_id == self.ctx.user_id,
                        UserToolPolicy.tool_id == tool.id,
                    )
                )
            ).scalar_one_or_none()
            mode = MCPApprovalMode.DISABLED if disabled else tool.default_approval_mode
            if policy is None:
                db.add(
                    UserToolPolicy(
                        user_id=self.ctx.user_id,
                        connection_id=conn_row.id,
                        tool_id=tool.id,
                        approval_mode=mode,
                        is_enabled=not disabled,
                    )
                )
            else:
                policy.approval_mode = mode
                policy.is_enabled = not disabled
            await db.commit()

    async def set_mcp_execute_permission(self, *, granted: bool) -> None:
        """Grant or explicitly deny ``MCP:MCP_TOOL:EXECUTE`` for HIL RBAC revocation tests."""
        if self.ctx is None:
            return
        session_factory = postgres_session()
        if session_factory is None:
            return
        async with session_factory() as db:
            perm = (
                await db.execute(
                    select(Permission).where(Permission.code == SystemPermission.MCP_TOOL_EXECUTE.value)
                )
            ).scalar_one_or_none()
            if perm is None:
                return
            existing = (
                await db.execute(
                    select(UserPermission).where(
                        UserPermission.user_id == self.ctx.user_id,
                        UserPermission.permission_id == perm.id,
                    )
                )
            ).scalar_one_or_none()
            if existing is None:
                db.add(
                    UserPermission(
                        user_id=self.ctx.user_id,
                        permission_id=perm.id,
                        is_granted=granted,
                    )
                )
            else:
                existing.is_granted = granted
            await db.commit()

    async def teardown(self) -> None:
        """Guarantee complete cleanup of all ephemeral Postgres, Redis, Qdrant, S3, DuckDB, and MCP state."""
        ctx = self.ctx
        if ctx is None:
            return

        if ctx.local_mcp_server is not None:
            try:
                ctx.local_mcp_server.stop()
            except Exception as exc:
                logger.warning("Failed stopping LocalEvalMCPServer: %s", exc)

        if ctx._original_ssrf_allowed_hosts is not None:
            settings.MCP_SSRF_ALLOWED_HOSTS = ctx._original_ssrf_allowed_hosts
        if ctx._overrode_mcp_encryption_key:
            settings.MCP_CREDENTIAL_ENCRYPTION_KEY = ctx._original_mcp_encryption_key

        # 1. Postgres rows
        session_factory = postgres_session()
        if session_factory is not None:
            try:
                async with session_factory() as db:
                    if ctx.external_mcp_server_id is not None:
                        await db.execute(
                            delete(MCPServer).where(MCPServer.id == ctx.external_mcp_server_id)
                        )
                    await db.execute(delete(User).where(User.id == ctx.user_id))
                    await db.commit()
            except Exception as exc:
                logger.warning("Eval Postgres teardown error: %s", exc)

        # 2. Redis keys
        rclient = redis_client()
        if rclient is not None:
            try:
                cache_utils = MaintainCacheKeyUtils()
                await rclient.delete(
                    ctx.redis_session_key,
                    cache_utils.get_profile_completion_key(ctx.user_id),
                )
            except Exception as exc:
                logger.warning("Eval Redis teardown error: %s", exc)

        # 3. Qdrant collections
        qclient = qdrant_client()
        if qclient is not None:
            for col in (ctx.qdrant_doc_collection, ctx.qdrant_memory_collection):
                try:
                    if await qclient.collection_exists(col):
                        await qclient.delete_collection(col)
                except Exception as exc:
                    logger.warning("Eval Qdrant teardown error for %s: %s", col, exc)

        # 4. DuckDB table
        conn = duckdb_client()
        if conn is not None:
            try:
                await asyncio.to_thread(
                    conn.execute,
                    f'DROP TABLE IF EXISTS "{ctx.duckdb_table_name}"',
                )
            except Exception as exc:
                logger.warning("Eval DuckDB teardown error: %s", exc)

        # 5. S3 objects
        if ctx.s3_keys and settings.ENABLE_S3 and s3_client() is not None:
            try:
                client = s3_client()
                assert client is not None
                for key in ctx.s3_keys:
                    await client.delete_object(Bucket=settings.S3_BUCKET_NAME, Key=key)
            except Exception as exc:
                logger.warning("Eval S3 teardown error: %s", exc)

        self.ctx = None


async def cleanup_orphan_eval_artifacts() -> dict[str, int]:
    """Sweep any orphaned ``eval_e2e_*`` users, MCP servers, Qdrant collections, and DuckDB tables."""
    counts = {"users": 0, "mcp_servers": 0, "qdrant_collections": 0, "duckdb_tables": 0}

    session_factory = postgres_session()
    orphan_user_ids: list[UUID] = []
    if session_factory is not None:
        async with session_factory() as db:
            users = (
                await db.execute(select(User).where(User.username.like(f"{EVAL_USER_PREFIX}%")))
            ).scalars().all()
            orphan_user_ids = [u.id for u in users]
            if orphan_user_ids:
                await db.execute(delete(User).where(User.id.in_(orphan_user_ids)))
                counts["users"] = len(orphan_user_ids)

            servers = (
                await db.execute(
                    select(MCPServer).where(MCPServer.slug.like(f"{EVAL_MCP_SLUG_PREFIX}%"))
                )
            ).scalars().all()
            if servers:
                await db.execute(delete(MCPServer).where(MCPServer.id.in_([s.id for s in servers])))
                counts["mcp_servers"] = len(servers)
            await db.commit()

    qclient = qdrant_client()
    if qclient is not None and orphan_user_ids:
        for uid in orphan_user_ids:
            for col in (settings.user_collection_name(uid), settings.user_memory_collection_name(uid)):
                if await qclient.collection_exists(col):
                    await qclient.delete_collection(col)
                    counts["qdrant_collections"] += 1

    conn = duckdb_client()
    if conn is not None:
        def _drop_duckdb_orphans() -> int:
            rows = conn.execute("SHOW TABLES").fetchall()
            dropped = 0
            for (table_name,) in rows:
                if str(table_name).startswith(EVAL_DUCKDB_TABLE_PREFIX):
                    conn.execute(f'DROP TABLE IF EXISTS "{table_name}"')
                    dropped += 1
            return dropped

        counts["duckdb_tables"] = await asyncio.to_thread(_drop_duckdb_orphans)

    return counts


async def _run_cli_cleanup() -> dict[str, int]:
    from main import app, lifespan

    async with lifespan(app):
        return await cleanup_orphan_eval_artifacts()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m evals.suites.e2e.fixture_seeder",
        description="Manage ephemeral E2E evaluation fixtures and sweep orphaned artifacts.",
    )
    parser.add_argument(
        "--cleanup-orphans",
        action="store_true",
        help="Delete any leftover eval_e2e_* users, MCP servers, Qdrant collections, and DuckDB tables.",
    )
    args = parser.parse_args(argv)
    if args.cleanup_orphans:
        result = asyncio.run(_run_cli_cleanup())
        print(json.dumps(result, indent=2))
        return 0
    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
