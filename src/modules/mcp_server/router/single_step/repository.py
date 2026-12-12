import base64
from datetime import date, datetime, time
from decimal import Decimal
import ipaddress
import json
import logging
import mimetypes
from typing import TYPE_CHECKING, Any
from urllib.parse import urlparse
from uuid import UUID

import duckdb
from openai import (
    APIConnectionError,
    APITimeoutError,
    AsyncOpenAI,
    InternalServerError,
    RateLimitError,
)
from qdrant_client import AsyncQdrantClient
from redis.asyncio import Redis as AsyncRedis
from sqlalchemy.ext.asyncio import AsyncSession
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_random_exponential,
)

from core.settings import settings
from database.s3_service import S3StorageService
from modules.mcp_server.router.single_step.schema import TurnDetail
from modules.rag.chunkings.schema import AssetMetadata
from modules.rag.retrieval_pipeline.repository import RetrieverRepository
from modules.rag.retriever.asset_hydrator import AssetHydrator
from modules.rag.retriever.schema import RetrievedChunk

if TYPE_CHECKING:
    from modules.rag.retriever.document_reranker import DocumentReranker
    from modules.rag.retriever.document_retriever import DocumentRetriever

logger = logging.getLogger(__name__)

_MAX_IMAGE_BYTES = 10 * 1024 * 1024  # 10 MB safety cap for inline VLM base64
_PRIVATE_DNS_SUFFIXES: tuple[str, ...] = (
    ".localhost",
    ".local",
    ".localdomain",
    ".internal",
    ".lan",
    ".home",
    ".arpa",
    ".corp",
    ".intranet",
    ".svc",
    ".cluster.local",
)
_VLM_SYSTEM_INSTRUCTION = (
    "Inspect the provided image and answer the question strictly from what is "
    "visibly present. Be concise and factual. Never guess or fabricate unreadable "
    "text, numbers, or labels."
)


def is_private_or_local_url(endpoint_url: str | None) -> bool:
    """Return True when ``endpoint_url`` targets loopback, private/RFC1918 IPs,
    single-label container hostnames, or internal DNS suffixes.

    ``None`` or blank returns False (e.g., native public AWS S3).
    """
    cleaned = (endpoint_url or "").strip()
    if not cleaned:
        return False

    parsed = urlparse(cleaned if "://" in cleaned else f"http://{cleaned}")
    host = (parsed.hostname or "").strip().lower().rstrip(".")
    if not host:
        return True

    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        pass
    else:
        if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
            return not ip.ipv4_mapped.is_global
        return not ip.is_global

    if "." not in host:
        return True

    return any(host.endswith(suffix) for suffix in _PRIVATE_DNS_SUFFIXES)


def should_inline_vlm_image() -> bool:
    """Resolve whether VLM images should be sent as inline base64 or presigned URLs.

    - ``"base64"``: always inline.
    - ``"presigned_url"``: always send presigned URLs.
    - ``"auto"``: inline when the external S3 endpoint (``S3_PUBLIC_ENDPOINT_URL``
      or ``S3_ENDPOINT_URL``) is private/loopback/RFC1918/internal DNS while the
      VLM endpoint (``resolved_vlm_provider_url``) is publicly hosted; otherwise
      send presigned URLs.
    """
    mode = settings.VLM_IMAGE_DELIVERY
    if mode == "base64":
        return True
    if mode == "presigned_url":
        return False

    external_s3_url = settings.resolved_s3_public_endpoint_url
    vlm_url = settings.resolved_vlm_provider_url
    return is_private_or_local_url(external_s3_url) and not is_private_or_local_url(
        vlm_url
    )


def _serialize_cell(value: Any) -> Any:
    """Convert non-JSON-native DuckDB cell values into JSON-safe primitives."""
    if isinstance(value, Decimal):
        return float(value)
    if isinstance(value, (datetime, date, time)):
        return value.isoformat()
    if isinstance(value, UUID):
        return str(value)
    if isinstance(value, (bytes, bytearray, memoryview)):
        return bytes(value).decode("utf-8", errors="replace")
    return value


def _parse_qdrant_record(point: Any) -> RetrievedChunk:
    """Convert a Qdrant Record / ScoredPoint into a RetrievedChunk."""
    payload: dict[str, Any] = point.payload or {}

    content = payload.get("content")
    if not content and isinstance(payload.get("_node_content"), str):
        try:
            content = json.loads(payload["_node_content"]).get("text")
        except json.JSONDecodeError:
            content = None
    content = content or payload.get("embed_text") or ""

    raw_asset = payload.get("asset_metadata")
    asset = (
        AssetMetadata.model_validate(raw_asset)
        if isinstance(raw_asset, dict)
        else None
    )

    return RetrievedChunk(
        chunk_id=UUID(str(point.id)),
        document_id=UUID(str(payload["document_id"])) if payload.get("document_id") else None,
        score=float(getattr(point, "score", 0.0) or 0.0),
        chunk_type=payload.get("chunk_type", "text"),
        content=content,
        embed_text=payload.get("embed_text"),
        source=payload.get("source"),
        page=payload.get("page"),
        path=payload.get("path"),
        parent_id=UUID(str(payload["parent_id"])) if payload.get("parent_id") else None,
        prev_id=UUID(str(payload["prev_id"])) if payload.get("prev_id") else None,
        next_id=UUID(str(payload["next_id"])) if payload.get("next_id") else None,
        asset_metadata=asset,
    )


def _turn_redis_key(thread_id: str, turn_id: str) -> str:
    return f"thread:{thread_id}:turn:{turn_id}"


class SingleStepRepository:
    """Database, vector store, and cache access layer for precision read-only tools."""

    def __init__(
        self,
        duckdb_cursor: duckdb.DuckDBPyConnection | None = None,
        qdrant: AsyncQdrantClient | None = None,
        redis: AsyncRedis | None = None,
        db_session: AsyncSession | None = None,
        retriever: "DocumentRetriever | None" = None,
        reranker: "DocumentReranker | None" = None,
        s3_service: S3StorageService | None = None,
        vlm_client: AsyncOpenAI | None = None,
        collection_name: str | None = None,
    ):
        self._duckdb_cursor = duckdb_cursor
        self._qdrant = qdrant
        self._redis = redis
        self._db_session = db_session
        self._retriever = retriever
        self._reranker = reranker
        self._s3_service = s3_service
        self._vlm_client = vlm_client
        self._collection_name = collection_name or (
            getattr(retriever, "collection_name", None) if retriever else None
        )

    @property
    def collection_name(self) -> str | None:
        """Configured fallback Qdrant collection name, if any."""
        return self._collection_name

    def _resolve_collection_name(self, collection_name: str | None) -> str:
        raw = collection_name if collection_name is not None else self._collection_name
        coll = raw.strip() if isinstance(raw, str) else ""
        if not coll:
            raise RuntimeError(
                "No Qdrant collection name configured. Pass collection_name or "
                "configure the repository with one."
            )
        return coll

    # ------------------------------------------------------------------
    # DuckDB
    # ------------------------------------------------------------------

    def execute_duckdb_query(
        self,
        sql: str,
    ) -> tuple[list[str], list[dict[str, Any]]]:
        """Execute a validated read-only SQL query on the scoped DuckDB cursor."""
        if self._duckdb_cursor is None:
            raise RuntimeError("DuckDB cursor was not provided to SingleStepRepository.")

        relation = self._duckdb_cursor.execute(sql)
        description = relation.description or []
        columns = [col[0] for col in description]
        raw_rows = relation.fetchall()
        rows = [
            {col: _serialize_cell(val) for col, val in zip(columns, row)}
            for row in raw_rows
        ]
        return columns, rows

    # ------------------------------------------------------------------
    # Qdrant / Retrieval / Asset Hydration
    # ------------------------------------------------------------------

    async def get_qdrant_chunks_by_ids(
        self,
        chunk_ids: list[UUID],
        user_id: UUID | None = None,
        collection_name: str | None = None,
    ) -> list[RetrievedChunk]:
        """Batch-fetch chunks from Qdrant by point ID while preserving requested order.

        User isolation is enforced primarily via the per-user ``collection_name``.
        When ``user_id`` is also provided, any record whose payload carries a
        conflicting ``user_id`` is rejected as defense-in-depth.
        """
        if not chunk_ids:
            return []
        if self._qdrant is None:
            raise RuntimeError("Qdrant client was not provided to SingleStepRepository.")
        coll = self._resolve_collection_name(collection_name)

        if not await self._qdrant.collection_exists(coll):
            logger.warning("Qdrant collection '%s' does not exist.", coll)
            return []

        records = await self._qdrant.retrieve(
            collection_name=coll,
            ids=[str(cid) for cid in chunk_ids],
            with_payload=True,
            with_vectors=False,
        )
        by_id: dict[UUID, RetrievedChunk] = {}
        expected_uid = str(user_id) if user_id is not None else None
        for rec in records:
            payload = rec.payload or {}
            rec_uid = payload.get("user_id")
            if (
                expected_uid is not None
                and rec_uid is not None
                and str(rec_uid) != expected_uid
            ):
                logger.warning(
                    "Skipping chunk '%s' from collection '%s' due to user_id mismatch.",
                    rec.id,
                    coll,
                )
                continue
            chunk = _parse_qdrant_record(rec)
            by_id[chunk.chunk_id] = chunk

        return [by_id[cid] for cid in chunk_ids if cid in by_id]

    async def hybrid_search_chunks(
        self,
        query: str,
        top_k: int,
        document_ids: list[UUID] | None = None,
        chunk_types: list[str] | None = None,
        collection_name: str | None = None,
    ) -> list[RetrievedChunk]:
        """Run Hybrid Search (dense + BM25 + RRF) with oversampling for deduplication.

        ``collection_name`` is derived from ``user_id`` at the service layer
        (per-user collection isolation). The repository does not generate
        user_id or collection_name internally.
        """
        if self._retriever is None:
            raise RuntimeError("DocumentRetriever was not provided to SingleStepRepository.")
        coll = self._resolve_collection_name(collection_name)

        candidate_limit = max(top_k * 3, 15)
        return await self._retriever.retrieve(
            query=query,
            top_k=candidate_limit,
            prefetch_limit=candidate_limit,
            document_ids=document_ids,
            chunk_types=chunk_types,
            collection_name=coll,
        )

    async def rerank_chunks(
        self,
        query: str,
        chunks: list[RetrievedChunk],
        max_k: int,
    ) -> list[RetrievedChunk]:
        """Rerank candidate chunks using the calibrated DocumentReranker."""
        if not chunks:
            return []
        if self._reranker is None:
            return chunks[:max_k]

        return await self._reranker.rerank(
            query=query,
            documents=chunks,
            max_k=max_k,
        )

    async def hydrate_chunks(
        self,
        chunks: list[RetrievedChunk],
    ) -> list[RetrievedChunk]:
        """Attach presigned S3 image URLs and Postgres DuckDB tabular schemas."""
        if not chunks:
            return []

        retriever_repo = (
            RetrieverRepository(db=self._db_session)
            if self._db_session is not None
            else None
        )
        hydrator = AssetHydrator(
            retriever_repo=retriever_repo,
            s3=self._s3_service,
        )
        return await hydrator.hydrate(chunks)

    # ------------------------------------------------------------------
    # Redis Turn Memory
    # ------------------------------------------------------------------

    async def get_turns_from_redis(
        self,
        thread_id: str,
        turn_ids: list[str],
    ) -> dict[str, TurnDetail]:
        """Batch-fetch thread-scoped previous turns from Async Redis."""
        if not turn_ids:
            return {}
        if self._redis is None:
            raise RuntimeError("Redis client was not provided to SingleStepRepository.")

        keys = [_turn_redis_key(thread_id, tid) for tid in turn_ids]
        raw_values = await self._redis.mget(keys)

        found: dict[str, TurnDetail] = {}
        for tid, raw in zip(turn_ids, raw_values):
            if raw is None:
                continue
            try:
                data = json.loads(raw) if isinstance(raw, (str, bytes, bytearray)) else raw
                if isinstance(data, dict):
                    data.setdefault("turn_id", tid)
                    found[tid] = TurnDetail.model_validate(data)
            except Exception as exc:
                logger.warning(
                    "Skipping malformed Redis turn payload for thread='%s', turn='%s' (%s: %s).",
                    thread_id,
                    tid,
                    type(exc).__name__,
                    exc,
                )
        return found

    # ------------------------------------------------------------------
    # S3 Image Resolution & VLM Analysis
    # ------------------------------------------------------------------

    async def resolve_image_for_vlm(self, object_key: str) -> str:
        """Return an image URL or inline base64 data URI reachable by the VLM provider."""
        if self._s3_service is None:
            raise RuntimeError("S3StorageService was not provided to SingleStepRepository.")

        if should_inline_vlm_image():
            raw_bytes, content_type = await self._s3_service.download_bytes(object_key)
            if not raw_bytes:
                raise ValueError(f"Image asset '{object_key}' is empty.")
            if len(raw_bytes) > _MAX_IMAGE_BYTES:
                raise ValueError(
                    f"Image asset '{object_key}' exceeds maximum size of {_MAX_IMAGE_BYTES} bytes."
                )
            guessed_mime, _ = mimetypes.guess_type(object_key)
            mime = (
                content_type
                if content_type and content_type.startswith("image/")
                else (guessed_mime if guessed_mime and guessed_mime.startswith("image/") else "image/png")
            )
            b64 = base64.b64encode(raw_bytes).decode("ascii")
            return f"data:{mime};base64,{b64}"

        return await self._s3_service.generate_download_url(
            object_key=object_key,
            expires_in=min(settings.EXPIRES_IN, 300),
        )

    @retry(
        retry=retry_if_exception_type(
            (
                APIConnectionError,
                APITimeoutError,
                RateLimitError,
                InternalServerError,
            )
        ),
        wait=wait_random_exponential(min=1, max=15),
        stop=stop_after_attempt(3),
        reraise=True,
    )
    async def analyze_image_with_vlm(
        self,
        image_url: str,
        question: str,
        model_name: str | None = None,
    ) -> str:
        """Send an image URL or data URI to the configured VLM for focused inspection."""
        if self._vlm_client is None:
            raise RuntimeError("VLM AsyncOpenAI client was not provided to SingleStepRepository.")

        resolved_model = model_name if model_name is not None else settings.VLM_MODEL_NAME
        response = await self._vlm_client.chat.completions.create(
            model=resolved_model,
            temperature=0.0,
            max_tokens=500,
            timeout=30.0,
            messages=[
                {"role": "system", "content": _VLM_SYSTEM_INSTRUCTION},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": question},
                        {"type": "image_url", "image_url": {"url": image_url}},
                    ],
                },
            ],
        )
        content = (response.choices[0].message.content or "").strip()
        return content or "No readable visual details could be extracted from the image."
