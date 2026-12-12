import asyncio
import logging
from typing import TYPE_CHECKING
from uuid import UUID

import duckdb
from fastmcp.dependencies import Depends, Shared
from openai import AsyncOpenAI
from qdrant_client import AsyncQdrantClient
from redis.asyncio import Redis as AsyncRedis
from sqlalchemy.ext.asyncio import AsyncSession

from core.settings import settings
from database.s3_service import S3StorageService
from modules.mcp_server.dependencies import (
    get_document_reranker,
    get_document_retriever,
    get_duckdb_conn,
    get_memory_guardrail,
    get_optional_db_session,
    get_qdrant_client,
    get_redis_client,
    get_retrieval_guardrail,
    get_s3_service,
    get_sql_guardrail,
    get_tool_request_scope,
    get_vision_guardrail,
    get_vlm_client,
)
from modules.mcp_server.exceptions import GuardrailError
from modules.mcp_server.router.single_step.memory_guardrail import MemoryGuardrail
from modules.mcp_server.router.single_step.repository import SingleStepRepository
from modules.mcp_server.router.single_step.retrieval_guardrail import RetrievalGuardrail
from modules.mcp_server.router.single_step.schema import (
    DuckDBQueryResponse,
    ExpandContextResponse,
    InspectImageResponse,
    InspectPrevTurnsResponse,
    SearchChunksResponse,
)
from modules.mcp_server.router.single_step.sql_guardrail import DuckDBSQLGuardrail
from modules.mcp_server.router.single_step.vision_guardrail import VisionGuardrail
from modules.mcp_server.schema import ToolRequestScope

logger = logging.getLogger(__name__)


if TYPE_CHECKING:
    from modules.rag.retriever.document_reranker import DocumentReranker
    from modules.rag.retriever.document_retriever import DocumentRetriever


class SingleStepService:
    """Business logic and guardrail enforcement layer for precision read-only tools."""

    def __init__(
        self,
        repo: SingleStepRepository,
        sql_guardrail: DuckDBSQLGuardrail | None = None,
        retrieval_guardrail: RetrievalGuardrail | None = None,
        memory_guardrail: MemoryGuardrail | None = None,
        vision_guardrail: VisionGuardrail | None = None,
        scope: ToolRequestScope | None = None,
    ):
        self._repo = repo
        self._sql_guardrail = sql_guardrail
        self._retrieval_guardrail = retrieval_guardrail
        self._memory_guardrail = memory_guardrail
        self._vision_guardrail = vision_guardrail
        self._scope = scope

    def _collection_name_for_scope(self) -> str:
        """Resolve the Qdrant collection name for the active request scope.

        Uses the user's physically isolated collection ``{prefix}_user_{user_id}``
        when ``scope.user_id`` is present. Falls back to an explicitly configured
        repository collection only when no ``user_id`` is in scope; otherwise fails
        closed with ``GuardrailError``.
        """
        if self._scope and self._scope.user_id is not None:
            return settings.user_collection_name(self._scope.user_id)
        if self._repo.collection_name:
            return self._repo.collection_name
        raise GuardrailError(
            "No active user_id in request scope to resolve an isolated Qdrant collection."
        )

    # ------------------------------------------------------------------
    # Tool 1: run_duckdb_sql
    # ------------------------------------------------------------------
    async def run_duckdb_sql(self, sql: str) -> DuckDBQueryResponse:
        """Validate read-only SQL via SQLGlot AST, execute in a worker thread, and return rows."""
        guardrail = self._sql_guardrail or DuckDBSQLGuardrail()
        validation = guardrail.check_sql(sql)
        if not validation.allowed or not validation.normalized_sql:
            raise GuardrailError(validation.notice)

        safe_sql = validation.normalized_sql

        try:
            columns, rows = await asyncio.to_thread(
                self._repo.execute_duckdb_query, safe_sql
            )
        except duckdb.Error as exc:
            logger.warning(
                "DuckDB SQL execution failed (%s: %s).",
                type(exc).__name__,
                exc,
            )
            raise ValueError(f"DuckDB query failed: {exc}") from exc

        return DuckDBQueryResponse(
            columns=columns,
            rows=rows,
            row_count=len(rows),
            truncated=len(rows) >= guardrail.max_rows,
            executed_sql=safe_sql,
        )

    # ------------------------------------------------------------------
    # Tool 2: expand_chunk_context
    # ------------------------------------------------------------------
    async def expand_chunk_context(
        self,
        chunk_id: UUID | str,
        include_prev: bool = True,
        include_next: bool = True,
        include_parent: bool = False,
    ) -> ExpandContextResponse:
        """Fetch and hydrate neighboring/parent chunks around an anchor chunk ID."""
        guardrail = self._retrieval_guardrail or RetrievalGuardrail()
        params = guardrail.validate_neighbor_expansion(
            chunk_id=chunk_id,
            include_prev=include_prev,
            include_next=include_next,
            include_parent=include_parent,
            scope=self._scope,
        )

        coll = self._collection_name_for_scope()
        anchors = await self._repo.get_qdrant_chunks_by_ids(
            [params.chunk_id],
            user_id=self._scope.user_id if self._scope else None,
            collection_name=coll,
        )
        if not anchors:
            return ExpandContextResponse(
                anchor_chunk_id=params.chunk_id,
                chunks=[],
                count=0,
            )

        anchor = anchors[0]
        if params.document_ids and anchor.document_id not in params.document_ids:
            raise GuardrailError(
                "Requested chunk_id is outside the allowed document scope."
            )

        neighbor_ids: list[UUID] = []
        candidates = [
            anchor.parent_id if params.include_parent else None,
            anchor.prev_id if params.include_prev else None,
            anchor.next_id if params.include_next else None,
        ]
        for nid in candidates:
            if nid is not None and nid != params.chunk_id and nid not in neighbor_ids:
                neighbor_ids.append(nid)

        if not neighbor_ids:
            return ExpandContextResponse(
                anchor_chunk_id=params.chunk_id,
                chunks=[],
                count=0,
            )

        neighbors = await self._repo.get_qdrant_chunks_by_ids(
            neighbor_ids,
            user_id=self._scope.user_id if self._scope else None,
            collection_name=coll,
        )
        if params.document_ids:
            allowed_docs = set(params.document_ids)
            neighbors = [c for c in neighbors if c.document_id in allowed_docs]

        hydrated = await self._repo.hydrate_chunks(neighbors)
        if self._scope is not None:
            self._scope.register_chunks(hydrated)

        return ExpandContextResponse(
            anchor_chunk_id=params.chunk_id,
            chunks=hydrated,
            count=len(hydrated),
        )

    # ------------------------------------------------------------------
    # Tool 3: search_document_chunks
    # ------------------------------------------------------------------
    async def search_document_chunks(
        self,
        rewritten_query: str,
        chunk_types: list[str] | None = None,
        top_k: int = 5,
    ) -> SearchChunksResponse:
        """Run a fresh hybrid search + rerank + hydration pass, deduplicating seen chunks."""
        guardrail = self._retrieval_guardrail or RetrievalGuardrail()
        params = guardrail.validate_search(
            rewritten_query=rewritten_query,
            chunk_types=chunk_types,
            top_k=top_k,
            scope=self._scope,
        )

        coll = self._collection_name_for_scope()
        candidates = await self._repo.hybrid_search_chunks(
            query=params.query,
            top_k=params.top_k,
            document_ids=params.document_ids,
            chunk_types=params.chunk_types,
            collection_name=coll,
        )

        fresh = [c for c in candidates if c.chunk_id not in params.exclude_chunk_ids]
        if not fresh:
            return SearchChunksResponse(query=params.query, chunks=[], count=0)

        reranked = await self._repo.rerank_chunks(
            query=params.query,
            chunks=fresh,
            max_k=params.top_k,
        )
        hydrated = await self._repo.hydrate_chunks(reranked)
        if self._scope is not None:
            self._scope.register_chunks(hydrated)

        return SearchChunksResponse(
            query=params.query,
            chunks=hydrated,
            count=len(hydrated),
        )

    # ------------------------------------------------------------------
    # Tool 4: inspect_prev_turns
    # ------------------------------------------------------------------
    async def inspect_prev_turns(
        self,
        turn_ids: list[str],
        thread_id: str | None = None,
    ) -> InspectPrevTurnsResponse:
        """Fetch stored details for specific previous turn IDs within the active thread."""
        guardrail = self._memory_guardrail or MemoryGuardrail()
        validated = guardrail.validate(
            turn_ids=turn_ids,
            thread_id=thread_id,
            scope=self._scope,
        )

        found_by_id = await self._repo.get_turns_from_redis(
            thread_id=validated.thread_id,
            turn_ids=validated.turn_ids,
        )

        turns = [found_by_id[tid] for tid in validated.turn_ids if tid in found_by_id]
        missing = [tid for tid in validated.turn_ids if tid not in found_by_id]

        return InspectPrevTurnsResponse(
            thread_id=validated.thread_id,
            turns=turns,
            missing_turn_ids=missing,
        )

    # ------------------------------------------------------------------
    # Tool 5: inspect_image
    # ------------------------------------------------------------------

    async def inspect_image(
        self,
        asset_key: str,
        question: str,
    ) -> InspectImageResponse:
        """Validate image asset scope, fetch/sign from S3, and inspect with the VLM."""
        guardrail = self._vision_guardrail or VisionGuardrail()
        params = guardrail.validate(
            asset_key=asset_key,
            question=question,
            scope=self._scope,
        )

        image_source = await self._repo.resolve_image_for_vlm(params.object_key)
        model_name = settings.VLM_MODEL_NAME
        analysis = await self._repo.analyze_image_with_vlm(
            image_url=image_source,
            question=params.question,
            model_name=model_name,
        )

        return InspectImageResponse(
            asset_key=params.asset_key,
            question=params.question,
            analysis=analysis,
            model_name=model_name,
        )


# ===========================================================================================
# PER-TOOL FASTMCP DI FACTORIES (inject only the exact resources each tool needs)
# ===========================================================================================
def get_duckdb_service(
    duckdb_cursor: duckdb.DuckDBPyConnection = Depends(get_duckdb_conn),
    sql_guardrail: DuckDBSQLGuardrail = Shared(get_sql_guardrail),
) -> SingleStepService:
    """DI provider wiring SingleStepService for DuckDB SQL queries."""
    repo = SingleStepRepository(duckdb_cursor=duckdb_cursor)
    return SingleStepService(repo=repo, sql_guardrail=sql_guardrail)


def get_expand_context_service(
    qdrant: AsyncQdrantClient = Depends(get_qdrant_client),
    db_session: AsyncSession | None = Depends(get_optional_db_session),
    s3_service: S3StorageService = Shared(get_s3_service),
    retrieval_guardrail: RetrievalGuardrail = Shared(get_retrieval_guardrail),
    scope: ToolRequestScope | None = Depends(get_tool_request_scope),
) -> SingleStepService:
    """DI provider wiring SingleStepService for Qdrant neighbor chunk expansion."""
    repo = SingleStepRepository(
        qdrant=qdrant,
        db_session=db_session,
        s3_service=s3_service,
    )
    return SingleStepService(
        repo=repo,
        retrieval_guardrail=retrieval_guardrail,
        scope=scope,
    )


def get_search_chunks_service(
    retriever: "DocumentRetriever" = Shared(get_document_retriever),
    reranker: "DocumentReranker" = Shared(get_document_reranker),
    db_session: AsyncSession | None = Depends(get_optional_db_session),
    s3_service: S3StorageService = Shared(get_s3_service),
    retrieval_guardrail: RetrievalGuardrail = Shared(get_retrieval_guardrail),
    scope: ToolRequestScope | None = Depends(get_tool_request_scope),
) -> SingleStepService:
    """DI provider wiring SingleStepService for hybrid semantic chunk re-retrieval."""
    repo = SingleStepRepository(
        db_session=db_session,
        retriever=retriever,
        reranker=reranker,
        s3_service=s3_service,
    )
    return SingleStepService(
        repo=repo,
        retrieval_guardrail=retrieval_guardrail,
        scope=scope,
    )


def get_memory_service(
    redis: AsyncRedis = Depends(get_redis_client),
    memory_guardrail: MemoryGuardrail = Shared(get_memory_guardrail),
    scope: ToolRequestScope | None = Depends(get_tool_request_scope),
) -> SingleStepService:
    """DI provider wiring SingleStepService for thread-isolated turn inspection."""
    repo = SingleStepRepository(redis=redis)
    return SingleStepService(
        repo=repo,
        memory_guardrail=memory_guardrail,
        scope=scope,
    )


def get_vision_service(
    s3_service: S3StorageService = Shared(get_s3_service),
    vlm_client: AsyncOpenAI = Shared(get_vlm_client),
    vision_guardrail: VisionGuardrail = Shared(get_vision_guardrail),
    scope: ToolRequestScope | None = Depends(get_tool_request_scope),
) -> SingleStepService:
    """DI provider wiring SingleStepService for VLM inspection of S3 image assets."""
    repo = SingleStepRepository(s3_service=s3_service, vlm_client=vlm_client)
    return SingleStepService(
        repo=repo,
        vision_guardrail=vision_guardrail,
        scope=scope,
    )
