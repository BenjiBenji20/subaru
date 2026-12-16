import asyncio
from collections.abc import AsyncIterator
import json
import re
import time
from typing import Any, Literal, TypedDict
from uuid import UUID

from fastmcp import Client
from langchain_core.runnables import RunnableConfig
from langgraph.config import get_stream_writer
from langgraph.graph import END, START, StateGraph
from loguru import logger
from openai import (
    APIConnectionError,
    APITimeoutError,
    AsyncOpenAI,
    BadRequestError,
    InternalServerError,
    RateLimitError,
)
from pydantic import BaseModel, ConfigDict, Field
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_random_exponential,
)

from clients.openai_client import get_llm_client
from core.settings import settings
from modules.mcp_server.context import tool_request_scope
from modules.mcp_server.schema import ToolRequestScope
from modules.mcp_server.tool_retrieval.retriever import (
    AdaptiveToolRetriever,
    build_authorized_catalog,
    select_route_tools,
)
from modules.mcp_server.tool_retrieval.schema import ToolCatalogItem
from modules.rag.retriever.asset_hydrator import AssetHydrator
from modules.rag.retriever.document_reranker import DocumentReranker
from modules.rag.retriever.document_retriever import DocumentRetriever
from modules.rag.retriever.schema import RetrievedChunk
from modules.router.personal_chat.schema import (
    MultiStepRequest,
    MultiStepResponse,
    MultiStepStepLog,
    RouterStreamEvent,
    SingleStepRequest,
    ToolCallTrace,
)
from modules.router.personal_chat.single_step import (
    SingleStepRouter,
    _NO_EVIDENCE_FALLBACK_ANSWER,
    _ZERO_CHUNK_HONESTY_ADDENDUM,
    _chunks_to_citations,
    _serialize_tool_result,
)
from shares.route_enums import PipelineRoute

_MULTI_STEP_TAG = "multi_step"
_JSON_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)

_SUBQUERY_SYSTEM_PROMPT = (
    "Decompose the user's complex office query into 1 to 3 concise, non-overlapping "
    "search sub-queries for hybrid document retrieval (dense + BM25). "
    "Preserve exact years, policy names, departments, numbers, and document titles. "
    "If the query is already focused on a single comparison target, return 1-2 queries."
)

_MULTI_STEP_DIRECTIVE = (
    "You are an analytical office AI assistant executing on the `multi_step` route.\n"
    "Rules:\n"
    "- Synthesize and compare evidence carefully across multiple chunks, revisions, tables, "
    "and conversation memory.\n"
    "- Cite retrieved chunks inline with bracket numbers like [1], [2].\n"
    "- Execute tools sequentially when additional verification is needed: use `search_document_chunks` "
    "for missing angles, `expand_chunk_context` for full paragraphs, `run_duckdb_sql` for exact table "
    "aggregations, `inspect_image` for figure details, and `inspect_prev_turns` (by UUID or 'Turn #N:') "
    "for exact past conversation wording.\n"
    "Use the best tool to get the best outcome to complete the tasks.\n"
    "- Explicitly call out discrepancies, missing revisions, or gaps instead of fabricating facts."
)


class _SubQueryPlanWire(BaseModel):
    """Strict OpenAI json_schema wire model for query decomposition."""

    model_config = ConfigDict(extra="forbid")

    sub_queries: list[str] = Field(
        description="1 to 3 concise search queries covering distinct facets of the user question."
    )


class MultiStepState(TypedDict, total=False):
    """Typed LangGraph state flowing through the sequential Multi-Step pipeline."""

    request: MultiStepRequest
    route_start: float
    sub_queries: list[str]
    chunks: list[RetrievedChunk]
    selected_openai_tools: list[dict[str, Any]]
    messages: list[dict[str, Any]]
    pending_tool_calls: list[dict[str, Any]]
    steps_used: int
    step_logs: list[MultiStepStepLog]
    tool_traces: list[ToolCallTrace]
    answer_parts: list[str]
    response: MultiStepResponse


class MultiStepRouter:
    """LangGraph-orchestrated sequential multi-step RAG + extended MCP tools router.

    Compiled 5-node StateGraph topology:
        START -> plan_subqueries -> retrieve_all -> step_generate
                                                      ├── [pending_tool_calls] -> execute_tools -> step_generate
                                                      └── [done / max_steps]   -> finalize      -> END
    """

    def __init__(
        self,
        *,
        client: AsyncOpenAI | None = None,
        retriever: DocumentRetriever | None = None,
        reranker: DocumentReranker | None = None,
        hydrator: AssetHydrator | None = None,
        mcp_server: Any | None = None,
        tool_retriever: AdaptiveToolRetriever | None = None,
        model_name: str | None = None,
        temperature: float = 0.2,
        max_tokens: int = 1800,
        timeout: float = 60.0,
        retrieve_top_k_per_query: int = 10,
        rerank_max_k: int = 12,
        rerank_token_budget: int = 5000,
        max_sub_queries: int = 3,
    ) -> None:
        self.client = client if client is not None else get_llm_client()
        self._retriever = retriever
        self._reranker = reranker
        self._hydrator = hydrator
        self._mcp_server = mcp_server
        self._tool_retriever = tool_retriever
        self.model_name = (
            model_name if model_name is not None else settings.MAIN_LLM_MODEL_NAME
        )
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout = timeout
        self.retrieve_top_k_per_query = retrieve_top_k_per_query
        self.rerank_max_k = rerank_max_k
        self.rerank_token_budget = rerank_token_budget
        self.max_sub_queries = max(1, min(3, max_sub_queries))
        self.graph = self._build_graph()

    def _get_retriever(self) -> DocumentRetriever:
        if self._retriever is None:
            self._retriever = DocumentRetriever()
        return self._retriever

    def _get_reranker(self) -> DocumentReranker:
        if self._reranker is None:
            self._reranker = DocumentReranker()
        return self._reranker

    def _get_hydrator(self) -> AssetHydrator:
        if self._hydrator is None:
            self._hydrator = AssetHydrator()
        return self._hydrator

    def _get_mcp_server(self) -> Any:
        if self._mcp_server is None:
            from modules.mcp_server.server import rag_mcp

            self._mcp_server = rag_mcp
        return self._mcp_server

    def _get_tool_retriever(self) -> AdaptiveToolRetriever:
        if self._tool_retriever is None:
            self._tool_retriever = AdaptiveToolRetriever()
        return self._tool_retriever

    @retry(
        retry=retry_if_exception_type(
            (
                APIConnectionError,
                APITimeoutError,
                RateLimitError,
                InternalServerError,
            )
        ),
        wait=wait_random_exponential(min=0.5, max=6),
        stop=stop_after_attempt(3),
        reraise=True,
    )
    async def _plan_subqueries_llm(self, query: str) -> list[str]:
        messages = [
            {"role": "system", "content": _SUBQUERY_SYSTEM_PROMPT},
            {"role": "user", "content": query},
        ]
        try:
            parsed_completion = await self.client.chat.completions.parse(
                model=self.model_name,
                temperature=0.0,
                max_tokens=180,
                timeout=12.0,
                messages=messages,
                response_format=_SubQueryPlanWire,
            )
            parsed = parsed_completion.choices[0].message.parsed
            if parsed is not None:
                return list(parsed.sub_queries)
            raw = parsed_completion.choices[0].message.content or ""
            return self._parse_subqueries_json(raw)
        except BadRequestError:
            fallback_prompt = (
                f"{_SUBQUERY_SYSTEM_PROMPT}\n"
                'Return ONLY JSON: {"sub_queries": ["..."]}.'
            )
            completion = await self.client.chat.completions.create(
                model=self.model_name,
                temperature=0.0,
                max_tokens=180,
                timeout=12.0,
                messages=[
                    {"role": "system", "content": fallback_prompt},
                    {"role": "user", "content": query},
                ],
                response_format={"type": "json_object"},
            )
            raw = completion.choices[0].message.content or ""
            return self._parse_subqueries_json(raw)

    @staticmethod
    def _parse_subqueries_json(raw: str) -> list[str]:
        cleaned = _JSON_FENCE_RE.sub("", (raw or "").strip()).strip()
        if not cleaned:
            return []
        data = json.loads(cleaned)
        validated = _SubQueryPlanWire.model_validate(data)
        return list(validated.sub_queries)

    @retry(
        retry=retry_if_exception_type(
            (
                APIConnectionError,
                APITimeoutError,
                RateLimitError,
                InternalServerError,
            )
        ),
        wait=wait_random_exponential(min=0.5, max=8),
        stop=stop_after_attempt(3),
        reraise=True,
    )
    async def _create_stream(
        self,
        *,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
    ) -> Any:
        kwargs: dict[str, Any] = {
            "model": self.model_name,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "timeout": self.timeout,
            "stream": True,
            "messages": messages,
        }
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"
        return await self.client.chat.completions.create(**kwargs)

    async def _retrieve_across_subqueries(
        self,
        request: MultiStepRequest,
        sub_queries: list[str],
    ) -> list[RetrievedChunk]:
        if request.user_id is None or not sub_queries:
            return []

        collection_name = settings.user_collection_name(request.user_id)
        retriever = self._get_retriever()
        sem = asyncio.Semaphore(3)

        async def _run_one(q: str) -> list[RetrievedChunk]:
            async with sem:
                return await retriever.retrieve(
                    query=q,
                    top_k=self.retrieve_top_k_per_query,
                    document_ids=request.document_ids,
                    collection_name=collection_name,
                )

        batches = await asyncio.gather(
            *(_run_one(q) for q in sub_queries),
            return_exceptions=True,
        )

        # Deduplicate across sub-queries keeping the highest initial score per chunk_id
        best_by_id: dict[UUID, RetrievedChunk] = {}
        for batch in batches:
            if isinstance(batch, Exception):
                logger.warning(
                    "Sub-query retrieval failed (%s: %s).",
                    type(batch).__name__,
                    batch,
                )
                continue
            for chunk in batch:
                existing = best_by_id.get(chunk.chunk_id)
                if existing is None or (chunk.score or 0.0) > (existing.score or 0.0):
                    best_by_id[chunk.chunk_id] = chunk

        merged = sorted(
            best_by_id.values(),
            key=lambda c: c.score or 0.0,
            reverse=True,
        )
        if not merged:
            return []

        reranked = await self._get_reranker().rerank(
            query=request.query,
            documents=merged,
            max_k=self.rerank_max_k,
            token_budget=self.rerank_token_budget,
        )
        if not reranked:
            return []

        return await self._get_hydrator().hydrate(reranked)

    def _build_system_prompt(
        self,
        request: MultiStepRequest,
        chunks: list[RetrievedChunk],
        sub_queries: list[str],
    ) -> str:
        sections: list[str] = [_MULTI_STEP_DIRECTIVE]

        if not chunks:
            sections.append(_ZERO_CHUNK_HONESTY_ADDENDUM)

        custom = (request.custom_instructions or "").strip()
        if custom:
            sections.append(f"### Custom Instructions\n{custom}")

        if len(sub_queries) > 1:
            bullets = "\n".join(f"- {q}" for q in sub_queries)
            sections.append(f"### Decomposed Investigation Angles\n{bullets}")

        # Reuse SingleStepRouter's memory & chunk formatters directly (zero duplication)
        proxy_req = SingleStepRequest(
            query=request.query,
            memory_context=request.memory_context,
        )
        memory_block = SingleStepRouter._format_memory_section(proxy_req)
        if memory_block:
            sections.append(f"## Conversation Memory\n{memory_block}")

        chunks_block = SingleStepRouter._format_chunks_section(chunks)
        if chunks_block:
            sections.append(chunks_block)

        return "\n\n".join(sections)

    def _build_graph(self) -> Any:
        router = self

        async def plan_subqueries(state: MultiStepState) -> dict[str, Any]:
            writer = get_stream_writer()
            req = state["request"]
            step_logs: list[MultiStepStepLog] = []

            if req.chunks or req.user_id is None:
                return {
                    "sub_queries": [req.query],
                    "step_logs": step_logs,
                }

            plan_start = time.perf_counter()
            writer(
                RouterStreamEvent(
                    event="step_started",
                    route=PipelineRoute.MULTI_STEP,
                    data={"step": "plan_subqueries"},
                )
            )
            try:
                raw_queries = await router._plan_subqueries_llm(req.query)
                cleaned = list(
                    dict.fromkeys(
                        q.strip() for q in raw_queries if isinstance(q, str) and q.strip()
                    )
                )[: router.max_sub_queries]
                sub_queries = cleaned or [req.query]
                latency = (time.perf_counter() - plan_start) * 1000
                step_logs.append(
                    MultiStepStepLog(
                        step_number=1,
                        step_type="plan_subqueries",
                        detail=f"Planned {len(sub_queries)} search sub-queries.",
                        success=True,
                        latency_ms=latency,
                    )
                )
                writer(
                    RouterStreamEvent(
                        event="step_completed",
                        route=PipelineRoute.MULTI_STEP,
                        data={
                            "step": "plan_subqueries",
                            "sub_queries": sub_queries,
                            "latency_ms": latency,
                        },
                    )
                )
            except Exception as exc:
                latency = (time.perf_counter() - plan_start) * 1000
                logger.warning(
                    "Multi-step subquery planning failed (%s: %s); falling back to raw query.",
                    type(exc).__name__,
                    exc,
                )
                sub_queries = [req.query]
                step_logs.append(
                    MultiStepStepLog(
                        step_number=1,
                        step_type="plan_subqueries",
                        detail="Fallback to original user query.",
                        success=False,
                        latency_ms=latency,
                        error=type(exc).__name__,
                    )
                )
                writer(
                    RouterStreamEvent(
                        event="step_completed",
                        route=PipelineRoute.MULTI_STEP,
                        data={
                            "step": "plan_subqueries",
                            "sub_queries": sub_queries,
                            "error": type(exc).__name__,
                            "latency_ms": latency,
                        },
                    )
                )

            return {
                "sub_queries": sub_queries,
                "step_logs": step_logs,
            }

        async def retrieve_all(
            state: MultiStepState,
            config: RunnableConfig | None = None,
        ) -> dict[str, Any]:
            writer = get_stream_writer()
            req = state["request"]
            sub_queries = list(state.get("sub_queries") or [req.query])
            step_logs = list(state.get("step_logs") or [])
            configurable = (config or {}).get("configurable") or {}
            scope: ToolRequestScope | None = configurable.get("scope")

            chunks: list[RetrievedChunk] = list(req.chunks)
            if not chunks and req.user_id is not None:
                ret_start = time.perf_counter()
                writer(
                    RouterStreamEvent(
                        event="step_started",
                        route=PipelineRoute.MULTI_STEP,
                        data={
                            "step": "retrieval",
                            "sub_query_count": len(sub_queries),
                        },
                    )
                )
                try:
                    chunks = await router._retrieve_across_subqueries(req, sub_queries)
                    latency = (time.perf_counter() - ret_start) * 1000
                    step_logs.append(
                        MultiStepStepLog(
                            step_number=len(step_logs) + 1,
                            step_type="retrieval",
                            detail=f"Retrieved {len(chunks)} hydrated chunks across {len(sub_queries)} sub-queries.",
                            success=True,
                            latency_ms=latency,
                        )
                    )
                    writer(
                        RouterStreamEvent(
                            event="step_completed",
                            route=PipelineRoute.MULTI_STEP,
                            data={
                                "step": "retrieval",
                                "sub_query_count": len(sub_queries),
                                "chunk_count": len(chunks),
                                "latency_ms": latency,
                            },
                        )
                    )
                except Exception as exc:
                    latency = (time.perf_counter() - ret_start) * 1000
                    logger.warning(
                        "Multi-step retrieval failed (%s: %s); continuing with zero chunks.",
                        type(exc).__name__,
                        exc,
                    )
                    chunks = []
                    step_logs.append(
                        MultiStepStepLog(
                            step_number=len(step_logs) + 1,
                            step_type="retrieval",
                            detail="Multi-query retrieval failed.",
                            success=False,
                            latency_ms=latency,
                            error=type(exc).__name__,
                        )
                    )
                    writer(
                        RouterStreamEvent(
                            event="step_completed",
                            route=PipelineRoute.MULTI_STEP,
                            data={
                                "step": "retrieval",
                                "chunk_count": 0,
                                "error": type(exc).__name__,
                                "latency_ms": latency,
                            },
                        )
                    )

            if scope is not None:
                scope.register_chunks(chunks)

            authorized_tools: list[ToolCatalogItem] = (
                configurable.get("authorized_tools") or []
            )
            selected_openai_tools: list[dict[str, Any]] = []
            if authorized_tools:
                tool_sel = await select_route_tools(
                    retriever=router._get_tool_retriever(),
                    authorized_tools=authorized_tools,
                    thoughts=sub_queries or [req.query],
                    chunks=chunks,
                    memory_context=req.memory_context,
                    max_total=settings.MCP_TOOL_RETRIEVAL_MAX_K,
                )
                selected_openai_tools = [
                    t.to_openai_tool_schema() for t in tool_sel.tools
                ]

            system_prompt = router._build_system_prompt(req, chunks, sub_queries)
            messages: list[dict[str, Any]] = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": req.query},
            ]
            return {
                "chunks": chunks,
                "selected_openai_tools": selected_openai_tools,
                "messages": messages,
                "pending_tool_calls": [],
                "steps_used": 0,
                "step_logs": step_logs,
                "tool_traces": [],
                "answer_parts": [],
            }

        async def step_generate(
            state: MultiStepState,
            config: RunnableConfig | None = None,
        ) -> dict[str, Any]:
            writer = get_stream_writer()
            req = state["request"]
            configurable = (config or {}).get("configurable") or {}
            mcp_client = configurable.get("mcp_client")
            openai_tools: list[dict[str, Any]] = (
                state.get("selected_openai_tools")
                if state.get("selected_openai_tools") is not None
                else (configurable.get("openai_tools") or [])
            )

            messages = list(state.get("messages") or [])
            answer_parts = list(state.get("answer_parts") or [])
            steps_used = int(state.get("steps_used") or 0)
            remaining_steps = req.max_steps - steps_used
            active_tools = (
                openai_tools
                if (remaining_steps > 0 and mcp_client is not None and openai_tools)
                else None
            )

            round_text: list[str] = []
            accumulated_calls: dict[int, dict[str, str]] = {}

            try:
                stream = await router._create_stream(
                    messages=messages,
                    tools=active_tools,
                )
                async for chunk in stream:
                    choices = getattr(chunk, "choices", None) or []
                    if not choices:
                        continue
                    delta = getattr(choices[0], "delta", None)
                    if delta is None:
                        continue

                    content_delta = getattr(delta, "content", None)
                    if content_delta:
                        round_text.append(content_delta)
                        answer_parts.append(content_delta)
                        writer(
                            RouterStreamEvent(
                                event="token",
                                route=PipelineRoute.MULTI_STEP,
                                data={"delta": content_delta},
                            )
                        )

                    tc_deltas = getattr(delta, "tool_calls", None) or []
                    for tc_delta in tc_deltas:
                        idx = getattr(tc_delta, "index", 0) or 0
                        entry = accumulated_calls.setdefault(
                            idx,
                            {"id": "", "name": "", "arguments": ""},
                        )
                        if getattr(tc_delta, "id", None):
                            entry["id"] = tc_delta.id
                        fn = getattr(tc_delta, "function", None)
                        if fn is not None:
                            if getattr(fn, "name", None):
                                entry["name"] += fn.name
                            if getattr(fn, "arguments", None):
                                entry["arguments"] += fn.arguments
            except Exception as exc:
                logger.error(
                    "Multi-step generation round failed (%s: %s).",
                    type(exc).__name__,
                    exc,
                )
                writer(
                    RouterStreamEvent(
                        event="error",
                        route=PipelineRoute.MULTI_STEP,
                        data={"message": f"Generation error: {type(exc).__name__}"},
                    )
                )
                return {
                    "messages": messages,
                    "answer_parts": answer_parts,
                    "pending_tool_calls": [],
                }

            if not accumulated_calls or mcp_client is None or remaining_steps <= 0:
                return {
                    "messages": messages,
                    "answer_parts": answer_parts,
                    "pending_tool_calls": [],
                }

            ordered_calls = [
                accumulated_calls[idx] for idx in sorted(accumulated_calls.keys())
            ][:remaining_steps]

            assistant_tool_calls_payload = [
                {
                    "id": tc["id"] or f"ms_call_{steps_used + pos}",
                    "type": "function",
                    "function": {
                        "name": tc["name"],
                        "arguments": tc["arguments"] or "{}",
                    },
                }
                for pos, tc in enumerate(ordered_calls)
            ]
            messages.append(
                {
                    "role": "assistant",
                    "content": "".join(round_text) or None,
                    "tool_calls": assistant_tool_calls_payload,
                }
            )
            return {
                "messages": messages,
                "answer_parts": answer_parts,
                "pending_tool_calls": assistant_tool_calls_payload,
            }

        def route_after_step(
            state: MultiStepState,
        ) -> Literal["execute_tools", "finalize"]:
            if state.get("pending_tool_calls"):
                return "execute_tools"
            return "finalize"

        async def execute_tools(
            state: MultiStepState,
            config: RunnableConfig | None = None,
        ) -> dict[str, Any]:
            writer = get_stream_writer()
            req = state["request"]
            configurable = (config or {}).get("configurable") or {}
            mcp_client = configurable.get("mcp_client")

            messages = list(state.get("messages") or [])
            step_logs = list(state.get("step_logs") or [])
            tool_traces = list(state.get("tool_traces") or [])
            steps_used = int(state.get("steps_used") or 0)
            pending = list(state.get("pending_tool_calls") or [])

            for tc_payload in pending:
                steps_used += 1
                tool_name = tc_payload["function"]["name"]
                raw_args = tc_payload["function"]["arguments"]
                try:
                    parsed_args = json.loads(raw_args) if raw_args.strip() else {}
                    if not isinstance(parsed_args, dict):
                        parsed_args = {}
                except json.JSONDecodeError:
                    parsed_args = {}

                writer(
                    RouterStreamEvent(
                        event="step_started",
                        route=PipelineRoute.MULTI_STEP,
                        data={
                            "step": "tool_call",
                            "step_number": steps_used,
                            "tool_name": tool_name,
                            "arguments": parsed_args,
                        },
                    )
                )

                tc_start = time.perf_counter()
                try:
                    call_res = await asyncio.wait_for(
                        mcp_client.call_tool(tool_name, parsed_args),
                        timeout=req.per_step_timeout_sec,
                    )
                    serialized = _serialize_tool_result(call_res)
                    tc_latency = (time.perf_counter() - tc_start) * 1000
                    tool_traces.append(
                        ToolCallTrace(
                            tool_name=tool_name,
                            arguments=parsed_args,
                            success=True,
                            latency_ms=tc_latency,
                        )
                    )
                    step_logs.append(
                        MultiStepStepLog(
                            step_number=len(step_logs) + 1,
                            step_type="tool_call",
                            detail=f"Executed {tool_name}.",
                            tool_name=tool_name,
                            success=True,
                            latency_ms=tc_latency,
                        )
                    )
                    writer(
                        RouterStreamEvent(
                            event="step_completed",
                            route=PipelineRoute.MULTI_STEP,
                            data={
                                "step": "tool_call",
                                "step_number": steps_used,
                                "tool_name": tool_name,
                                "success": True,
                                "latency_ms": tc_latency,
                            },
                        )
                    )
                except Exception as exc:
                    tc_latency = (time.perf_counter() - tc_start) * 1000
                    err_msg = (
                        f"Timed out after {req.per_step_timeout_sec}s"
                        if isinstance(exc, TimeoutError)
                        else (str(exc) or type(exc).__name__)
                    )
                    serialized = json.dumps({"error": err_msg})
                    tool_traces.append(
                        ToolCallTrace(
                            tool_name=tool_name,
                            arguments=parsed_args,
                            success=False,
                            latency_ms=tc_latency,
                            error=err_msg,
                        )
                    )
                    step_logs.append(
                        MultiStepStepLog(
                            step_number=len(step_logs) + 1,
                            step_type="tool_call",
                            detail=f"Tool {tool_name} failed.",
                            tool_name=tool_name,
                            success=False,
                            latency_ms=tc_latency,
                            error=err_msg,
                        )
                    )
                    writer(
                        RouterStreamEvent(
                            event="step_completed",
                            route=PipelineRoute.MULTI_STEP,
                            data={
                                "step": "tool_call",
                                "step_number": steps_used,
                                "tool_name": tool_name,
                                "success": False,
                                "error": err_msg,
                                "latency_ms": tc_latency,
                            },
                        )
                    )

                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc_payload["id"],
                        "content": serialized,
                    }
                )

            return {
                "messages": messages,
                "steps_used": steps_used,
                "step_logs": step_logs,
                "tool_traces": tool_traces,
                "pending_tool_calls": [],
            }

        def finalize(state: MultiStepState) -> dict[str, Any]:
            writer = get_stream_writer()
            chunks = list(state.get("chunks") or [])
            sub_queries = list(state.get("sub_queries") or [])
            step_logs = list(state.get("step_logs") or [])
            tool_traces = list(state.get("tool_traces") or [])
            answer_parts = list(state.get("answer_parts") or [])
            route_start = float(state.get("route_start") or time.perf_counter())

            citations = _chunks_to_citations(chunks)
            if citations:
                writer(
                    RouterStreamEvent(
                        event="citations",
                        route=PipelineRoute.MULTI_STEP,
                        data={
                            "citations": [c.model_dump(mode="json") for c in citations]
                        },
                    )
                )

            final_answer = "".join(answer_parts).strip()
            if not final_answer:
                final_answer = _NO_EVIDENCE_FALLBACK_ANSWER
                writer(
                    RouterStreamEvent(
                        event="token",
                        route=PipelineRoute.MULTI_STEP,
                        data={"delta": final_answer},
                    )
                )

            response = MultiStepResponse(
                route=PipelineRoute.MULTI_STEP,
                model_answer=final_answer,
                grounded=bool(chunks),
                sub_queries=sub_queries,
                steps=step_logs,
                citations=citations,
                tool_calls=tool_traces,
                model_name=router.model_name,
                latency_ms=(time.perf_counter() - route_start) * 1000,
            )
            writer(
                RouterStreamEvent(
                    event="done",
                    route=PipelineRoute.MULTI_STEP,
                    data=response.model_dump(mode="json"),
                )
            )
            return {"response": response}

        graph = StateGraph(MultiStepState)
        graph.add_node("plan_subqueries", plan_subqueries)
        graph.add_node("retrieve_all", retrieve_all)
        graph.add_node("step_generate", step_generate)
        graph.add_node("execute_tools", execute_tools)
        graph.add_node("finalize", finalize)

        graph.add_edge(START, "plan_subqueries")
        graph.add_edge("plan_subqueries", "retrieve_all")
        graph.add_edge("retrieve_all", "step_generate")
        graph.add_conditional_edges(
            "step_generate",
            route_after_step,
            {
                "execute_tools": "execute_tools",
                "finalize": "finalize",
            },
        )
        graph.add_edge("execute_tools", "step_generate")
        graph.add_edge("finalize", END)

        return graph.compile()

    async def stream(
        self,
        request: MultiStepRequest,
    ) -> AsyncIterator[RouterStreamEvent]:
        """Run the compiled Multi-Step LangGraph and yield typed `RouterStreamEvent` events."""
        route_start = time.perf_counter()
        scope = ToolRequestScope(
            user_id=request.user_id,
            thread_id=request.thread_id,
            document_ids=request.document_ids,
        )
        initial_state: MultiStepState = {
            "request": request,
            "route_start": route_start,
        }

        async with tool_request_scope(scope):
            async with Client(self._get_mcp_server()) as mcp_client:
                raw_tools = (
                    []
                    if request.resolved_tools is not None
                    else await mcp_client.list_tools()
                )
                authorized_tools = build_authorized_catalog(
                    resolved_tools=request.resolved_tools,
                    raw_mcp_tools=raw_tools,
                    route_tag=_MULTI_STEP_TAG,
                    allowed_tool_names=request.allowed_tool_names,
                )

                async for event in self.graph.astream(
                    initial_state,
                    config={
                        "configurable": {
                            "scope": scope,
                            "mcp_client": mcp_client,
                            "authorized_tools": authorized_tools,
                        }
                    },
                    stream_mode="custom",
                ):
                    yield event

    async def run(self, request: MultiStepRequest) -> MultiStepResponse:
        """Non-streaming convenience wrapper consuming `stream(request)` into `MultiStepResponse`."""
        done_payload: dict[str, Any] | None = None
        async for event in self.stream(request):
            if event.event == "done":
                done_payload = event.data

        if done_payload is None:
            return MultiStepResponse(
                route=PipelineRoute.MULTI_STEP,
                model_answer=_NO_EVIDENCE_FALLBACK_ANSWER,
                grounded=False,
                model_name=self.model_name,
                latency_ms=0.0,
            )
        return MultiStepResponse.model_validate(done_payload)


__all__ = ["MultiStepState", "MultiStepRouter"]
