import asyncio
from collections.abc import AsyncIterator, Awaitable, Callable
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
    AgenticPlan,
    AgenticRequest,
    AgenticResponse,
    HILCheckpoint,
    RouterStreamEvent,
    SingleStepRequest,
    SubTask,
    SubTaskResult,
    ToolCallTrace,
)
from modules.router.personal_chat.single_step import (
    SingleStepRouter,
    _chunks_to_citations,
    _serialize_tool_result,
)
from shares.route_enums import PipelineRoute

_AGENTIC_TAG = "agentic"
_JSON_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)

DocumentUpdaterFn = Callable[
    [str, str, dict[str, Any]],
    Awaitable[dict[str, Any]],
]

_PLANNER_SYSTEM_PROMPT = (
    "You are an office workflow planner. Break the user's complex goal into a concise, "
    "minimal task DAG (1 to 6 subtasks) using available tools.\n"
    "Rules:\n"
    "- Set needs_clarification=true ONLY if critical requirements are genuinely missing and "
    "cannot be inferred from context; provide one clear clarification_question.\n"
    "- Assign each subtask a unique short task_id (t1, t2, ...), task_type "
    "('research', 'tool_action', or 'document_edit'), and depends_on list so independent "
    "subtasks can run in parallel.\n"
    "- For 'tool_action' subtasks, choose tool_name STRICTLY from available_tools using each "
    "tool's description and input_schema. Populate tool_arguments_json when all required "
    "parameters are already known, or pass '{}' when arguments depend on upstream depends_on "
    "subtask outputs (arguments will be bound before execution).\n"
    "- Flag requires_approval=true on any side-effecting external action or tool marked "
    "requires_approval=true.\n"
    "- Include 1-3 short validation_criteria to check before final delivery."
)

_THOUGHTS_SYSTEM_PROMPT = (
    "Identify 1 to 3 concise capability needs describing what tools or actions are needed "
    "to accomplish the user's goal (e.g., 'inspect the architecture diagram image in S3', "
    "'run SQL aggregation on Excel sales table', 'send email notification'). "
    "Return ONLY short action-oriented thoughts."
)

_VALIDATOR_SYSTEM_PROMPT = (
    "Evaluate whether the completed subtask outputs satisfy the plan's goal and validation_criteria. "
    "Return passed=true if adequate and grounded; return passed=false with one concise "
    "corrective_instruction ONLY if a concrete gap can be fixed by a follow-up research or edit step."
)

_SYNTHESIS_SYSTEM_PROMPT = (
    "You are an office AI assistant delivering the final output of a completed agentic workflow.\n"
    "Rules:\n"
    "- Combine all completed subtask outputs cleanly and cite document chunks inline as [1], [2].\n"
    "- If any action was rejected by the user or failed, acknowledge it transparently without fabricating completion.\n"
    "- Honor any Custom Instructions and Conversation Memory constraints."
)


class _ToolThoughtsWire(BaseModel):
    """Strict OpenAI json_schema wire model for thought-driven tool discovery."""

    model_config = ConfigDict(extra="forbid")

    thoughts: list[str] = Field(
        description="1 to 3 concise capability/tool need statements."
    )


class _SubTaskWire(BaseModel):
    """Strict OpenAI json_schema wire model for one planned SubTask."""

    model_config = ConfigDict(extra="forbid")

    task_id: str
    title: str
    instruction: str
    task_type: Literal["research", "tool_action", "document_edit"]
    depends_on: list[str]
    tool_name: str | None
    tool_arguments_json: str = Field(
        description="JSON object string of arguments for tool_action or document_edit, or '{}'."
    )
    requires_approval: bool


class _AgenticPlanWire(BaseModel):
    """Strict OpenAI json_schema wire model for the planner stage."""

    model_config = ConfigDict(extra="forbid")

    goal: str
    needs_clarification: bool
    clarification_question: str | None
    subtasks: list[_SubTaskWire]
    validation_criteria: list[str]


class _ValidationWire(BaseModel):
    """Strict OpenAI json_schema wire model for the output validator stage."""

    model_config = ConfigDict(extra="forbid")

    passed: bool
    feedback: str
    corrective_instruction: str | None


class AgenticState(TypedDict, total=False):
    """Typed LangGraph state flowing through the AgenticRouter pipeline."""

    request: AgenticRequest
    route_start: float
    selected_tools: list[ToolCatalogItem]
    plan: AgenticPlan
    current_wave: list[SubTask]
    pending_hil_task: SubTask | None
    completed_results: dict[str, SubTaskResult]
    chunks: list[RetrievedChunk]
    tool_traces: list[ToolCallTrace]
    validation_passed: bool
    validation_retries: int
    resume_rejected: bool
    response: AgenticResponse


def _parse_json_dict(raw: str | None) -> dict[str, Any]:
    if not raw or not raw.strip():
        return {}
    try:
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, dict) else {}
    except json.JSONDecodeError:
        return {}


def _sanitize_plan(
    raw_plan: AgenticPlan,
    approval_required_tools: set[str],
    valid_tool_names: set[str] | None = None,
) -> AgenticPlan:
    """Enforce unique task IDs, valid acyclic depends_on refs, valid tools, and HIL policies."""
    seen_ids: set[str] = set()
    cleaned_tasks: list[SubTask] = []

    for idx, task in enumerate(raw_plan.subtasks[:8], start=1):
        tid = task.task_id.strip() or f"t{idx}"
        if tid in seen_ids:
            tid = f"{tid}_{idx}"
        seen_ids.add(tid)

        task_type = task.task_type
        tool_name = task.tool_name.strip() if isinstance(task.tool_name, str) and task.tool_name.strip() else None
        tool_args = dict(task.tool_arguments)

        if (
            task_type == "tool_action"
            and valid_tool_names is not None
            and (not tool_name or tool_name not in valid_tool_names)
        ):
            logger.warning(
                "Agentic planner selected unknown/unauthorized tool '{}' on task '{}'; "
                "downgrading to research subtask.",
                tool_name,
                tid,
            )
            task_type = "research"
            tool_name = None
            tool_args = {}

        requires_hil = bool(
            task.requires_approval
            or (tool_name and tool_name in approval_required_tools)
        )
        cleaned_tasks.append(
            task.model_copy(
                update={
                    "task_id": tid,
                    "task_type": task_type,
                    "tool_name": tool_name,
                    "tool_arguments": tool_args,
                    "requires_approval": requires_hil,
                }
            )
        )

    valid_ids = {t.task_id for t in cleaned_tasks}
    final_tasks: list[SubTask] = []
    for task in cleaned_tasks:
        deps = [d for d in task.depends_on if d in valid_ids and d != task.task_id]
        final_tasks.append(task.model_copy(update={"depends_on": deps}))

    return raw_plan.model_copy(update={"subtasks": final_tasks})


def _needs_argument_binding(
    task: SubTask,
    tool_item: ToolCatalogItem | None,
    completed_results: dict[str, SubTaskResult],
) -> bool:
    """Return True when a tool_action needs execution-time schema-bound argument generation."""
    if tool_item is None:
        return False
    schema = tool_item.input_schema or {}
    props = schema.get("properties") if isinstance(schema, dict) else None
    if not isinstance(props, dict) or not props:
        return False

    has_upstream = any(
        dep in completed_results and bool(completed_results[dep].output)
        for dep in task.depends_on
    )
    if has_upstream:
        return True

    required_keys = schema.get("required") if isinstance(schema, dict) else None
    if isinstance(required_keys, list):
        for key in required_keys:
            val = task.tool_arguments.get(key)
            if val is None or (isinstance(val, str) and not val.strip()):
                return True
    return not bool(task.tool_arguments)


class AgenticRouter:
    """LangGraph-orchestrated autonomous agentic router with HIL pause/resume & parallel waves.

    Compiled StateGraph topology:
        START -> [checkpoint_state?]
          ├── Yes -> handle_hil_resume -> [approved?]
          │            ├── Yes -> select_next_wave
          │            └── No  -> synthesize_final -> END
          └── No  -> plan_tasks -> [needs_clarification?]
                       ├── Yes -> finalize_clarification -> END
                       └── No  -> select_next_wave
                                    ├── [gated HIL task] -> pause_for_hil -> END
                                    ├── [ready wave]     -> execute_wave  -> select_next_wave
                                    └── [all done]       -> validate_outputs
                                                              ├── [fix & retries left] -> execute_wave
                                                              └── [passed / cap hit]   -> synthesize_final -> END
    """

    def __init__(
        self,
        *,
        client: AsyncOpenAI | None = None,
        worker_client: AsyncOpenAI | None = None,
        retriever: DocumentRetriever | None = None,
        reranker: DocumentReranker | None = None,
        hydrator: AssetHydrator | None = None,
        mcp_server: Any | None = None,
        tool_retriever: AdaptiveToolRetriever | None = None,
        document_updater: DocumentUpdaterFn | None = None,
        model_name: str | None = None,
        worker_model_name: str | None = None,
        temperature: float = 0.2,
        max_tokens: int = 2000,
        timeout: float = 60.0,
        retrieve_top_k: int = 10,
        rerank_max_k: int = 8,
        rerank_token_budget: int = 3000,
    ) -> None:
        self.client = client if client is not None else get_llm_client()
        self.worker_client = worker_client if worker_client is not None else self.client
        self._retriever = retriever
        self._reranker = reranker
        self._hydrator = hydrator
        self._mcp_server = mcp_server
        self._tool_retriever = tool_retriever
        self._document_updater = document_updater
        self.model_name = (
            model_name if model_name is not None else settings.MAIN_LLM_MODEL_NAME
        )
        self.worker_model_name = worker_model_name or self.model_name
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout = timeout
        self.retrieve_top_k = retrieve_top_k
        self.rerank_max_k = rerank_max_k
        self.rerank_token_budget = rerank_token_budget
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
            (APIConnectionError, APITimeoutError, RateLimitError, InternalServerError)
        ),
        wait=wait_random_exponential(min=0.5, max=4),
        stop=stop_after_attempt(2),
        reraise=True,
    )
    async def _derive_tool_thoughts(self, request: AgenticRequest) -> list[str]:
        """Generate 1-3 concise capability thoughts for semantic tool retrieval when > 3 tools exist."""
        payload: dict[str, Any] = {"query": request.query}
        if request.custom_instructions:
            payload["custom_instructions"] = request.custom_instructions
        if request.memory_context and request.memory_context.topic_briefs:
            payload["topic_briefs"] = [
                f"{b.title}: {b.summary_brief[:240]}"
                for b in request.memory_context.topic_briefs[:2]
            ]
        messages = [
            {"role": "system", "content": _THOUGHTS_SYSTEM_PROMPT},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
        ]
        try:
            parsed_comp = await self.client.chat.completions.parse(
                model=self.model_name,
                temperature=0.0,
                max_tokens=200,
                timeout=12.0,
                messages=messages,
                response_format=_ToolThoughtsWire,
            )
            wire = parsed_comp.choices[0].message.parsed
            if wire is None:
                wire = self._parse_wire_json(
                    parsed_comp.choices[0].message.content or "",
                    _ToolThoughtsWire,
                )
        except BadRequestError:
            comp = await self.client.chat.completions.create(
                model=self.model_name,
                temperature=0.0,
                max_tokens=200,
                timeout=12.0,
                messages=[
                    {
                        "role": "system",
                        "content": f'{_THOUGHTS_SYSTEM_PROMPT} Return ONLY JSON: {{"thoughts": [str]}}.',
                    },
                    {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
                ],
                response_format={"type": "json_object"},
            )
            wire = self._parse_wire_json(
                comp.choices[0].message.content or "",
                _ToolThoughtsWire,
            )

        cleaned = [t.strip() for t in wire.thoughts if t and t.strip()][:3]
        return cleaned or ([request.query] if request.query.strip() else [])

    @retry(
        retry=retry_if_exception_type(
            (APIConnectionError, APITimeoutError, RateLimitError, InternalServerError)
        ),
        wait=wait_random_exponential(min=0.5, max=6),
        stop=stop_after_attempt(3),
        reraise=True,
    )
    async def _bind_tool_arguments(
        self,
        *,
        task: SubTask,
        tool_item: ToolCatalogItem,
        completed_results: dict[str, SubTaskResult],
    ) -> dict[str, Any]:
        """Bind exact schema-valid arguments for one selected tool using native function calling."""
        upstream_blocks = [
            f"### {completed_results[dep].title} ({dep})\n{completed_results[dep].output[:2000]}"
            for dep in task.depends_on
            if dep in completed_results and completed_results[dep].output
        ]
        prompt = (
            f"Task: {task.title}\nInstruction: {task.instruction}\n"
            f"Initial arguments (may be incomplete): {json.dumps(task.tool_arguments, ensure_ascii=False)}\n\n"
            f"Upstream Completed Outputs:\n"
            f"{chr(10).join(upstream_blocks) if upstream_blocks else '(none)'}"
        )
        comp = await self.worker_client.chat.completions.create(
            model=self.worker_model_name,
            temperature=0.0,
            max_tokens=500,
            timeout=20.0,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "Populate exact, schema-valid arguments for the specified tool call "
                        "based on the task instruction and upstream subtask outputs."
                    ),
                },
                {"role": "user", "content": prompt},
            ],
            tools=[tool_item.to_openai_tool_schema()],
            tool_choice={"type": "function", "function": {"name": tool_item.tool_name}},
        )
        choices = getattr(comp, "choices", None) or []
        if not choices:
            return dict(task.tool_arguments)
        msg = getattr(choices[0], "message", None)
        tcalls = getattr(msg, "tool_calls", None) or []
        if tcalls:
            fn = getattr(tcalls[0], "function", None)
            raw_args = getattr(fn, "arguments", None) if fn is not None else None
            bound = _parse_json_dict(raw_args)
            if bound:
                merged = dict(task.tool_arguments)
                merged.update(bound)
                return merged
        return dict(task.tool_arguments)

    @retry(
        retry=retry_if_exception_type(
            (APIConnectionError, APITimeoutError, RateLimitError, InternalServerError)
        ),
        wait=wait_random_exponential(min=0.5, max=6),
        stop=stop_after_attempt(3),
        reraise=True,
    )
    async def _plan_llm(
        self,
        request: AgenticRequest,
        available_tools: list[ToolCatalogItem],
    ) -> AgenticPlan:
        tool_specs = [
            t.to_planner_spec()
            if isinstance(t, ToolCatalogItem)
            else {"tool_name": str(t), "description": str(t), "input_schema": {}}
            for t in available_tools
        ]
        payload: dict[str, Any] = {
            "query": request.query,
            "available_tools": tool_specs,
            "approval_required_tools": sorted(request.approval_required_tools),
        }
        if request.custom_instructions:
            payload["custom_instructions"] = request.custom_instructions
        if request.memory_context and request.memory_context.topic_briefs:
            payload["topic_briefs"] = [
                f"{b.title}: {b.summary_brief}"
                for b in request.memory_context.topic_briefs
            ]

        messages = [
            {"role": "system", "content": _PLANNER_SYSTEM_PROMPT},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
        ]
        try:
            parsed_comp = await self.client.chat.completions.parse(
                model=self.model_name,
                temperature=0.0,
                max_tokens=900,
                timeout=20.0,
                messages=messages,
                response_format=_AgenticPlanWire,
            )
            wire = parsed_comp.choices[0].message.parsed
            if wire is None:
                wire = self._parse_wire_json(
                    parsed_comp.choices[0].message.content or "",
                    _AgenticPlanWire,
                )
        except BadRequestError:
            fallback_prompt = (
                f"{_PLANNER_SYSTEM_PROMPT}\n"
                "Return ONLY JSON matching keys: goal, needs_clarification, "
                "clarification_question, subtasks, validation_criteria."
            )
            comp = await self.client.chat.completions.create(
                model=self.model_name,
                temperature=0.0,
                max_tokens=900,
                timeout=20.0,
                messages=[
                    {"role": "system", "content": fallback_prompt},
                    {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
                ],
                response_format={"type": "json_object"},
            )
            wire = self._parse_wire_json(
                comp.choices[0].message.content or "",
                _AgenticPlanWire,
            )

        subtasks = [
            SubTask(
                task_id=st.task_id,
                title=st.title,
                instruction=st.instruction,
                task_type=st.task_type,
                depends_on=list(st.depends_on),
                tool_name=st.tool_name,
                tool_arguments=_parse_json_dict(st.tool_arguments_json),
                requires_approval=st.requires_approval,
            )
            for st in wire.subtasks
        ]
        return AgenticPlan(
            goal=wire.goal,
            needs_clarification=wire.needs_clarification,
            clarification_question=wire.clarification_question,
            subtasks=subtasks,
            validation_criteria=list(wire.validation_criteria),
        )

    @retry(
        retry=retry_if_exception_type(
            (APIConnectionError, APITimeoutError, RateLimitError, InternalServerError)
        ),
        wait=wait_random_exponential(min=0.5, max=6),
        stop=stop_after_attempt(3),
        reraise=True,
    )
    async def _validate_llm(
        self,
        plan: AgenticPlan,
        completed_results: dict[str, SubTaskResult],
    ) -> _ValidationWire:
        payload = {
            "goal": plan.goal,
            "validation_criteria": plan.validation_criteria,
            "completed_results": [
                {
                    "task_id": r.task_id,
                    "title": r.title,
                    "status": r.status,
                    "output": r.output[:1500],
                    "error": r.error,
                }
                for r in completed_results.values()
            ],
        }
        messages = [
            {"role": "system", "content": _VALIDATOR_SYSTEM_PROMPT},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
        ]
        try:
            parsed_comp = await self.client.chat.completions.parse(
                model=self.model_name,
                temperature=0.0,
                max_tokens=300,
                timeout=15.0,
                messages=messages,
                response_format=_ValidationWire,
            )
            wire = parsed_comp.choices[0].message.parsed
            if wire is not None:
                return wire
            return self._parse_wire_json(
                parsed_comp.choices[0].message.content or "",
                _ValidationWire,
            )
        except BadRequestError:
            comp = await self.client.chat.completions.create(
                model=self.model_name,
                temperature=0.0,
                max_tokens=300,
                timeout=15.0,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            f"{_VALIDATOR_SYSTEM_PROMPT}\n"
                            'Return ONLY JSON: {"passed": bool, "feedback": str, '
                            '"corrective_instruction": str | null}.'
                        ),
                    },
                    {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
                ],
                response_format={"type": "json_object"},
            )
            return self._parse_wire_json(
                comp.choices[0].message.content or "",
                _ValidationWire,
            )

    @retry(
        retry=retry_if_exception_type(
            (APIConnectionError, APITimeoutError, RateLimitError, InternalServerError)
        ),
        wait=wait_random_exponential(min=0.5, max=8),
        stop=stop_after_attempt(3),
        reraise=True,
    )
    async def _worker_complete(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
    ) -> str:
        comp = await self.worker_client.chat.completions.create(
            model=self.worker_model_name,
            temperature=0.2,
            max_tokens=900,
            timeout=30.0,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        )
        return (comp.choices[0].message.content or "").strip() if comp.choices else ""

    @retry(
        retry=retry_if_exception_type(
            (APIConnectionError, APITimeoutError, RateLimitError, InternalServerError)
        ),
        wait=wait_random_exponential(min=0.5, max=8),
        stop=stop_after_attempt(3),
        reraise=True,
    )
    async def _synthesis_stream(
        self,
        *,
        messages: list[dict[str, Any]],
    ) -> Any:
        return await self.client.chat.completions.create(
            model=self.model_name,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            timeout=self.timeout,
            stream=True,
            messages=messages,
        )

    @staticmethod
    def _parse_wire_json(raw: str, model_cls: type[BaseModel]) -> Any:
        cleaned = _JSON_FENCE_RE.sub("", (raw or "").strip()).strip()
        if not cleaned:
            raise ValueError(f"Empty JSON content for {model_cls.__name__}.")
        return model_cls.model_validate(json.loads(cleaned))

    async def _run_research_worker(
        self,
        task: SubTask,
        request: AgenticRequest,
        scope: ToolRequestScope | None,
    ) -> tuple[SubTaskResult, list[RetrievedChunk]]:
        retrieved: list[RetrievedChunk] = list(request.chunks)
        if not retrieved and request.user_id is not None:
            try:
                coll = settings.user_collection_name(request.user_id)
                raw_hits = await self._get_retriever().retrieve(
                    query=task.instruction,
                    top_k=self.retrieve_top_k,
                    document_ids=request.document_ids,
                    collection_name=coll,
                )
                if raw_hits:
                    reranked = await self._get_reranker().rerank(
                        query=task.instruction,
                        documents=raw_hits,
                        max_k=self.rerank_max_k,
                        token_budget=self.rerank_token_budget,
                    )
                    if reranked:
                        retrieved = await self._get_hydrator().hydrate(reranked)
            except Exception as exc:
                logger.warning(
                    "Agentic research worker retrieval failed for task={} ({}: {}).",
                    task.task_id,
                    type(exc).__name__,
                    exc,
                )
                retrieved = []

        if scope is not None and retrieved:
            scope.register_chunks(retrieved)

        chunks_text = SingleStepRouter._format_chunks_section(retrieved)
        worker_prompt = (
            f"Subtask: {task.title}\nInstruction: {task.instruction}\n\n"
            f"{chunks_text or 'No internal document chunks matched.'}"
        )
        output = await self._worker_complete(
            system_prompt=(
                "Complete this focused research subtask concisely using the provided evidence. "
                "Preserve exact numbers, dates, and [1]/[2] source references."
            ),
            user_prompt=worker_prompt,
        )
        return (
            SubTaskResult(
                task_id=task.task_id,
                title=task.title,
                status="succeeded",
                output=output or "Completed research subtask.",
            ),
            retrieved,
        )

    async def _run_tool_worker(
        self,
        task: SubTask,
        request: AgenticRequest,
        mcp_client: Any | None,
        *,
        tool_catalog: dict[str, ToolCatalogItem] | None = None,
        completed_results: dict[str, SubTaskResult] | None = None,
    ) -> tuple[SubTaskResult, list[ToolCallTrace]]:
        if not task.tool_name or mcp_client is None:
            return (
                SubTaskResult(
                    task_id=task.task_id,
                    title=task.title,
                    status="failed",
                    error="No MCP tool client or tool_name configured for tool_action.",
                ),
                [],
            )

        effective_args = dict(task.tool_arguments)
        tool_item = (tool_catalog or {}).get(task.tool_name)
        prior_results = completed_results or {}
        if _needs_argument_binding(task, tool_item, prior_results) and tool_item is not None:
            try:
                effective_args = await self._bind_tool_arguments(
                    task=task,
                    tool_item=tool_item,
                    completed_results=prior_results,
                )
            except Exception as exc:
                logger.warning(
                    "Agentic tool argument binding failed for task='{}' tool='{}' ({}: {}); "
                    "falling back to planned arguments.",
                    task.task_id,
                    task.tool_name,
                    type(exc).__name__,
                    exc,
                )

        tc_start = time.perf_counter()
        try:
            call_res = await asyncio.wait_for(
                mcp_client.call_tool(task.tool_name, effective_args),
                timeout=request.per_step_timeout_sec,
            )
            serialized = _serialize_tool_result(call_res)
            latency = (time.perf_counter() - tc_start) * 1000
            trace = ToolCallTrace(
                tool_name=task.tool_name,
                arguments=effective_args,
                success=True,
                latency_ms=latency,
            )
            return (
                SubTaskResult(
                    task_id=task.task_id,
                    title=task.title,
                    status="succeeded",
                    output=serialized,
                    tool_calls=[trace],
                ),
                [trace],
            )
        except Exception as exc:
            latency = (time.perf_counter() - tc_start) * 1000
            err_msg = (
                f"Timed out after {request.per_step_timeout_sec}s"
                if isinstance(exc, TimeoutError)
                else (str(exc) or type(exc).__name__)
            )
            trace = ToolCallTrace(
                tool_name=task.tool_name,
                arguments=effective_args,
                success=False,
                latency_ms=latency,
                error=err_msg,
            )
            return (
                SubTaskResult(
                    task_id=task.task_id,
                    title=task.title,
                    status="failed",
                    error=err_msg,
                    tool_calls=[trace],
                ),
                [trace],
            )

    async def _run_document_edit_worker(
        self,
        task: SubTask,
        completed_results: dict[str, SubTaskResult],
        writer: Any,
    ) -> SubTaskResult:
        prior_context = "\n\n".join(
            f"## {r.title} ({r.task_id})\n{r.output}"
            for r in completed_results.values()
            if r.output
        )
        draft_markdown = await self._worker_complete(
            system_prompt=(
                "Write clean, structured Markdown content for the collaborative workspace document "
                "based on the instruction and prior subtask findings."
            ),
            user_prompt=(
                f"Document task: {task.title}\nInstruction: {task.instruction}\n\n"
                f"Context:\n{prior_context or '(none)'}"
            ),
        )

        doc_event_payload: dict[str, Any] = {
            "task_id": task.task_id,
            "title": task.tool_arguments.get("title") or task.title,
            "document_id": task.tool_arguments.get("document_id"),
            "content_markdown": draft_markdown,
        }
        if self._document_updater is not None:
            persisted_meta = await self._document_updater(
                task.title,
                draft_markdown,
                task.tool_arguments,
            )
            if isinstance(persisted_meta, dict):
                doc_event_payload.update(persisted_meta)

        writer(
            RouterStreamEvent(
                event="document_updated",
                route=PipelineRoute.AGENTIC,
                data=doc_event_payload,
            )
        )
        return SubTaskResult(
            task_id=task.task_id,
            title=task.title,
            status="succeeded",
            output=draft_markdown,
        )

    def _build_graph(self) -> Any:
        router = self

        def entry_router(
            state: AgenticState,
        ) -> Literal["handle_hil_resume", "discover_tools"]:
            if state["request"].checkpoint_state:
                return "handle_hil_resume"
            return "discover_tools"

        async def discover_tools(
            state: AgenticState,
            config: RunnableConfig | None = None,
        ) -> dict[str, Any]:
            writer = get_stream_writer()
            req = state["request"]
            configurable = (config or {}).get("configurable") or {}
            authorized_tools: list[ToolCatalogItem] = (
                configurable.get("authorized_tools") or []
            )
            if not authorized_tools:
                return {"selected_tools": []}

            tool_retriever = router._get_tool_retriever()
            if len(authorized_tools) <= tool_retriever.bypass_threshold:
                return {"selected_tools": list(authorized_tools)}

            disc_start = time.perf_counter()
            writer(
                RouterStreamEvent(
                    event="step_started",
                    route=PipelineRoute.AGENTIC,
                    data={"step": "discover_tools"},
                )
            )
            try:
                thoughts = await router._derive_tool_thoughts(req)
            except Exception as exc:
                logger.warning(
                    "Agentic tool thought derivation failed (%s: %s); falling back to raw query.",
                    type(exc).__name__,
                    exc,
                )
                thoughts = [req.query] if req.query.strip() else []

            selection = await select_route_tools(
                retriever=tool_retriever,
                authorized_tools=authorized_tools,
                thoughts=thoughts,
                chunks=req.chunks,
                memory_context=req.memory_context,
                max_per_thought=settings.MCP_TOOL_RETRIEVAL_MAX_K,
                max_total=6,
            )
            writer(
                RouterStreamEvent(
                    event="step_completed",
                    route=PipelineRoute.AGENTIC,
                    data={
                        "step": "discover_tools",
                        "thoughts": selection.queries_run,
                        "selected_tools": [t.tool_name for t in selection.tools],
                        "bypassed": selection.bypassed_retrieval,
                        "used_fallback": selection.used_fallback,
                        "latency_ms": (time.perf_counter() - disc_start) * 1000,
                    },
                )
            )
            return {"selected_tools": selection.tools}

        async def plan_tasks(
            state: AgenticState,
            config: RunnableConfig | None = None,
        ) -> dict[str, Any]:
            writer = get_stream_writer()
            req = state["request"]
            configurable = (config or {}).get("configurable") or {}
            authorized_tools: list[ToolCatalogItem] = (
                configurable.get("authorized_tools") or []
            )
            selected_tools: list[ToolCatalogItem] = (
                state.get("selected_tools")
                if state.get("selected_tools") is not None
                else authorized_tools
            )
            valid_tool_names: set[str] | None = (
                {t.tool_name for t in authorized_tools}
                if authorized_tools
                else None
            )

            plan_start = time.perf_counter()
            writer(
                RouterStreamEvent(
                    event="step_started",
                    route=PipelineRoute.AGENTIC,
                    data={"step": "plan_tasks"},
                )
            )
            try:
                raw_plan = await router._plan_llm(req, selected_tools)
                plan = _sanitize_plan(
                    raw_plan,
                    req.approval_required_tools,
                    valid_tool_names=valid_tool_names,
                )
            except Exception as exc:
                logger.warning(
                    "Agentic planner failed (%s: %s); falling back to single research task.",
                    type(exc).__name__,
                    exc,
                )
                plan = AgenticPlan(
                    goal=req.query or "Complete user request",
                    needs_clarification=False,
                    subtasks=[
                        SubTask(
                            task_id="t1",
                            title="Investigate and answer",
                            instruction=req.query or "Answer user request",
                            task_type="research",
                        )
                    ],
                )

            writer(
                RouterStreamEvent(
                    event="step_completed",
                    route=PipelineRoute.AGENTIC,
                    data={
                        "step": "plan_tasks",
                        "goal": plan.goal,
                        "subtask_count": len(plan.subtasks),
                        "needs_clarification": plan.needs_clarification,
                        "latency_ms": (time.perf_counter() - plan_start) * 1000,
                    },
                )
            )
            return {
                "plan": plan,
                "completed_results": {},
                "chunks": list(req.chunks),
                "tool_traces": [],
                "validation_passed": True,
                "validation_retries": 0,
                "resume_rejected": False,
            }

        def route_after_plan(
            state: AgenticState,
        ) -> Literal["finalize_clarification", "select_next_wave"]:
            plan = state["plan"]
            if plan.needs_clarification and (plan.clarification_question or "").strip():
                return "finalize_clarification"
            return "select_next_wave"

        def finalize_clarification(state: AgenticState) -> dict[str, Any]:
            writer = get_stream_writer()
            plan = state["plan"]
            route_start = float(state.get("route_start") or time.perf_counter())
            question = (
                (plan.clarification_question or "").strip()
                or "Could you clarify the missing details before I proceed?"
            )
            writer(
                RouterStreamEvent(
                    event="token",
                    route=PipelineRoute.AGENTIC,
                    data={"delta": question},
                )
            )
            response = AgenticResponse(
                route=PipelineRoute.AGENTIC,
                status="clarification_needed",
                model_answer=question,
                plan=plan,
                model_name=router.model_name,
                latency_ms=(time.perf_counter() - route_start) * 1000,
            )
            writer(
                RouterStreamEvent(
                    event="done",
                    route=PipelineRoute.AGENTIC,
                    data=response.model_dump(mode="json"),
                )
            )
            return {"response": response}

        async def handle_hil_resume(
            state: AgenticState,
            config: RunnableConfig | None = None,
        ) -> dict[str, Any]:
            writer = get_stream_writer()
            req = state["request"]
            configurable = (config or {}).get("configurable") or {}
            mcp_client = configurable.get("mcp_client")

            checkpoint = HILCheckpoint.model_validate(req.checkpoint_state)
            completed = dict(checkpoint.completed_results)
            tool_traces: list[ToolCallTrace] = []
            decision = req.hil_decision

            if decision is None or not decision.approved:
                reason = (
                    (decision.user_feedback if decision else None)
                    or "Action rejected by user."
                )
                completed[checkpoint.task_id] = SubTaskResult(
                    task_id=checkpoint.task_id,
                    title=checkpoint.action_summary,
                    status="rejected",
                    error=reason,
                )
                writer(
                    RouterStreamEvent(
                        event="step_completed",
                        route=PipelineRoute.AGENTIC,
                        data={
                            "step": "hil_resume",
                            "task_id": checkpoint.task_id,
                            "approved": False,
                            "reason": reason,
                        },
                    )
                )
                return {
                    "plan": checkpoint.plan,
                    "completed_results": completed,
                    "chunks": list(req.chunks),
                    "tool_traces": tool_traces,
                    "validation_passed": True,
                    "validation_retries": checkpoint.validation_retries,
                    "resume_rejected": True,
                }

            writer(
                RouterStreamEvent(
                    event="step_started",
                    route=PipelineRoute.AGENTIC,
                    data={
                        "step": "hil_approved_tool",
                        "task_id": checkpoint.task_id,
                        "tool_name": checkpoint.tool_name,
                    },
                )
            )
            gated_task = SubTask(
                task_id=checkpoint.task_id,
                title=checkpoint.action_summary,
                instruction=checkpoint.action_summary,
                task_type="tool_action",
                tool_name=checkpoint.tool_name,
                tool_arguments=checkpoint.proposed_payload,
                requires_approval=False,
            )
            task_res, traces = await router._run_tool_worker(
                gated_task,
                req,
                mcp_client,
            )
            completed[checkpoint.task_id] = task_res
            tool_traces.extend(traces)
            writer(
                RouterStreamEvent(
                    event="step_completed",
                    route=PipelineRoute.AGENTIC,
                    data={
                        "step": "hil_approved_tool",
                        "task_id": checkpoint.task_id,
                        "tool_name": checkpoint.tool_name,
                        "success": task_res.status == "succeeded",
                        "error": task_res.error,
                    },
                )
            )
            return {
                "plan": checkpoint.plan,
                "completed_results": completed,
                "chunks": list(req.chunks),
                "tool_traces": tool_traces,
                "validation_passed": True,
                "validation_retries": checkpoint.validation_retries,
                "resume_rejected": False,
            }

        def route_after_hil_resume(
            state: AgenticState,
        ) -> Literal["select_next_wave", "synthesize_final"]:
            if state.get("resume_rejected"):
                return "synthesize_final"
            return "select_next_wave"

        def select_next_wave(state: AgenticState) -> dict[str, Any]:
            req = state["request"]
            plan = state["plan"]
            completed = state.get("completed_results") or {}

            pending = [t for t in plan.subtasks if t.task_id not in completed]
            if not pending:
                return {"current_wave": [], "pending_hil_task": None}

            ready = [
                t for t in pending if all(dep in completed for dep in t.depends_on)
            ]
            if not ready:
                # Deterministic cycle-breaker if LLM produced a circular dependency
                ready = [pending[0]]

            for task in ready:
                needs_hil = bool(
                    task.requires_approval
                    or (task.tool_name and task.tool_name in req.approval_required_tools)
                )
                if needs_hil:
                    return {"current_wave": [], "pending_hil_task": task}

            return {"current_wave": ready, "pending_hil_task": None}

        def route_after_select_wave(
            state: AgenticState,
        ) -> Literal["pause_for_hil", "execute_wave", "validate_outputs"]:
            if state.get("pending_hil_task") is not None:
                return "pause_for_hil"
            if state.get("current_wave"):
                return "execute_wave"
            return "validate_outputs"

        async def pause_for_hil(
            state: AgenticState,
            config: RunnableConfig | None = None,
        ) -> dict[str, Any]:
            writer = get_stream_writer()
            plan = state["plan"]
            task = state["pending_hil_task"]
            assert task is not None
            completed = dict(state.get("completed_results") or {})
            tool_traces = list(state.get("tool_traces") or [])
            chunks = list(state.get("chunks") or [])
            route_start = float(state.get("route_start") or time.perf_counter())
            configurable = (config or {}).get("configurable") or {}
            tool_catalog: dict[str, ToolCatalogItem] = {
                t.tool_name: t for t in (configurable.get("authorized_tools") or [])
            }

            proposed_payload = dict(task.tool_arguments)
            tool_item = tool_catalog.get(task.tool_name or "")
            if (
                task.tool_name
                and tool_item is not None
                and _needs_argument_binding(task, tool_item, completed)
            ):
                try:
                    proposed_payload = await router._bind_tool_arguments(
                        task=task,
                        tool_item=tool_item,
                        completed_results=completed,
                    )
                except Exception as exc:
                    logger.warning(
                        "Agentic HIL argument binding failed for task='{}' tool='{}' ({}: {}); "
                        "keeping planned payload.",
                        task.task_id,
                        task.tool_name,
                        type(exc).__name__,
                        exc,
                    )

            checkpoint = HILCheckpoint(
                action_type="mcp_tool_call" if task.tool_name else task.task_type,
                action_summary=f"{task.title}: {task.instruction}"[:500],
                task_id=task.task_id,
                tool_name=task.tool_name or task.task_type,
                proposed_payload=proposed_payload,
                plan=plan,
                completed_results=completed,
                validation_retries=int(state.get("validation_retries") or 0),
            )
            writer(
                RouterStreamEvent(
                    event="hil_required",
                    route=PipelineRoute.AGENTIC,
                    data=checkpoint.model_dump(mode="json"),
                )
            )
            approval_prompt = (
                f"Approval required before running `{checkpoint.tool_name}`: "
                f"{checkpoint.action_summary}. Please approve or reject to continue."
            )
            writer(
                RouterStreamEvent(
                    event="token",
                    route=PipelineRoute.AGENTIC,
                    data={"delta": approval_prompt},
                )
            )
            response = AgenticResponse(
                route=PipelineRoute.AGENTIC,
                status="waiting_hil",
                model_answer=approval_prompt,
                plan=plan,
                task_results=list(completed.values()),
                pending_hil=checkpoint,
                citations=_chunks_to_citations(chunks),
                tool_calls=tool_traces,
                validation_passed=True,
                validation_retries=checkpoint.validation_retries,
                model_name=router.model_name,
                latency_ms=(time.perf_counter() - route_start) * 1000,
            )
            writer(
                RouterStreamEvent(
                    event="done",
                    route=PipelineRoute.AGENTIC,
                    data=response.model_dump(mode="json"),
                )
            )
            return {"response": response}

        async def execute_wave(
            state: AgenticState,
            config: RunnableConfig | None = None,
        ) -> dict[str, Any]:
            writer = get_stream_writer()
            req = state["request"]
            wave = list(state.get("current_wave") or [])
            completed = dict(state.get("completed_results") or {})
            chunks = list(state.get("chunks") or [])
            tool_traces = list(state.get("tool_traces") or [])
            configurable = (config or {}).get("configurable") or {}
            scope: ToolRequestScope | None = configurable.get("scope")
            mcp_client = configurable.get("mcp_client")
            tool_catalog: dict[str, ToolCatalogItem] = {
                t.tool_name: t for t in (configurable.get("authorized_tools") or [])
            }

            sem = asyncio.Semaphore(req.max_parallel_workers)

            async def _run_subtask(
                task: SubTask,
            ) -> tuple[SubTaskResult, list[RetrievedChunk], list[ToolCallTrace]]:
                async with sem:
                    st_start = time.perf_counter()
                    writer(
                        RouterStreamEvent(
                            event="step_started",
                            route=PipelineRoute.AGENTIC,
                            data={
                                "step": "subtask",
                                "task_id": task.task_id,
                                "title": task.title,
                                "task_type": task.task_type,
                            },
                        )
                    )
                    try:
                        if task.task_type == "tool_action":
                            res, traces = await router._run_tool_worker(
                                task,
                                req,
                                mcp_client,
                                tool_catalog=tool_catalog,
                                completed_results=completed,
                            )
                            new_chunks: list[RetrievedChunk] = []
                        elif task.task_type == "document_edit":
                            res = await router._run_document_edit_worker(
                                task, completed, writer
                            )
                            new_chunks, traces = [], []
                        else:
                            res, new_chunks = await router._run_research_worker(
                                task, req, scope
                            )
                            traces = []
                    except Exception as exc:
                        logger.warning(
                            "Agentic subtask '{}' failed ({}: {}).",
                            task.task_id,
                            type(exc).__name__,
                            exc,
                        )
                        res = SubTaskResult(
                            task_id=task.task_id,
                            title=task.title,
                            status="failed",
                            error=str(exc) or type(exc).__name__,
                        )
                        new_chunks, traces = [], []

                    writer(
                        RouterStreamEvent(
                            event="step_completed",
                            route=PipelineRoute.AGENTIC,
                            data={
                                "step": "subtask",
                                "task_id": task.task_id,
                                "title": task.title,
                                "status": res.status,
                                "error": res.error,
                                "latency_ms": (time.perf_counter() - st_start) * 1000,
                            },
                        )
                    )
                    return res, new_chunks, traces

            outcomes = await asyncio.gather(*(_run_subtask(t) for t in wave))
            seen_chunk_ids = {c.chunk_id for c in chunks}
            for res, new_chunks, traces in outcomes:
                completed[res.task_id] = res
                tool_traces.extend(traces)
                for c in new_chunks:
                    if c.chunk_id not in seen_chunk_ids:
                        seen_chunk_ids.add(c.chunk_id)
                        chunks.append(c)

            return {
                "completed_results": completed,
                "chunks": chunks,
                "tool_traces": tool_traces,
                "current_wave": [],
            }

        async def validate_outputs(state: AgenticState) -> dict[str, Any]:
            writer = get_stream_writer()
            req = state["request"]
            plan = state["plan"]
            completed = state.get("completed_results") or {}
            retries = int(state.get("validation_retries") or 0)

            if retries >= req.max_validation_retries or not plan.validation_criteria:
                return {"validation_passed": True, "current_wave": []}

            val_start = time.perf_counter()
            writer(
                RouterStreamEvent(
                    event="step_started",
                    route=PipelineRoute.AGENTIC,
                    data={"step": "validation", "attempt": retries + 1},
                )
            )
            try:
                verdict = await router._validate_llm(plan, completed)
            except Exception as exc:
                logger.warning(
                    "Agentic validation call failed (%s: %s); accepting outputs.",
                    type(exc).__name__,
                    exc,
                )
                verdict = _ValidationWire(
                    passed=True,
                    feedback="Validation skipped due to transient error.",
                    corrective_instruction=None,
                )

            writer(
                RouterStreamEvent(
                    event="step_completed",
                    route=PipelineRoute.AGENTIC,
                    data={
                        "step": "validation",
                        "attempt": retries + 1,
                        "passed": verdict.passed,
                        "feedback": verdict.feedback,
                        "latency_ms": (time.perf_counter() - val_start) * 1000,
                    },
                )
            )

            if not verdict.passed and (verdict.corrective_instruction or "").strip():
                next_retry = retries + 1
                fix_task = SubTask(
                    task_id=f"fix_{next_retry}",
                    title=f"Validation fix #{next_retry}",
                    instruction=(verdict.corrective_instruction or "").strip(),
                    task_type="research",
                )
                updated_plan = plan.model_copy(
                    update={"subtasks": [*plan.subtasks, fix_task]}
                )
                return {
                    "plan": updated_plan,
                    "validation_passed": False,
                    "validation_retries": next_retry,
                    "current_wave": [fix_task],
                }

            return {
                "validation_passed": verdict.passed,
                "current_wave": [],
            }

        def route_after_validate(
            state: AgenticState,
        ) -> Literal["execute_wave", "synthesize_final"]:
            if state.get("current_wave"):
                return "execute_wave"
            return "synthesize_final"

        async def synthesize_final(state: AgenticState) -> dict[str, Any]:
            writer = get_stream_writer()
            req = state["request"]
            plan = state["plan"]
            completed = state.get("completed_results") or {}
            chunks = list(state.get("chunks") or [])
            tool_traces = list(state.get("tool_traces") or [])
            route_start = float(state.get("route_start") or time.perf_counter())

            sys_sections = [_SYNTHESIS_SYSTEM_PROMPT]
            if req.custom_instructions and req.custom_instructions.strip():
                sys_sections.append(
                    f"### Custom Instructions\n{req.custom_instructions.strip()}"
                )
            proxy_req = SingleStepRequest(
                query=req.query or plan.goal,
                memory_context=req.memory_context,
            )
            mem_block = SingleStepRouter._format_memory_section(proxy_req)
            if mem_block:
                sys_sections.append(f"## Conversation Memory\n{mem_block}")
            chunks_block = SingleStepRouter._format_chunks_section(chunks)
            if chunks_block:
                sys_sections.append(chunks_block)

            results_block = "\n\n".join(
                f"### {r.title} ({r.task_id}) [{r.status}]\n"
                f"{r.output or (f'Error: {r.error}' if r.error else '(no output)')}"
                for r in completed.values()
            )
            messages = [
                {"role": "system", "content": "\n\n".join(sys_sections)},
                {
                    "role": "user",
                    "content": (
                        f"Goal: {plan.goal}\n\nCompleted Subtask Outputs:\n"
                        f"{results_block or '(none)'}"
                    ),
                },
            ]

            answer_parts: list[str] = []
            try:
                stream = await router._synthesis_stream(messages=messages)
                async for chunk in stream:
                    choices = getattr(chunk, "choices", None) or []
                    if not choices:
                        continue
                    delta = getattr(choices[0], "delta", None)
                    content_delta = getattr(delta, "content", None) if delta else None
                    if content_delta:
                        answer_parts.append(content_delta)
                        writer(
                            RouterStreamEvent(
                                event="token",
                                route=PipelineRoute.AGENTIC,
                                data={"delta": content_delta},
                            )
                        )
            except Exception as exc:
                logger.error(
                    "Agentic final synthesis failed (%s: %s).",
                    type(exc).__name__,
                    exc,
                )
                writer(
                    RouterStreamEvent(
                        event="error",
                        route=PipelineRoute.AGENTIC,
                        data={"message": f"Synthesis error: {type(exc).__name__}"},
                    )
                )

            citations = _chunks_to_citations(chunks)
            if citations:
                writer(
                    RouterStreamEvent(
                        event="citations",
                        route=PipelineRoute.AGENTIC,
                        data={
                            "citations": [c.model_dump(mode="json") for c in citations]
                        },
                    )
                )

            final_answer = "".join(answer_parts).strip()
            if not final_answer:
                final_answer = (
                    results_block[:1500]
                    if results_block
                    else "The agentic workflow finished with no output."
                )
                writer(
                    RouterStreamEvent(
                        event="token",
                        route=PipelineRoute.AGENTIC,
                        data={"delta": final_answer},
                    )
                )

            response = AgenticResponse(
                route=PipelineRoute.AGENTIC,
                status="completed",
                model_answer=final_answer,
                plan=plan,
                task_results=list(completed.values()),
                pending_hil=None,
                citations=citations,
                tool_calls=tool_traces,
                validation_passed=bool(state.get("validation_passed", True)),
                validation_retries=int(state.get("validation_retries") or 0),
                model_name=router.model_name,
                latency_ms=(time.perf_counter() - route_start) * 1000,
            )
            writer(
                RouterStreamEvent(
                    event="done",
                    route=PipelineRoute.AGENTIC,
                    data=response.model_dump(mode="json"),
                )
            )
            return {"response": response}

        graph = StateGraph(AgenticState)
        graph.add_node("discover_tools", discover_tools)
        graph.add_node("plan_tasks", plan_tasks)
        graph.add_node("finalize_clarification", finalize_clarification)
        graph.add_node("handle_hil_resume", handle_hil_resume)
        graph.add_node("select_next_wave", select_next_wave)
        graph.add_node("pause_for_hil", pause_for_hil)
        graph.add_node("execute_wave", execute_wave)
        graph.add_node("validate_outputs", validate_outputs)
        graph.add_node("synthesize_final", synthesize_final)

        graph.add_conditional_edges(
            START,
            entry_router,
            {
                "handle_hil_resume": "handle_hil_resume",
                "discover_tools": "discover_tools",
            },
        )
        graph.add_edge("discover_tools", "plan_tasks")
        graph.add_conditional_edges(
            "plan_tasks",
            route_after_plan,
            {
                "finalize_clarification": "finalize_clarification",
                "select_next_wave": "select_next_wave",
            },
        )
        graph.add_edge("finalize_clarification", END)
        graph.add_conditional_edges(
            "handle_hil_resume",
            route_after_hil_resume,
            {
                "select_next_wave": "select_next_wave",
                "synthesize_final": "synthesize_final",
            },
        )
        graph.add_conditional_edges(
            "select_next_wave",
            route_after_select_wave,
            {
                "pause_for_hil": "pause_for_hil",
                "execute_wave": "execute_wave",
                "validate_outputs": "validate_outputs",
            },
        )
        graph.add_edge("pause_for_hil", END)
        graph.add_edge("execute_wave", "select_next_wave")
        graph.add_conditional_edges(
            "validate_outputs",
            route_after_validate,
            {
                "execute_wave": "execute_wave",
                "synthesize_final": "synthesize_final",
            },
        )
        graph.add_edge("synthesize_final", END)

        return graph.compile()

    async def stream(
        self,
        request: AgenticRequest,
    ) -> AsyncIterator[RouterStreamEvent]:
        """Execute the compiled Agentic LangGraph and yield typed `RouterStreamEvent` events."""
        route_start = time.perf_counter()
        scope = ToolRequestScope(
            user_id=request.user_id,
            thread_id=request.thread_id,
            document_ids=request.document_ids,
        )
        scope.register_chunks(request.chunks)
        initial_state: AgenticState = {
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
                    route_tag=_AGENTIC_TAG,
                    allowed_tool_names=request.allowed_tool_names,
                    approval_required_tools=request.approval_required_tools,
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

    async def run(self, request: AgenticRequest) -> AgenticResponse:
        """Non-streaming convenience wrapper consuming `stream(request)` into `AgenticResponse`."""
        done_payload: dict[str, Any] | None = None
        async for event in self.stream(request):
            if event.event == "done":
                done_payload = event.data

        if done_payload is None:
            return AgenticResponse(
                route=PipelineRoute.AGENTIC,
                status="completed",
                model_answer="The agentic workflow did not produce a final response.",
                model_name=self.model_name,
                latency_ms=0.0,
            )
        return AgenticResponse.model_validate(done_payload)


__all__ = ["AgenticState", "AgenticRouter"]
