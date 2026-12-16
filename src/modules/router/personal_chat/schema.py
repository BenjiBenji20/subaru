from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel, Field, field_validator

from core.settings import settings
from modules.mcp_server.resources.registry.schema import ResolvedToolEntry
from modules.mcp_server.tool_retrieval.schema import ToolCatalogItem
from modules.model_memory.personal_chat.schema import (
    MemoryReadContext,
    MemoryTurnSummary,
)
from modules.rag.retriever.schema import RetrievedChunk
from shares.route_enums import PipelineRoute

RouterEventType = Literal[
    "route_selected",
    "step_started",
    "step_completed",
    "token",
    "citations",
    "document_updated",
    "hil_required",
    "done",
    "error",
]


class TurnPointer(BaseModel):
    """Compact pointer to a semantically relevant past turn from conversation memory.

    Gives the model a 1-2 sentence preview alongside the turn_id so it can decide
    whether the summary is already enough or whether to call `inspect_prev_turns`
    for exact wording, numbers, or code from that turn.
    """

    turn_id: str = Field(
        description="Unique turn identifier passed to inspect_prev_turns if full details are needed."
    )
    summary: str = Field(
        description="Compact 1-2 sentence summary of what happened in that past turn."
    )
    turn_index: int | None = Field(
        default=None,
        ge=1,
        description="Optional chronological turn number in the thread to help disambiguate recency.",
    )
    score: float | None = Field(
        default=None,
        description="Optional semantic similarity score from Qdrant conversation_memory lookup.",
    )


# ===========================================================================================
# ROUTER PIPELINE MODELS (CLASSIFIER + SHARED STREAM ENVELOPE)
# ===========================================================================================


class RoutingRequest(BaseModel):
    """Input to `QueryRouter.classify` for selecting the lightest capable PipelineRoute."""

    query: str = Field(default="", description="Incoming user message.")
    has_pending_hil: bool = Field(
        default=False,
        description="True when the conversation has an active waiting_hil run (bypasses greetings).",
    )
    focus_topic_title: str | None = Field(
        default=None,
        description="Optional title of the active focus Topic Brief for follow-up awareness.",
    )
    recent_turn_hints: list[str] = Field(
        default_factory=list,
        max_length=3,
        description="Optional 1-3 compact recent turn hints to disambiguate short follow-ups.",
    )
    has_pinned_documents: bool = Field(
        default=False,
        description="True when the folder or conversation has pinned RAG documents in scope.",
    )

    @field_validator("query")
    @classmethod
    def strip_query(cls, value: str) -> str:
        return value.strip()


class RoutingDecision(BaseModel):
    """Validated classification output from `QueryRouter.classify`."""

    route: PipelineRoute = Field(description="Selected execution pipeline tier.")
    confidence: float = Field(
        ge=0.0,
        le=1.0,
        description="Clamped confidence score in [0.0, 1.0].",
    )
    reason: str = Field(description="Concise rationale or fast-path/fallback label.")
    needs_clarification: bool = Field(
        default=False,
        description="True when the request appears ambiguous and may need user clarification.",
    )
    fallback_used: bool = Field(
        default=False,
        description="True when asymmetric confidence gate or runtime error escalated to single_step.",
    )
    latency_ms: float = Field(
        default=0.0,
        ge=0.0,
        description="Classification execution time in milliseconds.",
    )


class RouterStreamEvent(BaseModel):
    """Typed async event envelope yielded by router pipelines for FastAPI SSE streaming."""

    event: RouterEventType = Field(description="SSE event type name.")
    route: PipelineRoute | None = Field(
        default=None,
        description="Pipeline route emitting this event.",
    )
    data: dict[str, Any] = Field(
        default_factory=dict,
        description="JSON-serializable event payload.",
    )


# ===========================================================================================
# SNAPSHOT MODELS (2-3 RECENT TURNS MEMORY ONLY)
# ===========================================================================================


class SnapshotRequest(BaseModel):
    """Fast direct-reply request capped to 2-3 recent turns of lightweight memory."""

    query: str | None = Field(default=None, description="User message.")
    conversation_summary: str | None = Field(
        default=None,
        description="Optional compact focus brief / conversation summary of the thread.",
    )
    prev_turn_summaries: list[str] = Field(
        default_factory=list,
        max_length=3,
        description="Up to 3 previous turn summaries (oldest first).",
    )
    recent_turns: list[MemoryTurnSummary] = Field(
        default_factory=list,
        max_length=3,
        description="Optional up to 3 recent turns directly from MemoryReadContext.recent_turns.",
    )
    custom_instructions: str | None = Field(
        default=None,
        description="Optional Folder + Conversation custom instructions.",
    )

    @field_validator("query")
    @classmethod
    def clean_query(cls, q: str | None) -> str | None:
        if q is None:
            return None
        cleaned = q.strip()
        return cleaned if cleaned else None


class SnapshotResponse(BaseModel):
    """Holding supershort, fast model response."""

    route: PipelineRoute = Field(
        default=PipelineRoute.SNAPSHOT,
        description="Pipeline route that produced this response.",
    )
    model_answer: str | None = Field(default=None, description="Concise direct reply.")
    model_name: str | None = Field(
        default_factory=lambda: settings.MAIN_LLM_MODEL_NAME,
        description="Model used.",
    )
    latency_ms: float = Field(description="Execution time in ms.")


# ===========================================================================================
# SINGLE STEP MODELS (FULL MEMORY CONTEXT + HYBRID RAG + 5 READ-ONLY MCP TOOLS)
# ===========================================================================================


class Citation(BaseModel):
    """Lightweight grounding reference pointing back to a retrieved chunk."""

    chunk_id: UUID = Field(description="Chunk ID that supported the answer.")
    document_id: UUID | None = Field(default=None, description="Parent document ID.")
    source: str | None = Field(default=None, description="Document source URI or filename.")
    page: int | None = Field(default=None, description="Page or sheet number.")
    path: str | None = Field(default=None, description="Section hierarchy path.")
    chunk_type: str = Field(default="text", description="Chunk type: text | table | image | code.")
    score: float | None = Field(default=None, description="Reranker or fusion score.")


class ToolCallTrace(BaseModel):
    """Minimal execution trace for a precision tool call made during single-step synthesis."""

    tool_name: str = Field(description="MCP tool name invoked by the model.")
    arguments: dict[str, Any] = Field(default_factory=dict, description="Arguments passed to the tool.")
    success: bool = Field(description="Whether the tool call completed without error.")
    latency_ms: float = Field(description="Tool execution time in milliseconds.")
    error: str | None = Field(default=None, description="Error message if the tool call failed.")


class SingleStepRequest(BaseModel):
    """Input payload for the single-step grounded RAG + MemoryReadContext + precision tools route."""

    query: str = Field(description="User message to answer.")
    user_id: UUID | None = Field(
        default=None,
        description="Owning user ID used to scope retrieval and MCP tool execution.",
    )
    thread_id: str | None = Field(
        default=None,
        description="Active conversation thread ID used to scope previous turn inspection.",
    )
    chunks: list[RetrievedChunk] = Field(
        default_factory=list,
        description="Optional pre-hydrated, reranked document chunks (skips internal retrieval when set).",
    )
    memory_context: MemoryReadContext | None = Field(
        default=None,
        description="Full Topic Bucket memory context from PersonalMemoryService.read_context.",
    )
    custom_instructions: str | None = Field(
        default=None,
        description="Optional Folder + Conversation custom instructions.",
    )
    conversation_summary: str | None = Field(
        default=None,
        description="Legacy fallback rolling summary used only when memory_context is None.",
    )
    prev_turn_summaries: list[str] = Field(
        default_factory=list,
        max_length=3,
        description="Legacy fallback up to 3 previous summarized turns when memory_context is None.",
    )
    relevant_turns: list[TurnPointer] = Field(
        default_factory=list,
        max_length=5,
        description="Legacy fallback compact turn pointers when memory_context is None.",
    )
    document_ids: list[UUID] | None = Field(
        default=None,
        description="Optional pinned document ID scope enforced during retrieval & MCP expansion.",
    )
    allowed_tool_names: set[str] | None = Field(
        default=None,
        description="Optional user policy allowlist intersecting single_step MCP tools.",
    )
    resolved_tools: list[ToolCatalogItem | ResolvedToolEntry] | None = Field(
        default=None,
        description="Optional post-RBAC tool catalog resolved via MCPRegistryService.resolve_user_tools().",
    )
    max_tool_calls: int = Field(
        default=3,
        ge=0,
        le=5,
        description="Maximum precision tool calls allowed before forcing final synthesis.",
    )

    @field_validator("query")
    @classmethod
    def clean_query(cls, q: str) -> str:
        cleaned = q.strip()
        if not cleaned:
            raise ValueError("query must not be empty.")
        return cleaned


class SingleStepResponse(BaseModel):
    """Grounded response produced by the single-step route."""

    route: PipelineRoute = Field(
        default=PipelineRoute.SINGLE_STEP,
        description="Pipeline route that produced this response.",
    )
    model_answer: str = Field(description="Final grounded answer returned to the user.")
    grounded: bool = Field(
        default=True,
        description="False when retrieved evidence was empty/weak and the model responded cautiously.",
    )
    citations: list[Citation] = Field(
        default_factory=list,
        description="Retrieved chunks that grounded the answer.",
    )
    tool_calls: list[ToolCallTrace] = Field(
        default_factory=list,
        description="Precision MCP tool calls executed during this turn.",
    )
    model_name: str = Field(
        default_factory=lambda: settings.MAIN_LLM_MODEL_NAME,
        description="Main LLM model used for synthesis.",
    )
    latency_ms: float = Field(description="Total route execution time in milliseconds.")


# ===========================================================================================
# MULTI-STEP MODELS (SEQUENTIAL RAG + EXTENDED TOOLS + FULL MEMORY CONTEXT)
# ===========================================================================================


class MultiStepStepLog(BaseModel):
    """Structured execution log entry for one sequential step in the multi-step route."""

    step_number: int = Field(ge=1, description="1-based chronological step number.")
    step_type: Literal["plan_subqueries", "retrieval", "tool_call", "synthesis"] = Field(
        description="Category of sequential step executed."
    )
    detail: str = Field(description="Concise summary of what the step did.")
    tool_name: str | None = Field(
        default=None,
        description="MCP tool name when step_type is 'tool_call'.",
    )
    success: bool = Field(default=True, description="Whether the step succeeded.")
    latency_ms: float = Field(default=0.0, ge=0.0, description="Step execution time in ms.")
    error: str | None = Field(default=None, description="Error string if the step failed.")


class MultiStepRequest(BaseModel):
    """Input payload for the synchronous sequential multi-step route."""

    query: str = Field(description="User message requiring multi-doc or iterative investigation.")
    user_id: UUID | None = Field(
        default=None,
        description="Owning user ID used to scope per-user RAG retrieval and MCP tool calls.",
    )
    thread_id: str | None = Field(
        default=None,
        description="Active conversation thread ID used to isolate turn memory lookups.",
    )
    chunks: list[RetrievedChunk] = Field(
        default_factory=list,
        description="Optional pre-hydrated chunks (skips sub-query planning & retrieval when set).",
    )
    memory_context: MemoryReadContext | None = Field(
        default=None,
        description="Full Topic Bucket memory context from PersonalMemoryService.read_context.",
    )
    custom_instructions: str | None = Field(
        default=None,
        description="Optional Folder + Conversation custom instructions.",
    )
    document_ids: list[UUID] | None = Field(
        default=None,
        description="Optional pinned document ID allowlist enforced during retrieval & expansion.",
    )
    allowed_tool_names: set[str] | None = Field(
        default=None,
        description="Optional user policy allowlist intersecting multi_step MCP tools.",
    )
    resolved_tools: list[ToolCatalogItem | ResolvedToolEntry] | None = Field(
        default=None,
        description="Optional post-RBAC tool catalog resolved via MCPRegistryService.resolve_user_tools().",
    )
    max_steps: int = Field(
        default=6,
        ge=1,
        le=10,
        description="Maximum sequential tool/reasoning steps before forcing final synthesis.",
    )
    per_step_timeout_sec: float = Field(
        default=20.0,
        ge=1.0,
        le=120.0,
        description="Maximum seconds allowed for a single tool invocation.",
    )

    @field_validator("query")
    @classmethod
    def clean_query(cls, q: str) -> str:
        cleaned = q.strip()
        if not cleaned:
            raise ValueError("query must not be empty.")
        return cleaned


class MultiStepResponse(BaseModel):
    """Grounded multi-source response produced by the multi-step route."""

    route: PipelineRoute = Field(
        default=PipelineRoute.MULTI_STEP,
        description="Pipeline route that produced this response.",
    )
    model_answer: str = Field(description="Final synthesized multi-source answer.")
    grounded: bool = Field(
        default=True,
        description="False when retrieved evidence was empty and the model responded cautiously.",
    )
    sub_queries: list[str] = Field(
        default_factory=list,
        description="Decomposed search sub-queries executed during initial retrieval.",
    )
    steps: list[MultiStepStepLog] = Field(
        default_factory=list,
        description="Ordered log of sequential steps executed.",
    )
    citations: list[Citation] = Field(
        default_factory=list,
        description="Deduplicated retrieved chunks supporting the answer.",
    )
    tool_calls: list[ToolCallTrace] = Field(
        default_factory=list,
        description="MCP tool calls executed across sequential steps.",
    )
    model_name: str = Field(
        default_factory=lambda: settings.MAIN_LLM_MODEL_NAME,
        description="Main LLM model used for synthesis.",
    )
    latency_ms: float = Field(description="Total route execution time in milliseconds.")


# ===========================================================================================
# TOP-LEVEL ROUTER ORCHESTRATION DISPATCH REQUEST
# ===========================================================================================


class RouterDispatchRequest(BaseModel):
    """Unified input to `QueryRouter`'s compiled LangGraph classify-and-dispatch flow."""

    query: str = Field(default="", description="Incoming user message.")
    user_id: UUID | None = Field(
        default=None,
        description="Owning user UUID for memory read, RAG collection, and MCP tool scoping.",
    )
    thread_id: str | None = Field(
        default=None,
        description="Active conversation UUID string for memory read and turn inspection.",
    )
    has_pending_hil: bool = Field(
        default=False,
        description="True when conversation has an active waiting_hil run (bypasses greetings).",
    )
    focus_topic_title: str | None = Field(
        default=None,
        description="Optional active focus topic title for classification follow-up awareness.",
    )
    recent_turn_hints: list[str] = Field(
        default_factory=list,
        max_length=3,
        description="Optional 1-3 compact recent turn hints for classifier context.",
    )
    memory_context: MemoryReadContext | None = Field(
        default=None,
        description="Optional pre-fetched MemoryReadContext (skips internal memory read when set).",
    )
    custom_instructions: str | None = Field(
        default=None,
        description="Optional Folder + Conversation custom instructions.",
    )
    document_ids: list[UUID] | None = Field(
        default=None,
        description="Optional pinned RAG document IDs in scope.",
    )
    chunks: list[RetrievedChunk] = Field(
        default_factory=list,
        description="Optional pre-hydrated chunks forwarded to retrieval routes.",
    )
    allowed_tool_names: set[str] | None = Field(
        default=None,
        description="Optional user MCP tool policy allowlist.",
    )
    resolved_tools: list[ToolCatalogItem | ResolvedToolEntry] | None = Field(
        default=None,
        description="Optional post-RBAC tool catalog resolved via MCPRegistryService.resolve_user_tools().",
    )
    max_tool_calls: int = Field(
        default=3,
        ge=0,
        le=5,
        description="Tool call ceiling when dispatched to single_step.",
    )
    max_steps: int = Field(
        default=6,
        ge=1,
        le=10,
        description="Sequential step ceiling when dispatched to multi_step.",
    )
    per_step_timeout_sec: float = Field(
        default=20.0,
        ge=1.0,
        le=120.0,
        description="Per-tool timeout in seconds when dispatched to multi_step.",
    )
    approval_required_tools: set[str] = Field(
        default_factory=set,
        description="Tool names flagged requires_approval in mcp.user_tool_policies (enforced in agentic).",
    )
    checkpoint_state: dict[str, Any] | None = Field(
        default=None,
        description="Persisted HILCheckpoint JSON from agent.agent_runs when resuming a paused HIL run.",
    )
    hil_decision: "HILResumeDecision | None" = Field(
        default=None,
        description="User's approve/reject decision when resuming a paused HIL run.",
    )

    @field_validator("query")
    @classmethod
    def strip_query(cls, value: str) -> str:
        return value.strip()


# ===========================================================================================
# AGENTIC MODELS (PLANNER, PARALLEL WORKERS, HIL CHECKPOINTS, VALIDATION)
# ===========================================================================================


class SubTask(BaseModel):
    """Single planned work unit inside an AgenticPlan DAG."""

    task_id: str = Field(min_length=1, max_length=64, description="Unique subtask ID in plan.")
    title: str = Field(min_length=1, max_length=200, description="Short human-readable task title.")
    instruction: str = Field(min_length=1, description="Concrete execution directive for the worker.")
    task_type: Literal["research", "tool_action", "document_edit"] = Field(
        default="research",
        description="Worker execution mode.",
    )
    depends_on: list[str] = Field(
        default_factory=list,
        description="Task IDs that must complete before this subtask runs.",
    )
    tool_name: str | None = Field(
        default=None,
        description="Optional MCP tool name when task_type is 'tool_action'.",
    )
    tool_arguments: dict[str, Any] = Field(
        default_factory=dict,
        description="Structured arguments for tool_action or document_edit metadata.",
    )
    requires_approval: bool = Field(
        default=False,
        description="True when this subtask must pause for Human-in-the-Loop approval.",
    )


class AgenticPlan(BaseModel):
    """Structured task graph produced by the AgenticRouter planner stage."""

    goal: str = Field(min_length=1, description="Overall user objective.")
    needs_clarification: bool = Field(
        default=False,
        description="True when required parameters are missing and the user must clarify first.",
    )
    clarification_question: str | None = Field(
        default=None,
        description="Clarifying question returned to the user when needs_clarification is True.",
    )
    subtasks: list[SubTask] = Field(
        default_factory=list,
        max_length=8,
        description="Ordered/dependency-linked subtasks (max 8).",
    )
    validation_criteria: list[str] = Field(
        default_factory=list,
        description="Checklist criteria verified by validate_outputs before final delivery.",
    )


class SubTaskResult(BaseModel):
    """Execution outcome of a single SubTask worker."""

    task_id: str = Field(description="Completed SubTask ID.")
    title: str = Field(description="SubTask title.")
    status: Literal["succeeded", "failed", "rejected", "skipped"] = Field(
        default="succeeded",
        description="Terminal outcome of this subtask.",
    )
    output: str = Field(default="", description="Compact worker output / findings.")
    tool_calls: list[ToolCallTrace] = Field(
        default_factory=list,
        description="Tool calls made while executing this subtask.",
    )
    error: str | None = Field(default=None, description="Error or rejection reason if not succeeded.")


class HILCheckpoint(BaseModel):
    """Serializable checkpoint stored in `agent.agent_runs.checkpoint_state` on HIL pause."""

    action_type: str = Field(description="Category of gated action (e.g. 'mcp_tool_call').")
    action_summary: str = Field(description="Human-readable summary shown in the approval prompt.")
    task_id: str = Field(description="Paused SubTask ID awaiting approval.")
    tool_name: str = Field(description="Gated MCP tool name.")
    proposed_payload: dict[str, Any] = Field(
        default_factory=dict,
        description="Exact tool arguments proposed for human review.",
    )
    plan: AgenticPlan = Field(description="Full active plan preserved across pause/resume.")
    completed_results: dict[str, SubTaskResult] = Field(
        default_factory=dict,
        description="Already-finished subtask outputs so resumed runs skip completed waves.",
    )
    validation_retries: int = Field(default=0, ge=0)


class HILResumeDecision(BaseModel):
    """User's approval or rejection payload passed when resuming a waiting_hil run."""

    approved: bool = Field(description="True to execute the paused action, False to reject it.")
    user_feedback: str | None = Field(
        default=None,
        description="Optional user guidance or reason for rejection.",
    )


class AgenticRequest(BaseModel):
    """Input payload for the autonomous AgenticRouter LangGraph pipeline."""

    query: str = Field(default="", description="User prompt or resume message.")
    user_id: UUID | None = Field(
        default=None,
        description="Owning user UUID for RAG collection and MCP tool scoping.",
    )
    thread_id: str | None = Field(
        default=None,
        description="Active conversation UUID string.",
    )
    memory_context: MemoryReadContext | None = Field(
        default=None,
        description="Full Topic Bucket memory context from PersonalMemoryService.read_context.",
    )
    custom_instructions: str | None = Field(
        default=None,
        description="Optional Folder + Conversation custom instructions.",
    )
    document_ids: list[UUID] | None = Field(
        default=None,
        description="Optional pinned RAG document IDs in scope.",
    )
    chunks: list[RetrievedChunk] = Field(
        default_factory=list,
        description="Optional pre-hydrated chunks available to research workers.",
    )
    allowed_tool_names: set[str] | None = Field(
        default=None,
        description="Optional user MCP tool policy allowlist.",
    )
    resolved_tools: list[ToolCatalogItem | ResolvedToolEntry] | None = Field(
        default=None,
        description="Optional post-RBAC tool catalog resolved via MCPRegistryService.resolve_user_tools().",
    )
    approval_required_tools: set[str] = Field(
        default_factory=set,
        description="Server-enforced tool names requiring HIL approval (from mcp.user_tool_policies).",
    )
    checkpoint_state: dict[str, Any] | None = Field(
        default=None,
        description="Serialized HILCheckpoint JSON when resuming a waiting_hil run.",
    )
    hil_decision: HILResumeDecision | None = Field(
        default=None,
        description="User approval/rejection decision when resuming a waiting_hil run.",
    )
    max_parallel_workers: int = Field(
        default=3,
        ge=1,
        le=5,
        description="Concurrency cap (asyncio.Semaphore) for parallel wave execution.",
    )
    max_validation_retries: int = Field(
        default=2,
        ge=0,
        le=3,
        description="Maximum validation-and-fix loops before forcing final synthesis.",
    )
    per_step_timeout_sec: float = Field(
        default=25.0,
        ge=1.0,
        le=120.0,
        description="Timeout in seconds for a single worker tool call.",
    )

    @field_validator("query")
    @classmethod
    def strip_agentic_query(cls, value: str) -> str:
        return value.strip()


class AgenticResponse(BaseModel):
    """Structured final or HIL-paused response produced by the agentic route."""

    route: PipelineRoute = Field(
        default=PipelineRoute.AGENTIC,
        description="Pipeline route that produced this response.",
    )
    status: Literal["completed", "waiting_hil", "clarification_needed"] = Field(
        default="completed",
        description="completed | waiting_hil (caller must NOT record memory yet) | clarification_needed.",
    )
    model_answer: str = Field(description="Final deliverable, clarification prompt, or HIL approval prompt.")
    plan: AgenticPlan | None = Field(default=None, description="Executed or paused AgenticPlan.")
    task_results: list[SubTaskResult] = Field(
        default_factory=list,
        description="Subtask execution results in completion order.",
    )
    pending_hil: HILCheckpoint | None = Field(
        default=None,
        description="Populated when status == 'waiting_hil' for persistence in agent.hil_approvals.",
    )
    citations: list[Citation] = Field(
        default_factory=list,
        description="Deduplicated retrieved chunks supporting the final output.",
    )
    tool_calls: list[ToolCallTrace] = Field(
        default_factory=list,
        description="All MCP tool calls executed during this run.",
    )
    validation_passed: bool = Field(
        default=True,
        description="True when deliverables passed validation criteria.",
    )
    validation_retries: int = Field(
        default=0,
        ge=0,
        description="Number of validation-and-fix retries performed.",
    )
    model_name: str = Field(
        default_factory=lambda: settings.MAIN_LLM_MODEL_NAME,
        description="Main LLM model used for orchestration.",
    )
    latency_ms: float = Field(description="Total route execution time in milliseconds.")


# ===========================================================================================
# UNIVERSAL CHILD LABOURER (DYNAMIC REACT WORKER) DTOs
# ===========================================================================================


class ChildLabourerObservation(BaseModel):
    """Single observed outcome from an action or tool execution inside ChildLabourer."""

    cycle: int = Field(ge=1, description="1-based ReAct cycle number.")
    action_type: Literal["tool_call", "reasoning", "hil_rejected"] = Field(
        default="tool_call",
        description="Category of observed action.",
    )
    tool_name: str | None = Field(
        default=None,
        description="MCP tool name executed (None for pure reasoning steps).",
    )
    arguments: dict[str, Any] = Field(
        default_factory=dict,
        description="Arguments passed to the tool.",
    )
    success: bool = Field(default=True, description="Whether the action succeeded.")
    output: str = Field(default="", description="Compact serialized tool output or reasoning.")
    error: str | None = Field(default=None, description="Error or rejection reason if failed.")


class ChildLabourerInput(BaseModel):
    """Tool-agnostic task contract passed into the universal `ChildLabourer` subgraph."""

    task_id: str = Field(
        default="task_1",
        min_length=1,
        max_length=64,
        description="Unique actor/task identifier used for tracing and StagnationTracker isolation.",
    )
    title: str = Field(
        default="Execute task",
        min_length=1,
        max_length=200,
        description="Short human-readable task title.",
    )
    goal: str = Field(
        min_length=1,
        description="Primary objective the ChildLabourer must accomplish and verify.",
    )
    instruction: str = Field(
        min_length=1,
        description="Detailed execution directive or user prompt for this task.",
    )
    acceptance_criteria: list[str] = Field(
        default_factory=list,
        description="Concrete criteria checked during the Verify phase before completion.",
    )
    tool_hints: list[str] = Field(
        default_factory=list,
        description="Optional initial capability hints (e.g. from Supervisor) to seed discovery.",
    )
    prior_context: str | None = Field(
        default=None,
        description="Optional upstream findings from earlier waves or prior turns.",
    )
    route: PipelineRoute = Field(
        default=PipelineRoute.AGENTIC,
        description="Owning route label used on emitted RouterStreamEvent envelopes.",
    )
    user_id: UUID | None = Field(
        default=None,
        description="Owning user UUID for RAG/MCP tenant scoping.",
    )
    thread_id: str | None = Field(
        default=None,
        description="Conversation thread ID for turn memory scoping.",
    )
    document_ids: list[UUID] | None = Field(
        default=None,
        description="Optional pinned RAG document IDs in scope.",
    )
    memory_context: MemoryReadContext | None = Field(
        default=None,
        description="Optional Topic Bucket conversation memory context.",
    )
    custom_instructions: str | None = Field(
        default=None,
        description="Optional Folder + Conversation custom instructions.",
    )
    initial_chunks: list[RetrievedChunk] = Field(
        default_factory=list,
        description="Optional pre-hydrated document chunks seeding this worker.",
    )
    enable_hil: bool = Field(
        default=True,
        description="When True, HIL-flagged tools trigger native LangGraph interrupt().",
    )
    approval_required_tools: set[str] = Field(
        default_factory=set,
        description="Tool names requiring human approval before execution.",
    )
    per_step_timeout_sec: float = Field(
        default=25.0,
        ge=1.0,
        le=120.0,
        description="Timeout in seconds for a single MCP tool invocation.",
    )
    soft_cycle_checkpoint: int = Field(
        default_factory=lambda: settings.AGENT_SOFT_CYCLE_CHECKPOINT,
        ge=1,
        description="Resumable soft cycle checkpoint threshold (replaces hard tool caps).",
    )
    raise_on_connection_error: bool = Field(
        default=True,
        description=(
            "When True, MCP transport/connection errors propagate so LangGraph checkpoints "
            "preserve state for exact-node resume once the outage resolves."
        ),
    )


class ChildLabourerOutput(BaseModel):
    """Structured verified outcome returned by a `ChildLabourer` execution."""

    task_id: str = Field(description="Completed task ID.")
    title: str = Field(description="Completed task title.")
    status: Literal["succeeded", "blocked", "failed"] = Field(
        default="succeeded",
        description="Terminal outcome of this ChildLabourer run.",
    )
    output: str = Field(default="", description="Verified answer or work deliverable.")
    blocker_reason: str | None = Field(
        default=None,
        description="Structured explanation when status is 'blocked' or 'failed'.",
    )
    verification_passed: bool = Field(
        default=True,
        description="True when the Verify node confirmed acceptance criteria were met.",
    )
    verification_feedback: str | None = Field(
        default=None,
        description="Concise summary from the final Verify check.",
    )
    cycles_used: int = Field(default=0, ge=0, description="Number of ReAct cycles executed.")
    tool_calls: list[ToolCallTrace] = Field(
        default_factory=list,
        description="All MCP tool calls executed by this ChildLabourer.",
    )
    observations: list[ChildLabourerObservation] = Field(
        default_factory=list,
        description="Chronological observed action outcomes.",
    )
    citations: list[Citation] = Field(
        default_factory=list,
        description="Deduplicated document citations gathered during execution.",
    )
    chunks: list[RetrievedChunk] = Field(
        default_factory=list,
        description="Hydrated chunks collected during execution.",
    )
    latency_ms: float = Field(default=0.0, ge=0.0, description="Total worker execution time in ms.")


RouterDispatchRequest.model_rebuild()
