from enum import Enum
from typing import Any

from pydantic import BaseModel, Field, field_validator
from core.settings import settings
from uuid import UUID
from modules.rag.retriever.schema import RetrievedChunk


class PipelineRoute(str, Enum):
    SNAPSHOT = "snapshot"
    SINGLE_STEP = "single_step"
    MULTI_STEP = "multi_step"
    AGENTIC = "agentic"
    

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
# ROUTER PIPELINE MODELS
# ===========================================================================================



# ===========================================================================================
# SNAPSHOT MODELS
# ===========================================================================================
class SnapshotRequest(BaseModel):
    """For fast super short conversation only such as greetings, rephrasing, basic questions and tasks, obvious, and simple math."""
    query: str | None = Field(default=None, description="User message.")
    conversation_summary: str | None = Field(default=None, description="Optional conversation summary of the thread.")
    prev_turn_summaries: list[str] = Field(
        default_factory=list,
        max_length=2,
        description="Up to 2 previous summarised turns (oldest first).",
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
# SINGLE STEP MODELS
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
    """Input payload for the single-step grounded RAG + precision tools route."""
    query: str = Field(description="User message to answer.")
    user_id: UUID | None = Field(
        default=None,
        description="Owning user ID used to scope retrieval to this user's documents.",
    )
    thread_id: str | None = Field(
        default=None,
        description="Active conversation thread ID used to scope previous turn inspection.",
    )
    chunks: list[RetrievedChunk] = Field(
        default_factory=list,
        description="Hydrated, reranked document chunks passed into the route.",
    )
    conversation_summary: str | None = Field(
        default=None,
        description="Optional rolling summary of the conversation thread.",
    )
    prev_turn_summaries: list[str] = Field(
        default_factory=list,
        max_length=2,
        description="Up to 2 previous summarized turns (oldest first).",
    )
    relevant_turns: list[TurnPointer] = Field(
        default_factory=list,
        max_length=5,
        description="Compact pointers (turn_id + 1-2 sentence summary) to relevant past turns for on-demand inspection.",
    )
    document_ids: list[UUID] | None = Field(
        default=None,
        description="Optional document ID scope enforced when expanding/re-retrieving chunks.",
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
