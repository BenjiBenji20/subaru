from datetime import datetime, timezone
from decimal import Decimal
from enum import Enum as PyEnum
from typing import Any, TYPE_CHECKING
from uuid import UUID

from sqlalchemy import (
    CheckConstraint,
    DateTime,
    Enum as SAEnum,
    ForeignKey,
    Index,
    Integer,
    Numeric,
    String,
    Text,
    UniqueConstraint,
    desc,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB, UUID as PGUUID
from sqlalchemy.orm import Mapped, mapped_column, relationship

from base.postgres_base import Base, TimestampMixin, uuid_pk
from shares.route_enums import PipelineRoute

if TYPE_CHECKING:
    from modules.mcp_server.model import MCPTool
    from modules.personal_chat.chat.model import Conversation, Message
    from modules.system.authentication.auth_model import User

AGENT_SCHEMA = "agent"


class RunStatus(str, PyEnum):
    """Execution lifecycle status of an AI router run."""

    QUEUED = "queued"
    RUNNING = "running"
    WAITING_HIL = "waiting_hil"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class StepType(str, PyEnum):
    """Category of a discrete step executed within an agent run."""

    RAG_RETRIEVE = "rag_retrieve"
    TOOL_CALL = "tool_call"
    SUBAGENT = "subagent"
    DOCUMENT_EDIT = "document_edit"
    VALIDATION = "validation"


class StepStatus(str, PyEnum):
    """Execution status of an individual agent step."""

    PENDING = "pending"
    RUNNING = "running"
    WAITING_HIL = "waiting_hil"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    SKIPPED = "skipped"


class HILStatus(str, PyEnum):
    """Approval status for a Human-in-the-Loop checkpoint gate."""

    PENDING = "pending"
    APPROVED = "approved"
    REJECTED = "rejected"
    EXPIRED = "expired"


PIPELINE_ROUTE_ENUM = SAEnum(
    PipelineRoute,
    name="pipeline_route_enum",
    schema=AGENT_SCHEMA,
    native_enum=True,
    values_callable=lambda e: [m.value for m in e],
)
RUN_STATUS_ENUM = SAEnum(
    RunStatus,
    name="run_status_enum",
    schema=AGENT_SCHEMA,
    native_enum=True,
    values_callable=lambda e: [m.value for m in e],
)
STEP_TYPE_ENUM = SAEnum(
    StepType,
    name="step_type_enum",
    schema=AGENT_SCHEMA,
    native_enum=True,
    values_callable=lambda e: [m.value for m in e],
)
STEP_STATUS_ENUM = SAEnum(
    StepStatus,
    name="step_status_enum",
    schema=AGENT_SCHEMA,
    native_enum=True,
    values_callable=lambda e: [m.value for m in e],
)
HIL_STATUS_ENUM = SAEnum(
    HILStatus,
    name="hil_status_enum",
    schema=AGENT_SCHEMA,
    native_enum=True,
    values_callable=lambda e: [m.value for m in e],
)


class AgentRun(Base, TimestampMixin):
    """End-to-end AI Router execution trace, cost ledger, and resumable HIL checkpoint state."""

    __tablename__ = "agent_runs"
    __table_args__ = (
        CheckConstraint("prompt_tokens >= 0", name="prompt_tokens_non_negative"),
        CheckConstraint("completion_tokens >= 0", name="completion_tokens_non_negative"),
        CheckConstraint("estimated_cost_usd >= 0", name="estimated_cost_usd_non_negative"),
        CheckConstraint("latency_ms IS NULL OR latency_ms >= 0", name="latency_ms_non_negative"),
        Index("ix_agent_runs_conv_status", "conversation_id", "status"),
        Index(
            "ix_agent_runs_conv_created_id_desc",
            "conversation_id",
            desc("created_at"),
            desc("id"),
        ),
        Index("ix_agent_runs_owner_created", "owner_user_id", desc("created_at")),
        Index("ix_agent_runs_trigger_msg", "trigger_message_id"),
        Index("ix_agent_runs_resp_msg", "response_message_id"),
        Index("ix_agent_runs_route", "route"),
        {"schema": AGENT_SCHEMA},
    )

    id: Mapped[uuid_pk]
    conversation_id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey("chat.conversations.id", ondelete="CASCADE"),
        nullable=False,
    )
    owner_user_id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey("auth.users.id", ondelete="CASCADE"),
        nullable=False,
    )
    trigger_message_id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey("chat.messages.id", ondelete="CASCADE"),
        nullable=False,
    )
    response_message_id: Mapped[UUID | None] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey("chat.messages.id", ondelete="SET NULL"),
        nullable=True,
    )
    route: Mapped[PipelineRoute] = mapped_column(PIPELINE_ROUTE_ENUM, nullable=False)
    status: Mapped[RunStatus] = mapped_column(
        RUN_STATUS_ENUM,
        default=RunStatus.RUNNING,
        server_default=text("'running'"),
        nullable=False,
    )
    router_reason: Mapped[str | None] = mapped_column(String(500), nullable=True)
    plan_json: Mapped[dict[str, Any] | None] = mapped_column(JSONB, nullable=True)
    checkpoint_state: Mapped[dict[str, Any] | None] = mapped_column(JSONB, nullable=True)
    model_name: Mapped[str] = mapped_column(String(128), nullable=False)
    prompt_tokens: Mapped[int] = mapped_column(
        Integer,
        default=0,
        server_default=text("0"),
        nullable=False,
    )
    completion_tokens: Mapped[int] = mapped_column(
        Integer,
        default=0,
        server_default=text("0"),
        nullable=False,
    )
    estimated_cost_usd: Mapped[Decimal] = mapped_column(
        Numeric(12, 6),
        default=Decimal("0"),
        server_default=text("0"),
        nullable=False,
    )
    latency_ms: Mapped[int | None] = mapped_column(Integer, nullable=True)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    started_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        server_default=func.now(),
        nullable=False,
    )
    completed_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )

    # Relationships
    conversation: Mapped["Conversation"] = relationship(
        "Conversation",
        back_populates="agent_runs",
        foreign_keys=[conversation_id],
    )
    owner: Mapped["User"] = relationship("User", foreign_keys=[owner_user_id], viewonly=True)
    trigger_message: Mapped["Message"] = relationship("Message", foreign_keys=[trigger_message_id])
    response_message: Mapped["Message | None"] = relationship("Message", foreign_keys=[response_message_id])
    steps: Mapped[list["AgentStep"]] = relationship(
        "AgentStep",
        back_populates="run",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )
    hil_approvals: Mapped[list["HILApproval"]] = relationship(
        "HILApproval",
        back_populates="run",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )


class AgentStep(Base, TimestampMixin):
    """Discrete RAG, tool call, subagent, document edit, or validation step inside an AgentRun."""

    __tablename__ = "agent_steps"
    __table_args__ = (
        UniqueConstraint("run_id", "step_index", name="uq_agent_steps_run_idx"),
        CheckConstraint("step_index >= 1", name="step_index_positive"),
        CheckConstraint(
            "latency_ms IS NULL OR latency_ms >= 0",
            name="step_latency_ms_non_negative",
        ),
        Index("ix_agent_steps_mcp_tool", "mcp_tool_id"),
        {"schema": AGENT_SCHEMA},
    )

    id: Mapped[uuid_pk]
    run_id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey(f"{AGENT_SCHEMA}.agent_runs.id", ondelete="CASCADE"),
        nullable=False,
    )
    step_index: Mapped[int] = mapped_column(Integer, nullable=False)
    step_type: Mapped[StepType] = mapped_column(STEP_TYPE_ENUM, nullable=False)
    mcp_tool_id: Mapped[UUID | None] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey("mcp.mcp_tools.id", ondelete="SET NULL"),
        nullable=True,
    )
    tool_name: Mapped[str | None] = mapped_column(String(128), nullable=True)
    status: Mapped[StepStatus] = mapped_column(
        STEP_STATUS_ENUM,
        default=StepStatus.PENDING,
        server_default=text("'pending'"),
        nullable=False,
    )
    input_payload: Mapped[dict[str, Any]] = mapped_column(
        JSONB,
        default=dict,
        server_default=text("'{}'::jsonb"),
        nullable=False,
    )
    output_payload: Mapped[dict[str, Any] | None] = mapped_column(JSONB, nullable=True)
    model_name: Mapped[str | None] = mapped_column(String(128), nullable=True)
    latency_ms: Mapped[int | None] = mapped_column(Integer, nullable=True)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    started_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        server_default=func.now(),
        nullable=False,
    )
    completed_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )

    # Relationships
    run: Mapped["AgentRun"] = relationship("AgentRun", back_populates="steps")
    mcp_tool: Mapped["MCPTool | None"] = relationship("MCPTool", foreign_keys=[mcp_tool_id], viewonly=True)
    hil_approvals: Mapped[list["HILApproval"]] = relationship(
        "HILApproval",
        back_populates="step",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )


class HILApproval(Base, TimestampMixin):
    """Durable Human-in-the-Loop approval checkpoint gating risky/mutating actions."""

    __tablename__ = "hil_approvals"
    __table_args__ = (
        Index("ix_agent_hil_run", "run_id"),
        Index("ix_agent_hil_step", "step_id"),
        Index(
            "ix_agent_hil_conv_pending",
            "conversation_id",
            postgresql_where=text("status = 'pending'"),
        ),
        Index("ix_agent_hil_owner_status", "owner_user_id", "status"),
        Index("ix_agent_hil_expires", "expires_at"),
        {"schema": AGENT_SCHEMA},
    )

    id: Mapped[uuid_pk]
    run_id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey(f"{AGENT_SCHEMA}.agent_runs.id", ondelete="CASCADE"),
        nullable=False,
    )
    step_id: Mapped[UUID | None] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey(f"{AGENT_SCHEMA}.agent_steps.id", ondelete="CASCADE"),
        nullable=True,
    )
    conversation_id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey("chat.conversations.id", ondelete="CASCADE"),
        nullable=False,
    )
    owner_user_id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey("auth.users.id", ondelete="CASCADE"),
        nullable=False,
    )
    action_type: Mapped[str] = mapped_column(String(100), nullable=False)
    action_summary: Mapped[str] = mapped_column(String(500), nullable=False)
    proposed_payload: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False)
    status: Mapped[HILStatus] = mapped_column(
        HIL_STATUS_ENUM,
        default=HILStatus.PENDING,
        server_default=text("'pending'"),
        nullable=False,
    )
    user_feedback: Mapped[str | None] = mapped_column(Text, nullable=True)
    decided_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )
    expires_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
    )

    # Relationships
    run: Mapped["AgentRun"] = relationship("AgentRun", back_populates="hil_approvals")
    step: Mapped["AgentStep | None"] = relationship("AgentStep", back_populates="hil_approvals")
    conversation: Mapped["Conversation"] = relationship(
        "Conversation",
        back_populates="hil_approvals",
        foreign_keys=[conversation_id],
    )
    owner: Mapped["User"] = relationship("User", foreign_keys=[owner_user_id], viewonly=True)


__all__ = [
    "AGENT_SCHEMA",
    "PipelineRoute",
    "RunStatus",
    "StepType",
    "StepStatus",
    "HILStatus",
    "AgentRun",
    "AgentStep",
    "HILApproval",
]
