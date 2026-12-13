"""add_phase_1_chat_agent_and_mcp_models

Revision ID: 7d15dd5e5111
Revises: f4a7c2d9e1b3
Create Date: 2026-12-13 23:06:44.990375

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

# revision identifiers, used by Alembic.
revision: str = '7d15dd5e5111'
down_revision: Union[str, Sequence[str], None] = 'f4a7c2d9e1b3'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

# Explicit PostgreSQL native enum definitions (create_type=False prevents duplicate CREATE TYPE)
chat_visibility_enum = postgresql.ENUM('private', name='visibility_enum', schema='chat', create_type=False)
chat_conversation_status_enum = postgresql.ENUM('active', 'archived', 'waiting_hil', name='conversation_status_enum', schema='chat', create_type=False)
chat_message_role_enum = postgresql.ENUM('user', 'assistant', 'system', 'tool', name='message_role_enum', schema='chat', create_type=False)
chat_message_status_enum = postgresql.ENUM('streaming', 'completed', 'failed', 'cancelled', name='message_status_enum', schema='chat', create_type=False)
chat_citation_type_enum = postgresql.ENUM('text_chunk', 'image_asset', 'tabular_sql', 'external_url', name='citation_type_enum', schema='chat', create_type=False)
chat_workspace_doc_type_enum = postgresql.ENUM('document', 'markdown', 'code', name='workspace_doc_type_enum', schema='chat', create_type=False)
chat_doc_content_format_enum = postgresql.ENUM('markdown', 'plain_text', name='doc_content_format_enum', schema='chat', create_type=False)
chat_workspace_doc_status_enum = postgresql.ENUM('draft', 'in_review', 'finalized', 'archived', name='workspace_doc_status_enum', schema='chat', create_type=False)
chat_doc_author_type_enum = postgresql.ENUM('user', 'agent', name='doc_author_type_enum', schema='chat', create_type=False)

agent_pipeline_route_enum = postgresql.ENUM('snapshot', 'single_step', 'multi_step', 'agentic', name='pipeline_route_enum', schema='agent', create_type=False)
agent_run_status_enum = postgresql.ENUM('queued', 'running', 'waiting_hil', 'completed', 'failed', 'cancelled', name='run_status_enum', schema='agent', create_type=False)
agent_step_type_enum = postgresql.ENUM('rag_retrieve', 'tool_call', 'subagent', 'document_edit', 'validation', name='step_type_enum', schema='agent', create_type=False)
agent_step_status_enum = postgresql.ENUM('pending', 'running', 'waiting_hil', 'succeeded', 'failed', 'skipped', name='step_status_enum', schema='agent', create_type=False)
agent_hil_status_enum = postgresql.ENUM('pending', 'approved', 'rejected', 'expired', name='hil_status_enum', schema='agent', create_type=False)

mcp_server_type_enum = postgresql.ENUM('internal', 'self_hosted', 'provider', name='server_type_enum', schema='mcp', create_type=False)
mcp_transport_enum = postgresql.ENUM('in_process', 'streamable_http', 'sse', name='transport_enum', schema='mcp', create_type=False)
mcp_auth_type_enum = postgresql.ENUM('none', 'api_key', 'bearer_token', 'oauth2', name='auth_type_enum', schema='mcp', create_type=False)
mcp_tool_risk_enum = postgresql.ENUM('read_only', 'write', 'destructive', name='tool_risk_enum', schema='mcp', create_type=False)
mcp_approval_mode_enum = postgresql.ENUM('auto_approve', 'require_hil', 'disabled', name='approval_mode_enum', schema='mcp', create_type=False)
mcp_connection_status_enum = postgresql.ENUM('connected', 'expired', 'revoked', 'error', name='connection_status_enum', schema='mcp', create_type=False)

ALL_ENUMS = (
    chat_visibility_enum,
    chat_conversation_status_enum,
    chat_message_role_enum,
    chat_message_status_enum,
    chat_citation_type_enum,
    chat_workspace_doc_type_enum,
    chat_doc_content_format_enum,
    chat_workspace_doc_status_enum,
    chat_doc_author_type_enum,
    agent_pipeline_route_enum,
    agent_run_status_enum,
    agent_step_type_enum,
    agent_step_status_enum,
    agent_hil_status_enum,
    mcp_server_type_enum,
    mcp_transport_enum,
    mcp_auth_type_enum,
    mcp_tool_risk_enum,
    mcp_approval_mode_enum,
    mcp_connection_status_enum,
)


def upgrade() -> None:
    """Upgrade schema."""
    # Ensure isolated PostgreSQL schemas exist before enum/table creation
    op.execute("CREATE SCHEMA IF NOT EXISTS chat")
    op.execute("CREATE SCHEMA IF NOT EXISTS agent")
    op.execute("CREATE SCHEMA IF NOT EXISTS mcp")

    # Create all native PostgreSQL enum types once
    bind = op.get_bind()
    for enum_type in ALL_ENUMS:
        enum_type.create(bind, checkfirst=True)

    # ------------------------------------------------------------------
    # 1. chat.folders
    # ------------------------------------------------------------------
    op.create_table(
        'folders',
        sa.Column('id', postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column('owner_user_id', postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column('name', sa.String(length=120), nullable=False),
        sa.Column('description', sa.String(length=500), nullable=True),
        sa.Column('custom_instructions', sa.Text(), nullable=True),
        sa.Column('default_model', sa.String(length=128), nullable=True),
        sa.Column('visibility', chat_visibility_enum, server_default=sa.text("'private'"), nullable=False),
        sa.Column('is_archived', sa.Boolean(), server_default=sa.text('false'), nullable=False),
        sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
        sa.Column('updated_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
        sa.ForeignKeyConstraint(['owner_user_id'], ['auth.users.id'], name=op.f('fk_folders_owner_user_id_users'), ondelete='CASCADE'),
        sa.PrimaryKeyConstraint('id', name=op.f('pk_folders')),
        sa.UniqueConstraint('owner_user_id', 'name', name='uq_folders_owner_name'),
        schema='chat',
    )
    op.create_index('ix_chat_folders_owner_archived', 'folders', ['owner_user_id', 'is_archived'], unique=False, schema='chat')

    # ------------------------------------------------------------------
    # 2. mcp.mcp_servers
    # ------------------------------------------------------------------
    op.create_table(
        'mcp_servers',
        sa.Column('id', postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column('slug', sa.String(length=80), nullable=False),
        sa.Column('name', sa.String(length=120), nullable=False),
        sa.Column('description', sa.String(length=500), nullable=True),
        sa.Column('server_type', mcp_server_type_enum, nullable=False),
        sa.Column('transport', mcp_transport_enum, nullable=False),
        sa.Column('endpoint_url', sa.String(length=512), nullable=True),
        sa.Column('auth_type', mcp_auth_type_enum, server_default=sa.text("'none'"), nullable=False),
        sa.Column('oauth_config_json', postgresql.JSONB(astext_type=sa.Text()), nullable=True),
        sa.Column('required_permission_id', postgresql.UUID(as_uuid=True), nullable=True),
        sa.Column('registered_by_user_id', postgresql.UUID(as_uuid=True), nullable=True),
        sa.Column('is_active', sa.Boolean(), server_default=sa.text('true'), nullable=False),
        sa.Column('last_synced_at', sa.DateTime(timezone=True), nullable=True),
        sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
        sa.Column('updated_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
        sa.CheckConstraint("transport = 'in_process' OR endpoint_url IS NOT NULL", name=op.f('ck_mcp_servers_endpoint_url_required')),
        sa.ForeignKeyConstraint(['registered_by_user_id'], ['auth.users.id'], name=op.f('fk_mcp_servers_registered_by_user_id_users'), ondelete='SET NULL'),
        sa.ForeignKeyConstraint(['required_permission_id'], ['rbac.permissions.id'], name=op.f('fk_mcp_servers_required_permission_id_permissions'), ondelete='SET NULL'),
        sa.PrimaryKeyConstraint('id', name=op.f('pk_mcp_servers')),
        sa.UniqueConstraint('slug', name='uq_mcp_servers_slug'),
        schema='mcp',
    )
    op.create_index('ix_mcp_servers_reg_by', 'mcp_servers', ['registered_by_user_id'], unique=False, schema='mcp')
    op.create_index('ix_mcp_servers_req_perm', 'mcp_servers', ['required_permission_id'], unique=False, schema='mcp')
    op.create_index('ix_mcp_servers_type_active', 'mcp_servers', ['server_type', 'is_active'], unique=False, schema='mcp')

    # ------------------------------------------------------------------
    # 3. chat.conversations (circular FKs to chat.messages added after messages)
    # ------------------------------------------------------------------
    op.create_table(
        'conversations',
        sa.Column('id', postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column('owner_user_id', postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column('folder_id', postgresql.UUID(as_uuid=True), nullable=True),
        sa.Column('title', sa.String(length=255), server_default=sa.text("'New Chat'"), nullable=False),
        sa.Column('custom_instructions', sa.Text(), nullable=True),
        sa.Column('model_override', sa.String(length=128), nullable=True),
        sa.Column('visibility', chat_visibility_enum, server_default=sa.text("'private'"), nullable=False),
        sa.Column('status', chat_conversation_status_enum, server_default=sa.text("'active'"), nullable=False),
        sa.Column('active_leaf_message_id', postgresql.UUID(as_uuid=True), nullable=True),
        sa.Column('forked_from_conversation_id', postgresql.UUID(as_uuid=True), nullable=True),
        sa.Column('forked_from_message_id', postgresql.UUID(as_uuid=True), nullable=True),
        sa.Column('turn_count', sa.Integer(), server_default=sa.text('0'), nullable=False),
        sa.Column('last_message_at', sa.DateTime(timezone=True), nullable=True),
        sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
        sa.Column('updated_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
        sa.CheckConstraint('turn_count >= 0', name=op.f('ck_conversations_turn_count_non_negative')),
        sa.ForeignKeyConstraint(['folder_id'], ['chat.folders.id'], name=op.f('fk_conversations_folder_id_folders'), ondelete='SET NULL'),
        sa.ForeignKeyConstraint(['forked_from_conversation_id'], ['chat.conversations.id'], name=op.f('fk_conversations_forked_from_conversation_id_conversations'), ondelete='SET NULL'),
        sa.ForeignKeyConstraint(['owner_user_id'], ['auth.users.id'], name=op.f('fk_conversations_owner_user_id_users'), ondelete='CASCADE'),
        sa.PrimaryKeyConstraint('id', name=op.f('pk_conversations')),
        schema='chat',
    )
    op.create_index('ix_chat_conv_active_leaf', 'conversations', ['active_leaf_message_id'], unique=False, schema='chat')
    op.create_index('ix_chat_conv_fork_conv', 'conversations', ['forked_from_conversation_id'], unique=False, schema='chat')
    op.create_index('ix_chat_conv_fork_msg', 'conversations', ['forked_from_message_id'], unique=False, schema='chat')
    op.create_index('ix_chat_conv_owner_folder', 'conversations', ['owner_user_id', 'folder_id'], unique=False, schema='chat')
    op.create_index('ix_chat_conv_owner_last_msg', 'conversations', ['owner_user_id', sa.literal_column('last_message_at DESC')], unique=False, schema='chat')
    op.create_index('ix_chat_conv_status', 'conversations', ['status'], unique=False, schema='chat')

    # ------------------------------------------------------------------
    # 4. chat.folder_documents
    # ------------------------------------------------------------------
    op.create_table(
        'folder_documents',
        sa.Column('folder_id', postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column('document_id', postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column('pinned_by_user_id', postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
        sa.Column('updated_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
        sa.ForeignKeyConstraint(['document_id'], ['ingestion.documents.id'], name=op.f('fk_folder_documents_document_id_documents'), ondelete='CASCADE'),
        sa.ForeignKeyConstraint(['folder_id'], ['chat.folders.id'], name=op.f('fk_folder_documents_folder_id_folders'), ondelete='CASCADE'),
        sa.ForeignKeyConstraint(['pinned_by_user_id'], ['auth.users.id'], name=op.f('fk_folder_documents_pinned_by_user_id_users'), ondelete='CASCADE'),
        sa.PrimaryKeyConstraint('folder_id', 'document_id', name=op.f('pk_folder_documents')),
        schema='chat',
    )
    op.create_index('ix_chat_folder_docs_doc', 'folder_documents', ['document_id'], unique=False, schema='chat')
    op.create_index('ix_chat_folder_docs_user', 'folder_documents', ['pinned_by_user_id'], unique=False, schema='chat')

    # ------------------------------------------------------------------
    # 5. mcp.mcp_tools
    # ------------------------------------------------------------------
    op.create_table(
        'mcp_tools',
        sa.Column('id', postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column('server_id', postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column('tool_name', sa.String(length=128), nullable=False),
        sa.Column('display_name', sa.String(length=128), nullable=True),
        sa.Column('description', sa.Text(), nullable=False),
        sa.Column('input_schema', postgresql.JSONB(astext_type=sa.Text()), server_default=sa.text("'{}'::jsonb"), nullable=False),
        sa.Column('risk_level', mcp_tool_risk_enum, server_default=sa.text("'read_only'"), nullable=False),
        sa.Column('default_approval_mode', mcp_approval_mode_enum, server_default=sa.text("'require_hil'"), nullable=False),
        sa.Column('required_permission_id', postgresql.UUID(as_uuid=True), nullable=True),
        sa.Column('is_enabled_globally', sa.Boolean(), server_default=sa.text('true'), nullable=False),
        sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
        sa.Column('updated_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
        sa.ForeignKeyConstraint(['required_permission_id'], ['rbac.permissions.id'], name=op.f('fk_mcp_tools_required_permission_id_permissions'), ondelete='SET NULL'),
        sa.ForeignKeyConstraint(['server_id'], ['mcp.mcp_servers.id'], name=op.f('fk_mcp_tools_server_id_mcp_servers'), ondelete='CASCADE'),
        sa.PrimaryKeyConstraint('id', name=op.f('pk_mcp_tools')),
        sa.UniqueConstraint('server_id', 'tool_name', name='uq_mcp_tools_server_name'),
        schema='mcp',
    )
    op.create_index('ix_mcp_tools_req_perm', 'mcp_tools', ['required_permission_id'], unique=False, schema='mcp')
    op.create_index('ix_mcp_tools_risk', 'mcp_tools', ['risk_level'], unique=False, schema='mcp')
    op.create_index('ix_mcp_tools_server_enabled', 'mcp_tools', ['server_id', 'is_enabled_globally'], unique=False, schema='mcp')

    # ------------------------------------------------------------------
    # 6. mcp.user_mcp_connections
    # ------------------------------------------------------------------
    op.create_table(
        'user_mcp_connections',
        sa.Column('id', postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column('user_id', postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column('server_id', postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column('status', mcp_connection_status_enum, server_default=sa.text("'connected'"), nullable=False),
        sa.Column('is_enabled', sa.Boolean(), server_default=sa.text('true'), nullable=False),
        sa.Column('encrypted_credentials', sa.LargeBinary(), nullable=True),
        sa.Column('key_version', sa.String(length=32), nullable=True),
        sa.Column('token_expires_at', sa.DateTime(timezone=True), nullable=True),
        sa.Column('external_account_label', sa.String(length=255), nullable=True),
        sa.Column('last_used_at', sa.DateTime(timezone=True), nullable=True),
        sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
        sa.Column('updated_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
        sa.ForeignKeyConstraint(['server_id'], ['mcp.mcp_servers.id'], name=op.f('fk_user_mcp_connections_server_id_mcp_servers'), ondelete='CASCADE'),
        sa.ForeignKeyConstraint(['user_id'], ['auth.users.id'], name=op.f('fk_user_mcp_connections_user_id_users'), ondelete='CASCADE'),
        sa.PrimaryKeyConstraint('id', name=op.f('pk_user_mcp_connections')),
        sa.UniqueConstraint('user_id', 'server_id', name='uq_user_mcp_conn_user_server'),
        schema='mcp',
    )
    op.create_index('ix_mcp_uconn_server', 'user_mcp_connections', ['server_id'], unique=False, schema='mcp')
    op.create_index('ix_mcp_uconn_user_status', 'user_mcp_connections', ['user_id', 'status'], unique=False, schema='mcp')

    # ------------------------------------------------------------------
    # 7. chat.conversation_documents
    # ------------------------------------------------------------------
    op.create_table(
        'conversation_documents',
        sa.Column('conversation_id', postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column('document_id', postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column('pinned_by_user_id', postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
        sa.Column('updated_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
        sa.ForeignKeyConstraint(['conversation_id'], ['chat.conversations.id'], name=op.f('fk_conversation_documents_conversation_id_conversations'), ondelete='CASCADE'),
        sa.ForeignKeyConstraint(['document_id'], ['ingestion.documents.id'], name=op.f('fk_conversation_documents_document_id_documents'), ondelete='CASCADE'),
        sa.ForeignKeyConstraint(['pinned_by_user_id'], ['auth.users.id'], name=op.f('fk_conversation_documents_pinned_by_user_id_users'), ondelete='CASCADE'),
        sa.PrimaryKeyConstraint('conversation_id', 'document_id', name=op.f('pk_conversation_documents')),
        schema='chat',
    )
    op.create_index('ix_chat_conv_docs_doc', 'conversation_documents', ['document_id'], unique=False, schema='chat')
    op.create_index('ix_chat_conv_docs_user', 'conversation_documents', ['pinned_by_user_id'], unique=False, schema='chat')

    # ------------------------------------------------------------------
    # 8. chat.messages + deferred circular FKs on chat.conversations
    # ------------------------------------------------------------------
    op.create_table(
        'messages',
        sa.Column('id', postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column('conversation_id', postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column('owner_user_id', postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column('parent_message_id', postgresql.UUID(as_uuid=True), nullable=True),
        sa.Column('turn_index', sa.Integer(), nullable=False),
        sa.Column('role', chat_message_role_enum, nullable=False),
        sa.Column('content', sa.Text(), nullable=False),
        sa.Column('status', chat_message_status_enum, server_default=sa.text("'completed'"), nullable=False),
        sa.Column('model_name', sa.String(length=128), nullable=True),
        sa.Column('token_count', sa.Integer(), nullable=True),
        sa.Column('metadata_json', postgresql.JSONB(astext_type=sa.Text()), server_default=sa.text("'{}'::jsonb"), nullable=False),
        sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
        sa.Column('updated_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
        sa.CheckConstraint('token_count IS NULL OR token_count >= 0', name=op.f('ck_messages_token_count_non_negative')),
        sa.CheckConstraint('turn_index >= 0', name=op.f('ck_messages_turn_index_non_negative')),
        sa.ForeignKeyConstraint(['conversation_id'], ['chat.conversations.id'], name=op.f('fk_messages_conversation_id_conversations'), ondelete='CASCADE'),
        sa.ForeignKeyConstraint(['owner_user_id'], ['auth.users.id'], name=op.f('fk_messages_owner_user_id_users'), ondelete='CASCADE'),
        sa.ForeignKeyConstraint(['parent_message_id'], ['chat.messages.id'], name=op.f('fk_messages_parent_message_id_messages'), ondelete='SET NULL'),
        sa.PrimaryKeyConstraint('id', name=op.f('pk_messages')),
        schema='chat',
    )
    op.create_index('ix_chat_msg_conv_created', 'messages', ['conversation_id', 'created_at'], unique=False, schema='chat')
    op.create_index('ix_chat_msg_conv_parent', 'messages', ['conversation_id', 'parent_message_id'], unique=False, schema='chat')
    op.create_index('ix_chat_msg_owner', 'messages', ['owner_user_id'], unique=False, schema='chat')

    op.create_foreign_key(
        'fk_conversations_active_leaf_message_id_messages',
        'conversations',
        'messages',
        ['active_leaf_message_id'],
        ['id'],
        source_schema='chat',
        referent_schema='chat',
        ondelete='SET NULL',
    )
    op.create_foreign_key(
        'fk_conversations_forked_from_message_id_messages',
        'conversations',
        'messages',
        ['forked_from_message_id'],
        ['id'],
        source_schema='chat',
        referent_schema='chat',
        ondelete='SET NULL',
    )

    # ------------------------------------------------------------------
    # 9. mcp.user_tool_policies
    # ------------------------------------------------------------------
    op.create_table(
        'user_tool_policies',
        sa.Column('id', postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column('user_id', postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column('connection_id', postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column('tool_id', postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column('is_enabled', sa.Boolean(), server_default=sa.text('true'), nullable=False),
        sa.Column('approval_mode', mcp_approval_mode_enum, server_default=sa.text("'require_hil'"), nullable=False),
        sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
        sa.Column('updated_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
        sa.ForeignKeyConstraint(['connection_id'], ['mcp.user_mcp_connections.id'], name=op.f('fk_user_tool_policies_connection_id_user_mcp_connections'), ondelete='CASCADE'),
        sa.ForeignKeyConstraint(['tool_id'], ['mcp.mcp_tools.id'], name=op.f('fk_user_tool_policies_tool_id_mcp_tools'), ondelete='CASCADE'),
        sa.ForeignKeyConstraint(['user_id'], ['auth.users.id'], name=op.f('fk_user_tool_policies_user_id_users'), ondelete='CASCADE'),
        sa.PrimaryKeyConstraint('id', name=op.f('pk_user_tool_policies')),
        sa.UniqueConstraint('user_id', 'tool_id', name='uq_user_tool_policy_user_tool'),
        schema='mcp',
    )
    op.create_index('ix_mcp_utp_conn', 'user_tool_policies', ['connection_id'], unique=False, schema='mcp')
    op.create_index('ix_mcp_utp_tool', 'user_tool_policies', ['tool_id'], unique=False, schema='mcp')
    op.create_index('ix_mcp_utp_user_enabled', 'user_tool_policies', ['user_id', 'is_enabled'], unique=False, schema='mcp')

    # ------------------------------------------------------------------
    # 10. agent.agent_runs
    # ------------------------------------------------------------------
    op.create_table(
        'agent_runs',
        sa.Column('id', postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column('conversation_id', postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column('owner_user_id', postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column('trigger_message_id', postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column('response_message_id', postgresql.UUID(as_uuid=True), nullable=True),
        sa.Column('route', agent_pipeline_route_enum, nullable=False),
        sa.Column('status', agent_run_status_enum, server_default=sa.text("'running'"), nullable=False),
        sa.Column('router_reason', sa.String(length=500), nullable=True),
        sa.Column('plan_json', postgresql.JSONB(astext_type=sa.Text()), nullable=True),
        sa.Column('checkpoint_state', postgresql.JSONB(astext_type=sa.Text()), nullable=True),
        sa.Column('model_name', sa.String(length=128), nullable=False),
        sa.Column('prompt_tokens', sa.Integer(), server_default=sa.text('0'), nullable=False),
        sa.Column('completion_tokens', sa.Integer(), server_default=sa.text('0'), nullable=False),
        sa.Column('estimated_cost_usd', sa.Numeric(precision=12, scale=6), server_default=sa.text('0'), nullable=False),
        sa.Column('latency_ms', sa.Integer(), nullable=True),
        sa.Column('error_message', sa.Text(), nullable=True),
        sa.Column('started_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
        sa.Column('completed_at', sa.DateTime(timezone=True), nullable=True),
        sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
        sa.Column('updated_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
        sa.CheckConstraint('completion_tokens >= 0', name=op.f('ck_agent_runs_completion_tokens_non_negative')),
        sa.CheckConstraint('estimated_cost_usd >= 0', name=op.f('ck_agent_runs_estimated_cost_usd_non_negative')),
        sa.CheckConstraint('latency_ms IS NULL OR latency_ms >= 0', name=op.f('ck_agent_runs_latency_ms_non_negative')),
        sa.CheckConstraint('prompt_tokens >= 0', name=op.f('ck_agent_runs_prompt_tokens_non_negative')),
        sa.ForeignKeyConstraint(['conversation_id'], ['chat.conversations.id'], name=op.f('fk_agent_runs_conversation_id_conversations'), ondelete='CASCADE'),
        sa.ForeignKeyConstraint(['owner_user_id'], ['auth.users.id'], name=op.f('fk_agent_runs_owner_user_id_users'), ondelete='CASCADE'),
        sa.ForeignKeyConstraint(['response_message_id'], ['chat.messages.id'], name=op.f('fk_agent_runs_response_message_id_messages'), ondelete='SET NULL'),
        sa.ForeignKeyConstraint(['trigger_message_id'], ['chat.messages.id'], name=op.f('fk_agent_runs_trigger_message_id_messages'), ondelete='CASCADE'),
        sa.PrimaryKeyConstraint('id', name=op.f('pk_agent_runs')),
        schema='agent',
    )
    op.create_index('ix_agent_runs_conv_status', 'agent_runs', ['conversation_id', 'status'], unique=False, schema='agent')
    op.create_index('ix_agent_runs_owner_created', 'agent_runs', ['owner_user_id', sa.literal_column('created_at DESC')], unique=False, schema='agent')
    op.create_index('ix_agent_runs_resp_msg', 'agent_runs', ['response_message_id'], unique=False, schema='agent')
    op.create_index('ix_agent_runs_route', 'agent_runs', ['route'], unique=False, schema='agent')
    op.create_index('ix_agent_runs_trigger_msg', 'agent_runs', ['trigger_message_id'], unique=False, schema='agent')

    # ------------------------------------------------------------------
    # 11. chat.message_citations
    # ------------------------------------------------------------------
    op.create_table(
        'message_citations',
        sa.Column('id', postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column('message_id', postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column('document_id', postgresql.UUID(as_uuid=True), nullable=True),
        sa.Column('chunk_asset_id', postgresql.UUID(as_uuid=True), nullable=True),
        sa.Column('tabular_table_id', postgresql.UUID(as_uuid=True), nullable=True),
        sa.Column('qdrant_chunk_id', postgresql.UUID(as_uuid=True), nullable=True),
        sa.Column('citation_index', sa.Integer(), nullable=False),
        sa.Column('citation_type', chat_citation_type_enum, nullable=False),
        sa.Column('page_number', sa.Integer(), nullable=True),
        sa.Column('relevance_score', sa.Numeric(precision=6, scale=5), nullable=True),
        sa.Column('excerpt', sa.Text(), nullable=True),
        sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
        sa.Column('updated_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
        sa.CheckConstraint('citation_index >= 1', name=op.f('ck_message_citations_citation_index_positive')),
        sa.ForeignKeyConstraint(['chunk_asset_id'], ['ingestion.chunk_assets.id'], name=op.f('fk_message_citations_chunk_asset_id_chunk_assets'), ondelete='SET NULL'),
        sa.ForeignKeyConstraint(['document_id'], ['ingestion.documents.id'], name=op.f('fk_message_citations_document_id_documents'), ondelete='SET NULL'),
        sa.ForeignKeyConstraint(['message_id'], ['chat.messages.id'], name=op.f('fk_message_citations_message_id_messages'), ondelete='CASCADE'),
        sa.ForeignKeyConstraint(['tabular_table_id'], ['ingestion.tabular_tables.id'], name=op.f('fk_message_citations_tabular_table_id_tabular_tables'), ondelete='SET NULL'),
        sa.PrimaryKeyConstraint('id', name=op.f('pk_message_citations')),
        sa.UniqueConstraint('message_id', 'citation_index', name='uq_message_citations_msg_idx'),
        schema='chat',
    )
    op.create_index('ix_chat_cit_asset', 'message_citations', ['chunk_asset_id'], unique=False, schema='chat')
    op.create_index('ix_chat_cit_doc', 'message_citations', ['document_id'], unique=False, schema='chat')
    op.create_index('ix_chat_cit_qdrant', 'message_citations', ['qdrant_chunk_id'], unique=False, schema='chat')
    op.create_index('ix_chat_cit_tabular', 'message_citations', ['tabular_table_id'], unique=False, schema='chat')

    # ------------------------------------------------------------------
    # 12. agent.agent_steps
    # ------------------------------------------------------------------
    op.create_table(
        'agent_steps',
        sa.Column('id', postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column('run_id', postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column('step_index', sa.Integer(), nullable=False),
        sa.Column('step_type', agent_step_type_enum, nullable=False),
        sa.Column('mcp_tool_id', postgresql.UUID(as_uuid=True), nullable=True),
        sa.Column('tool_name', sa.String(length=128), nullable=True),
        sa.Column('status', agent_step_status_enum, server_default=sa.text("'pending'"), nullable=False),
        sa.Column('input_payload', postgresql.JSONB(astext_type=sa.Text()), server_default=sa.text("'{}'::jsonb"), nullable=False),
        sa.Column('output_payload', postgresql.JSONB(astext_type=sa.Text()), nullable=True),
        sa.Column('model_name', sa.String(length=128), nullable=True),
        sa.Column('latency_ms', sa.Integer(), nullable=True),
        sa.Column('error_message', sa.Text(), nullable=True),
        sa.Column('started_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
        sa.Column('completed_at', sa.DateTime(timezone=True), nullable=True),
        sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
        sa.Column('updated_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
        sa.CheckConstraint('latency_ms IS NULL OR latency_ms >= 0', name=op.f('ck_agent_steps_step_latency_ms_non_negative')),
        sa.CheckConstraint('step_index >= 1', name=op.f('ck_agent_steps_step_index_positive')),
        sa.ForeignKeyConstraint(['mcp_tool_id'], ['mcp.mcp_tools.id'], name=op.f('fk_agent_steps_mcp_tool_id_mcp_tools'), ondelete='SET NULL'),
        sa.ForeignKeyConstraint(['run_id'], ['agent.agent_runs.id'], name=op.f('fk_agent_steps_run_id_agent_runs'), ondelete='CASCADE'),
        sa.PrimaryKeyConstraint('id', name=op.f('pk_agent_steps')),
        sa.UniqueConstraint('run_id', 'step_index', name='uq_agent_steps_run_idx'),
        schema='agent',
    )
    op.create_index('ix_agent_steps_mcp_tool', 'agent_steps', ['mcp_tool_id'], unique=False, schema='agent')

    # ------------------------------------------------------------------
    # 13. chat.workspace_documents (circular FK to document_revisions added below)
    # ------------------------------------------------------------------
    op.create_table(
        'workspace_documents',
        sa.Column('id', postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column('owner_user_id', postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column('folder_id', postgresql.UUID(as_uuid=True), nullable=True),
        sa.Column('conversation_id', postgresql.UUID(as_uuid=True), nullable=True),
        sa.Column('published_ingestion_document_id', postgresql.UUID(as_uuid=True), nullable=True),
        sa.Column('title', sa.String(length=255), nullable=False),
        sa.Column('doc_type', chat_workspace_doc_type_enum, server_default=sa.text("'document'"), nullable=False),
        sa.Column('content_format', chat_doc_content_format_enum, server_default=sa.text("'markdown'"), nullable=False),
        sa.Column('status', chat_workspace_doc_status_enum, server_default=sa.text("'draft'"), nullable=False),
        sa.Column('visibility', chat_visibility_enum, server_default=sa.text("'private'"), nullable=False),
        sa.Column('current_version', sa.Integer(), server_default=sa.text('1'), nullable=False),
        sa.Column('current_revision_id', postgresql.UUID(as_uuid=True), nullable=True),
        sa.Column('locked_by_run_id', postgresql.UUID(as_uuid=True), nullable=True),
        sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
        sa.Column('updated_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
        sa.CheckConstraint('current_version >= 1', name=op.f('ck_workspace_documents_current_version_positive')),
        sa.ForeignKeyConstraint(['conversation_id'], ['chat.conversations.id'], name=op.f('fk_workspace_documents_conversation_id_conversations'), ondelete='SET NULL'),
        sa.ForeignKeyConstraint(['folder_id'], ['chat.folders.id'], name=op.f('fk_workspace_documents_folder_id_folders'), ondelete='SET NULL'),
        sa.ForeignKeyConstraint(['locked_by_run_id'], ['agent.agent_runs.id'], name=op.f('fk_workspace_documents_locked_by_run_id_agent_runs'), ondelete='SET NULL'),
        sa.ForeignKeyConstraint(['owner_user_id'], ['auth.users.id'], name=op.f('fk_workspace_documents_owner_user_id_users'), ondelete='CASCADE'),
        sa.ForeignKeyConstraint(['published_ingestion_document_id'], ['ingestion.documents.id'], name=op.f('fk_workspace_documents_published_ingestion_document_id_documents'), ondelete='SET NULL'),
        sa.PrimaryKeyConstraint('id', name=op.f('pk_workspace_documents')),
        schema='chat',
    )
    op.create_index('ix_chat_ws_docs_curr_rev', 'workspace_documents', ['current_revision_id'], unique=False, schema='chat')
    op.create_index('ix_chat_ws_docs_folder', 'workspace_documents', ['folder_id'], unique=False, schema='chat')
    op.create_index('ix_chat_ws_docs_lock_run', 'workspace_documents', ['locked_by_run_id'], unique=False, schema='chat')
    op.create_index('ix_chat_ws_docs_owner_conv', 'workspace_documents', ['owner_user_id', 'conversation_id'], unique=False, schema='chat')
    op.create_index('ix_chat_ws_docs_owner_status', 'workspace_documents', ['owner_user_id', 'status'], unique=False, schema='chat')
    op.create_index('ix_chat_ws_docs_pub_ing', 'workspace_documents', ['published_ingestion_document_id'], unique=False, schema='chat')

    # ------------------------------------------------------------------
    # 14. agent.hil_approvals
    # ------------------------------------------------------------------
    op.create_table(
        'hil_approvals',
        sa.Column('id', postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column('run_id', postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column('step_id', postgresql.UUID(as_uuid=True), nullable=True),
        sa.Column('conversation_id', postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column('owner_user_id', postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column('action_type', sa.String(length=100), nullable=False),
        sa.Column('action_summary', sa.String(length=500), nullable=False),
        sa.Column('proposed_payload', postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column('status', agent_hil_status_enum, server_default=sa.text("'pending'"), nullable=False),
        sa.Column('user_feedback', sa.Text(), nullable=True),
        sa.Column('decided_at', sa.DateTime(timezone=True), nullable=True),
        sa.Column('expires_at', sa.DateTime(timezone=True), nullable=False),
        sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
        sa.Column('updated_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
        sa.ForeignKeyConstraint(['conversation_id'], ['chat.conversations.id'], name=op.f('fk_hil_approvals_conversation_id_conversations'), ondelete='CASCADE'),
        sa.ForeignKeyConstraint(['owner_user_id'], ['auth.users.id'], name=op.f('fk_hil_approvals_owner_user_id_users'), ondelete='CASCADE'),
        sa.ForeignKeyConstraint(['run_id'], ['agent.agent_runs.id'], name=op.f('fk_hil_approvals_run_id_agent_runs'), ondelete='CASCADE'),
        sa.ForeignKeyConstraint(['step_id'], ['agent.agent_steps.id'], name=op.f('fk_hil_approvals_step_id_agent_steps'), ondelete='CASCADE'),
        sa.PrimaryKeyConstraint('id', name=op.f('pk_hil_approvals')),
        schema='agent',
    )
    op.create_index('ix_agent_hil_conv_pending', 'hil_approvals', ['conversation_id'], unique=False, schema='agent', postgresql_where=sa.text("status = 'pending'"))
    op.create_index('ix_agent_hil_expires', 'hil_approvals', ['expires_at'], unique=False, schema='agent')
    op.create_index('ix_agent_hil_owner_status', 'hil_approvals', ['owner_user_id', 'status'], unique=False, schema='agent')
    op.create_index('ix_agent_hil_run', 'hil_approvals', ['run_id'], unique=False, schema='agent')
    op.create_index('ix_agent_hil_step', 'hil_approvals', ['step_id'], unique=False, schema='agent')

    # ------------------------------------------------------------------
    # 15. chat.document_revisions + deferred circular FK on workspace_documents
    # ------------------------------------------------------------------
    op.create_table(
        'document_revisions',
        sa.Column('id', postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column('document_id', postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column('version_number', sa.Integer(), nullable=False),
        sa.Column('author_type', chat_doc_author_type_enum, nullable=False),
        sa.Column('author_user_id', postgresql.UUID(as_uuid=True), nullable=True),
        sa.Column('source_message_id', postgresql.UUID(as_uuid=True), nullable=True),
        sa.Column('change_summary', sa.String(length=500), nullable=True),
        sa.Column('content_text', sa.Text(), server_default=sa.text("''"), nullable=False),
        sa.Column('content_hash', sa.String(length=64), nullable=False),
        sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
        sa.Column('updated_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
        sa.CheckConstraint('version_number >= 1', name=op.f('ck_document_revisions_version_number_positive')),
        sa.ForeignKeyConstraint(['author_user_id'], ['auth.users.id'], name=op.f('fk_document_revisions_author_user_id_users'), ondelete='SET NULL'),
        sa.ForeignKeyConstraint(['document_id'], ['chat.workspace_documents.id'], name=op.f('fk_document_revisions_document_id_workspace_documents'), ondelete='CASCADE'),
        sa.ForeignKeyConstraint(['source_message_id'], ['chat.messages.id'], name=op.f('fk_document_revisions_source_message_id_messages'), ondelete='SET NULL'),
        sa.PrimaryKeyConstraint('id', name=op.f('pk_document_revisions')),
        sa.UniqueConstraint('document_id', 'version_number', name='uq_doc_revisions_doc_version'),
        schema='chat',
    )
    op.create_index('ix_chat_doc_rev_author', 'document_revisions', ['author_user_id'], unique=False, schema='chat')
    op.create_index('ix_chat_doc_rev_doc_ver_desc', 'document_revisions', ['document_id', sa.literal_column('version_number DESC')], unique=False, schema='chat')
    op.create_index('ix_chat_doc_rev_msg', 'document_revisions', ['source_message_id'], unique=False, schema='chat')

    op.create_foreign_key(
        'fk_workspace_documents_current_revision_id_document_revisions',
        'workspace_documents',
        'document_revisions',
        ['current_revision_id'],
        ['id'],
        source_schema='chat',
        referent_schema='chat',
        ondelete='SET NULL',
    )


def downgrade() -> None:
    """Downgrade schema."""
    # Drop deferred circular FKs before dropping referenced tables
    op.drop_constraint(
        'fk_workspace_documents_current_revision_id_document_revisions',
        'workspace_documents',
        schema='chat',
        type_='foreignkey',
    )

    op.drop_index('ix_chat_doc_rev_msg', table_name='document_revisions', schema='chat')
    op.drop_index('ix_chat_doc_rev_doc_ver_desc', table_name='document_revisions', schema='chat')
    op.drop_index('ix_chat_doc_rev_author', table_name='document_revisions', schema='chat')
    op.drop_table('document_revisions', schema='chat')

    op.drop_index('ix_agent_hil_step', table_name='hil_approvals', schema='agent')
    op.drop_index('ix_agent_hil_run', table_name='hil_approvals', schema='agent')
    op.drop_index('ix_agent_hil_owner_status', table_name='hil_approvals', schema='agent')
    op.drop_index('ix_agent_hil_expires', table_name='hil_approvals', schema='agent')
    op.drop_index('ix_agent_hil_conv_pending', table_name='hil_approvals', schema='agent', postgresql_where=sa.text("status = 'pending'"))
    op.drop_table('hil_approvals', schema='agent')

    op.drop_index('ix_chat_ws_docs_pub_ing', table_name='workspace_documents', schema='chat')
    op.drop_index('ix_chat_ws_docs_owner_status', table_name='workspace_documents', schema='chat')
    op.drop_index('ix_chat_ws_docs_owner_conv', table_name='workspace_documents', schema='chat')
    op.drop_index('ix_chat_ws_docs_lock_run', table_name='workspace_documents', schema='chat')
    op.drop_index('ix_chat_ws_docs_folder', table_name='workspace_documents', schema='chat')
    op.drop_index('ix_chat_ws_docs_curr_rev', table_name='workspace_documents', schema='chat')
    op.drop_table('workspace_documents', schema='chat')

    op.drop_index('ix_agent_steps_mcp_tool', table_name='agent_steps', schema='agent')
    op.drop_table('agent_steps', schema='agent')

    op.drop_index('ix_chat_cit_tabular', table_name='message_citations', schema='chat')
    op.drop_index('ix_chat_cit_qdrant', table_name='message_citations', schema='chat')
    op.drop_index('ix_chat_cit_doc', table_name='message_citations', schema='chat')
    op.drop_index('ix_chat_cit_asset', table_name='message_citations', schema='chat')
    op.drop_table('message_citations', schema='chat')

    op.drop_index('ix_agent_runs_trigger_msg', table_name='agent_runs', schema='agent')
    op.drop_index('ix_agent_runs_route', table_name='agent_runs', schema='agent')
    op.drop_index('ix_agent_runs_resp_msg', table_name='agent_runs', schema='agent')
    op.drop_index('ix_agent_runs_owner_created', table_name='agent_runs', schema='agent')
    op.drop_index('ix_agent_runs_conv_status', table_name='agent_runs', schema='agent')
    op.drop_table('agent_runs', schema='agent')

    op.drop_index('ix_mcp_utp_user_enabled', table_name='user_tool_policies', schema='mcp')
    op.drop_index('ix_mcp_utp_tool', table_name='user_tool_policies', schema='mcp')
    op.drop_index('ix_mcp_utp_conn', table_name='user_tool_policies', schema='mcp')
    op.drop_table('user_tool_policies', schema='mcp')

    op.drop_constraint(
        'fk_conversations_forked_from_message_id_messages',
        'conversations',
        schema='chat',
        type_='foreignkey',
    )
    op.drop_constraint(
        'fk_conversations_active_leaf_message_id_messages',
        'conversations',
        schema='chat',
        type_='foreignkey',
    )

    op.drop_index('ix_chat_msg_owner', table_name='messages', schema='chat')
    op.drop_index('ix_chat_msg_conv_parent', table_name='messages', schema='chat')
    op.drop_index('ix_chat_msg_conv_created', table_name='messages', schema='chat')
    op.drop_table('messages', schema='chat')

    op.drop_index('ix_chat_conv_docs_user', table_name='conversation_documents', schema='chat')
    op.drop_index('ix_chat_conv_docs_doc', table_name='conversation_documents', schema='chat')
    op.drop_table('conversation_documents', schema='chat')

    op.drop_index('ix_mcp_uconn_user_status', table_name='user_mcp_connections', schema='mcp')
    op.drop_index('ix_mcp_uconn_server', table_name='user_mcp_connections', schema='mcp')
    op.drop_table('user_mcp_connections', schema='mcp')

    op.drop_index('ix_mcp_tools_server_enabled', table_name='mcp_tools', schema='mcp')
    op.drop_index('ix_mcp_tools_risk', table_name='mcp_tools', schema='mcp')
    op.drop_index('ix_mcp_tools_req_perm', table_name='mcp_tools', schema='mcp')
    op.drop_table('mcp_tools', schema='mcp')

    op.drop_index('ix_chat_folder_docs_user', table_name='folder_documents', schema='chat')
    op.drop_index('ix_chat_folder_docs_doc', table_name='folder_documents', schema='chat')
    op.drop_table('folder_documents', schema='chat')

    op.drop_index('ix_chat_conv_status', table_name='conversations', schema='chat')
    op.drop_index('ix_chat_conv_owner_last_msg', table_name='conversations', schema='chat')
    op.drop_index('ix_chat_conv_owner_folder', table_name='conversations', schema='chat')
    op.drop_index('ix_chat_conv_fork_msg', table_name='conversations', schema='chat')
    op.drop_index('ix_chat_conv_fork_conv', table_name='conversations', schema='chat')
    op.drop_index('ix_chat_conv_active_leaf', table_name='conversations', schema='chat')
    op.drop_table('conversations', schema='chat')

    op.drop_index('ix_mcp_servers_type_active', table_name='mcp_servers', schema='mcp')
    op.drop_index('ix_mcp_servers_req_perm', table_name='mcp_servers', schema='mcp')
    op.drop_index('ix_mcp_servers_reg_by', table_name='mcp_servers', schema='mcp')
    op.drop_table('mcp_servers', schema='mcp')

    op.drop_index('ix_chat_folders_owner_archived', table_name='folders', schema='chat')
    op.drop_table('folders', schema='chat')

    # Drop all native PostgreSQL enum types
    bind = op.get_bind()
    for enum_type in reversed(ALL_ENUMS):
        enum_type.drop(bind, checkfirst=True)

    # Drop isolated schemas created by this revision
    op.execute("DROP SCHEMA IF EXISTS agent")
    op.execute("DROP SCHEMA IF EXISTS mcp")
    op.execute("DROP SCHEMA IF EXISTS chat")
