"""add_chat_keyset_composite_btree_indexes

Revision ID: c4e8a91b2f30
Revises: b856c50a4382
Create Date: 2026-12-16 16:24:00.000000

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = "c4e8a91b2f30"
down_revision: Union[str, Sequence[str], None] = "b856c50a4382"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Add composite B-tree indexes for keyset pagination and backfill conversation last_message_at."""
    op.execute(
        "UPDATE chat.conversations "
        "SET last_message_at = created_at "
        "WHERE last_message_at IS NULL"
    )

    op.create_index(
        "ix_chat_conv_owner_activity_id_desc",
        "conversations",
        [
            "owner_user_id",
            sa.literal_column("last_message_at DESC"),
            sa.literal_column("id DESC"),
        ],
        unique=False,
        schema="chat",
    )
    op.create_index(
        "ix_chat_msg_conv_created_id_desc",
        "messages",
        [
            "conversation_id",
            sa.literal_column("created_at DESC"),
            sa.literal_column("id DESC"),
        ],
        unique=False,
        schema="chat",
    )
    op.create_index(
        "ix_agent_runs_conv_created_id_desc",
        "agent_runs",
        [
            "conversation_id",
            sa.literal_column("created_at DESC"),
            sa.literal_column("id DESC"),
        ],
        unique=False,
        schema="agent",
    )


def downgrade() -> None:
    """Drop composite keyset pagination B-tree indexes in reverse order."""
    op.drop_index(
        "ix_agent_runs_conv_created_id_desc",
        table_name="agent_runs",
        schema="agent",
    )
    op.drop_index(
        "ix_chat_msg_conv_created_id_desc",
        table_name="messages",
        schema="chat",
    )
    op.drop_index(
        "ix_chat_conv_owner_activity_id_desc",
        table_name="conversations",
        schema="chat",
    )
