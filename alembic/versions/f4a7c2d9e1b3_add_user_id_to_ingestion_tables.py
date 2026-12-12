"""add_user_id_to_ingestion_tables

Revision ID: f4a7c2d9e1b3
Revises: e5ef90cd271a
Create Date: 2026-12-11 00:00:00.000000

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

# revision identifiers, used by Alembic.
revision: str = 'f4a7c2d9e1b3'
down_revision: Union[str, Sequence[str], None] = 'e5ef90cd271a'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade schema."""
    # Add user_id to ingestion.documents (FK to auth.users.id)
    op.add_column(
        'documents',
        sa.Column('user_id', postgresql.UUID(as_uuid=True), nullable=True),
        schema='ingestion',
    )
    op.create_index(
        op.f('ix_ingestion_documents_user_id'),
        'documents',
        ['user_id'],
        unique=False,
        schema='ingestion',
    )
    op.create_foreign_key(
        'fk_documents_user_id_users',
        'documents', 'users',
        ['user_id'], ['id'],
        source_schema='ingestion',
        referent_schema='auth',
        ondelete='CASCADE',
    )

    # Add user_id to ingestion.ingested_documents (FK to auth.users.id)
    op.add_column(
        'ingested_documents',
        sa.Column('user_id', postgresql.UUID(as_uuid=True), nullable=True),
        schema='ingestion',
    )
    op.create_index(
        op.f('ix_ingestion_ingested_documents_user_id'),
        'ingested_documents',
        ['user_id'],
        unique=False,
        schema='ingestion',
    )
    op.create_foreign_key(
        'fk_ingested_documents_user_id_users',
        'ingested_documents', 'users',
        ['user_id'], ['id'],
        source_schema='ingestion',
        referent_schema='auth',
        ondelete='CASCADE',
    )

    # Add user_id to ingestion.chunk_assets (FK to auth.users.id)
    op.add_column(
        'chunk_assets',
        sa.Column('user_id', postgresql.UUID(as_uuid=True), nullable=True),
        schema='ingestion',
    )
    op.create_index(
        op.f('ix_ingestion_chunk_assets_user_id'),
        'chunk_assets',
        ['user_id'],
        unique=False,
        schema='ingestion',
    )
    op.create_foreign_key(
        'fk_chunk_assets_user_id_users',
        'chunk_assets', 'users',
        ['user_id'], ['id'],
        source_schema='ingestion',
        referent_schema='auth',
        ondelete='CASCADE',
    )

    # Add user_id to ingestion.tabular_tables (FK to auth.users.id)
    op.add_column(
        'tabular_tables',
        sa.Column('user_id', postgresql.UUID(as_uuid=True), nullable=True),
        schema='ingestion',
    )
    op.create_index(
        op.f('ix_ingestion_tabular_tables_user_id'),
        'tabular_tables',
        ['user_id'],
        unique=False,
        schema='ingestion',
    )
    op.create_foreign_key(
        'fk_tabular_tables_user_id_users',
        'tabular_tables', 'users',
        ['user_id'], ['id'],
        source_schema='ingestion',
        referent_schema='auth',
        ondelete='CASCADE',
    )


def downgrade() -> None:
    """Downgrade schema."""
    op.drop_constraint(
        'fk_tabular_tables_user_id_users', 'tabular_tables',
        schema='ingestion', type_='foreignkey',
    )
    op.drop_index(
        op.f('ix_ingestion_tabular_tables_user_id'),
        table_name='tabular_tables',
        schema='ingestion',
    )
    op.drop_column('tabular_tables', 'user_id', schema='ingestion')

    op.drop_constraint(
        'fk_chunk_assets_user_id_users', 'chunk_assets',
        schema='ingestion', type_='foreignkey',
    )
    op.drop_index(
        op.f('ix_ingestion_chunk_assets_user_id'),
        table_name='chunk_assets',
        schema='ingestion',
    )
    op.drop_column('chunk_assets', 'user_id', schema='ingestion')

    op.drop_constraint(
        'fk_ingested_documents_user_id_users', 'ingested_documents',
        schema='ingestion', type_='foreignkey',
    )
    op.drop_index(
        op.f('ix_ingestion_ingested_documents_user_id'),
        table_name='ingested_documents',
        schema='ingestion',
    )
    op.drop_column('ingested_documents', 'user_id', schema='ingestion')

    op.drop_constraint(
        'fk_documents_user_id_users', 'documents',
        schema='ingestion', type_='foreignkey',
    )
    op.drop_index(
        op.f('ix_ingestion_documents_user_id'),
        table_name='documents',
        schema='ingestion',
    )
    op.drop_column('documents', 'user_id', schema='ingestion')
