"""ORM models for personal chat folders and folder-pinned RAG documents.

Re-exports the canonical SQLAlchemy ORM definitions from
``modules.personal_chat.chat.model`` to preserve a single metadata source
for Alembic migrations and cross-table relationships.
"""

from modules.personal_chat.chat.model import (
    CHAT_SCHEMA,
    Folder,
    FolderDocument,
    Visibility,
)

__all__ = [
    "CHAT_SCHEMA",
    "Folder",
    "FolderDocument",
    "Visibility",
]
