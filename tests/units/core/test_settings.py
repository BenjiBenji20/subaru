import os
import sys
from uuid import uuid4

import pytest

# Ensure src is in sys.path for IDEs and test runners
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "src")))

from core.settings import Settings


def test_settings_default_values(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("APP_NAME", raising=False)
    monkeypatch.delenv("ENVIRONMENT", raising=False)
    settings = Settings(_env_file=None)
    assert settings.APP_NAME == "hybrid-agentic-rag"
    assert settings.ENVIRONMENT in ["dev", "prod", "test"]


def test_database_url_conversion(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("ENVIRONMENT", raising=False)
    monkeypatch.delenv("TEST_DATABASE_URL", raising=False)
    settings = Settings(
        _env_file=None,
        ENVIRONMENT="dev",
        DATABASE_URL="postgresql://user:pass@localhost:5432/testdb",
        TEST_DATABASE_URL=None,
    )
    assert settings.async_database_url == "postgresql+asyncpg://user:pass@localhost:5432/testdb"


def test_database_url_schema_stripping(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("ENVIRONMENT", raising=False)
    monkeypatch.delenv("TEST_DATABASE_URL", raising=False)
    settings = Settings(
        _env_file=None,
        ENVIRONMENT="dev",
        DATABASE_URL="postgresql://user:pass@localhost:5432/testdb?schema=public",
        TEST_DATABASE_URL=None,
    )
    assert settings.async_database_url == "postgresql+asyncpg://user:pass@localhost:5432/testdb"


def test_database_url_prefers_test_database_url_in_test_environment(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("ENVIRONMENT", raising=False)
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.delenv("TEST_DATABASE_URL", raising=False)
    settings = Settings(
        _env_file=None,
        ENVIRONMENT="test",
        DATABASE_URL="postgresql://user:pass@localhost:5432/devdb",
        TEST_DATABASE_URL="postgresql://user:pass@localhost:5432/testdb?schema=public",
    )
    assert settings.async_database_url == "postgresql+asyncpg://user:pass@localhost:5432/testdb"


def test_qdrant_collection_prefix_and_user_collection_name(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("ENVIRONMENT", raising=False)
    monkeypatch.delenv("QDRANT_COLLECTION_PREFIX", raising=False)
    settings = Settings(_env_file=None)
    user_id = uuid4()

    assert settings.QDRANT_COLLECTION_PREFIX == "hybrid-agentic-rag"
    assert settings.user_collection_name(user_id) == f"hybrid-agentic-rag_user_{user_id}"
    assert settings.user_collection_name(str(user_id).upper()) == f"hybrid-agentic-rag_user_{user_id}"


def test_user_collection_name_respects_custom_prefix(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("ENVIRONMENT", raising=False)
    settings = Settings(_env_file=None, QDRANT_COLLECTION_PREFIX="custom-tenant")
    user_id = uuid4()
    assert settings.user_collection_name(user_id) == f"custom-tenant_user_{user_id}"


@pytest.mark.parametrize("bad_user_id", [None, "", "   ", "not-a-uuid", "None"])
def test_user_collection_name_rejects_invalid_user_id(
    monkeypatch: pytest.MonkeyPatch, bad_user_id
):
    monkeypatch.delenv("ENVIRONMENT", raising=False)
    settings = Settings(_env_file=None)
    with pytest.raises(ValueError):
        settings.user_collection_name(bad_user_id)


def test_user_collection_name_rejects_blank_prefix(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("ENVIRONMENT", raising=False)
    settings = Settings(_env_file=None, QDRANT_COLLECTION_PREFIX="   ")
    with pytest.raises(ValueError, match="QDRANT_COLLECTION_PREFIX"):
        settings.user_collection_name(uuid4())
