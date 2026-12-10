import os
import sys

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
