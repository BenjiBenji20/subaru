import logging

from sqlalchemy import text
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from core.settings import settings

logger = logging.getLogger(__name__)

_engine: AsyncEngine | None = None
session_factory: async_sessionmaker[AsyncSession] | None = None


async def init_postgres_client() -> None:
    """Initialize and verify connection to PostgreSQL database singleton."""
    global _engine, session_factory

    if _engine is not None:
        await close_postgres_connection()

    logger.info("Initializing PostgreSQL database connection pool...")
    engine_kwargs: dict[str, object] = {
        "echo": False,
        "pool_size": 5,
        "max_overflow": 10,
        "pool_pre_ping": True,  # Verify connections before using
        "pool_recycle": 3600,   # Recycle connections every hour
    }
    db_url = settings.async_database_url
    connect_args = settings.async_database_connect_args
    if connect_args:
        engine_kwargs["connect_args"] = connect_args

    _engine = create_async_engine(db_url, **engine_kwargs)
    session_factory = async_sessionmaker(_engine, expire_on_commit=False)

    try:
        async with _engine.begin() as conn:
            await conn.execute(text("SELECT 1"))
        logger.info("PostgreSQL database connection pool successfully established.")
    except Exception as exc:
        logger.error("Failed to connect to PostgreSQL database: %s", exc)
        await close_postgres_connection()
        raise


async def close_postgres_connection() -> None:
    """Close and dispose PostgreSQL engine singleton."""
    global _engine, session_factory
    engine = _engine
    _engine = None
    session_factory = None
    if engine is not None:
        logger.info("Closing PostgreSQL database connection pool...")
        await engine.dispose()
        logger.info("PostgreSQL database connection pool closed.")


def get_db_engine() -> AsyncEngine | None:
    """Return the active singleton async SQLAlchemy engine."""
    return _engine


def postgres_session() -> async_sessionmaker[AsyncSession] | None:
    """Return the active singleton async session maker."""
    return session_factory
