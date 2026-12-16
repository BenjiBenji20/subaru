import asyncio
from collections.abc import AsyncIterator, Iterator, Sequence
import sys
from typing import Any

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import (
    BaseCheckpointSaver,
    ChannelVersions,
    Checkpoint,
    CheckpointMetadata,
    CheckpointTuple,
)
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from loguru import logger
from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool, ConnectionPool

from core.settings import parse_psycopg_dsn, settings

_async_pool: AsyncConnectionPool | None = None
_sync_pool: ConnectionPool | None = None
_checkpointer: BaseCheckpointSaver | None = None
_fallback_memory_saver: InMemorySaver | None = None


def _is_windows_proactor_loop() -> bool:
    """Detect Windows ProactorEventLoop where psycopg3 async mode is unsupported."""
    if sys.platform != "win32":
        return False
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        return False
    return isinstance(loop, asyncio.ProactorEventLoop)


class ThreadedPostgresSaver(BaseCheckpointSaver[str]):
    """Async-compatible adapter over sync ``PostgresSaver`` for Windows ProactorEventLoop.

    Uses the exact same PostgreSQL checkpoint tables (``checkpoints``,
    ``checkpoint_blobs``, ``checkpoint_writes``, ``checkpoint_migrations``) as
    ``AsyncPostgresSaver``, offloading blocking psycopg calls via ``asyncio.to_thread``.
    """

    def __init__(self, inner: PostgresSaver) -> None:
        super().__init__(serde=inner.serde)
        self._inner = inner

    @property
    def inner(self) -> PostgresSaver:
        return self._inner

    def setup(self) -> None:
        self._inner.setup()

    async def asetup(self) -> None:
        await asyncio.to_thread(self._inner.setup)

    def get_tuple(self, config: RunnableConfig) -> CheckpointTuple | None:
        return self._inner.get_tuple(config)

    def list(
        self,
        config: RunnableConfig | None,
        *,
        filter: dict[str, Any] | None = None,
        before: RunnableConfig | None = None,
        limit: int | None = None,
    ) -> Iterator[CheckpointTuple]:
        return self._inner.list(config, filter=filter, before=before, limit=limit)

    def put(
        self,
        config: RunnableConfig,
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        new_versions: ChannelVersions,
    ) -> RunnableConfig:
        return self._inner.put(config, checkpoint, metadata, new_versions)

    def put_writes(
        self,
        config: RunnableConfig,
        writes: Sequence[tuple[str, Any]],
        task_id: str,
        task_path: str = "",
    ) -> None:
        self._inner.put_writes(config, writes, task_id, task_path)

    def delete_thread(self, thread_id: str) -> None:
        self._inner.delete_thread(thread_id)

    async def aget_tuple(self, config: RunnableConfig) -> CheckpointTuple | None:
        return await asyncio.to_thread(self._inner.get_tuple, config)

    async def alist(
        self,
        config: RunnableConfig | None,
        *,
        filter: dict[str, Any] | None = None,
        before: RunnableConfig | None = None,
        limit: int | None = None,
    ) -> AsyncIterator[CheckpointTuple]:
        items = await asyncio.to_thread(
            lambda: list(
                self._inner.list(config, filter=filter, before=before, limit=limit)
            )
        )
        for item in items:
            yield item

    async def aput(
        self,
        config: RunnableConfig,
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        new_versions: ChannelVersions,
    ) -> RunnableConfig:
        return await asyncio.to_thread(
            self._inner.put,
            config,
            checkpoint,
            metadata,
            new_versions,
        )

    async def aput_writes(
        self,
        config: RunnableConfig,
        writes: Sequence[tuple[str, Any]],
        task_id: str,
        task_path: str = "",
    ) -> None:
        await asyncio.to_thread(
            self._inner.put_writes,
            config,
            writes,
            task_id,
            task_path,
        )

    async def adelete_thread(self, thread_id: str) -> None:
        await asyncio.to_thread(self._inner.delete_thread, thread_id)


async def init_langgraph_checkpointer(
    dsn: str | None = None,
) -> BaseCheckpointSaver:
    """Initialize the durable PostgreSQL LangGraph checkpointer singleton.

    - Uses native ``AsyncConnectionPool`` + ``AsyncPostgresSaver`` on Linux/macOS/SelectorEventLoop.
    - Automatically uses thread-pooled ``ConnectionPool`` + ``ThreadedPostgresSaver``
      when running under Windows ``ProactorEventLoop`` (e.g., ``uvicorn --reload`` on Windows).
    - Runs idempotent ``setup()`` to ensure LangGraph checkpoint tables exist.
    """
    global _async_pool, _sync_pool, _checkpointer

    if _checkpointer is not None:
        await close_langgraph_checkpointer()

    resolved_dsn = (
        parse_psycopg_dsn(dsn) if dsn is not None else settings.langgraph_checkpointer_dsn
    )
    if not resolved_dsn:
        raise ValueError(
            "PostgreSQL DSN is required to initialize LangGraph checkpointer."
        )

    conn_kwargs: dict[str, Any] = {
        "autocommit": True,
        "prepare_threshold": 0,
        "row_factory": dict_row,
    }
    min_size = max(1, settings.LANGGRAPH_CHECKPOINTER_MIN_POOL_SIZE)
    max_size = max(min_size, settings.LANGGRAPH_CHECKPOINTER_MAX_POOL_SIZE)

    try:
        if _is_windows_proactor_loop():
            logger.info(
                "Initializing LangGraph Postgres checkpointer (Windows ProactorEventLoop -> threaded pool)..."
            )
            pool = ConnectionPool(
                conninfo=resolved_dsn,
                min_size=min_size,
                max_size=max_size,
                open=False,
                kwargs=conn_kwargs,
            )
            await asyncio.to_thread(pool.open, True)
            inner = PostgresSaver(pool)
            saver: BaseCheckpointSaver = ThreadedPostgresSaver(inner)
            await saver.asetup()
            _sync_pool = pool
            _checkpointer = saver
        else:
            logger.info(
                "Initializing LangGraph AsyncPostgresSaver checkpointer pool..."
            )
            apool = AsyncConnectionPool(
                conninfo=resolved_dsn,
                min_size=min_size,
                max_size=max_size,
                open=False,
                kwargs=conn_kwargs,
            )
            await apool.open(wait=True)
            asaver = AsyncPostgresSaver(apool)
            await asaver.setup()
            _async_pool = apool
            _checkpointer = asaver

        logger.info("LangGraph Postgres checkpointer initialized successfully.")
        return _checkpointer
    except Exception as exc:
        logger.error("Failed to initialize LangGraph Postgres checkpointer: %s", exc)
        await close_langgraph_checkpointer()
        raise


async def close_langgraph_checkpointer() -> None:
    """Close and release the LangGraph Postgres checkpointer pool singleton."""
    global _async_pool, _sync_pool, _checkpointer

    apool = _async_pool
    spool = _sync_pool
    _async_pool = None
    _sync_pool = None
    _checkpointer = None

    if apool is not None:
        logger.info("Closing LangGraph AsyncPostgresSaver connection pool...")
        await apool.close()
        logger.info("LangGraph AsyncPostgresSaver connection pool closed.")

    if spool is not None:
        logger.info("Closing LangGraph threaded PostgresSaver connection pool...")
        await asyncio.to_thread(spool.close)
        logger.info("LangGraph threaded PostgresSaver connection pool closed.")


def get_langgraph_checkpointer() -> BaseCheckpointSaver:
    """Return the active LangGraph checkpointer (Postgres in runtime; InMemorySaver fallback offline)."""
    global _fallback_memory_saver
    if _checkpointer is not None:
        return _checkpointer
    if _fallback_memory_saver is None:
        _fallback_memory_saver = InMemorySaver()
    return _fallback_memory_saver


def is_postgres_checkpointer_active() -> bool:
    """Return True when the durable PostgreSQL checkpointer singleton is initialized."""
    return _checkpointer is not None


def set_langgraph_checkpointer(saver: BaseCheckpointSaver | None) -> None:
    """Override the active LangGraph checkpointer (intended for unit/integration tests)."""
    global _checkpointer, _fallback_memory_saver
    _checkpointer = saver
    if saver is None:
        _fallback_memory_saver = None


__all__ = [
    "ThreadedPostgresSaver",
    "init_langgraph_checkpointer",
    "close_langgraph_checkpointer",
    "get_langgraph_checkpointer",
    "is_postgres_checkpointer_active",
    "set_langgraph_checkpointer",
]
