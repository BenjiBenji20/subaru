import asyncio
from collections.abc import Iterator
from contextlib import contextmanager
import logging
from pathlib import Path
import threading
from urllib.parse import urlparse

import duckdb

from clients.s3_client import resolve_s3_addressing_style
from core.settings import settings

logger = logging.getLogger(__name__)

_duckdb_conn: duckdb.DuckDBPyConnection | None = None
_duckdb_target: str | None = None
_duckdb_write_lock = threading.RLock()


def _normalize_local_target(raw: Path | str) -> str:
    text = str(raw).strip()
    if text == ":memory:":
        return ":memory:"
    return str(Path(text).resolve())


def _escape_sql_literal(value: str) -> str:
    return value.replace("'", "''")


def _configure_s3_httpfs(conn: duckdb.DuckDBPyConnection) -> None:
    """Best-effort configuration of DuckDB httpfs/S3 settings for s3_parquet queries."""
    try:
        conn.execute("LOAD httpfs")
    except duckdb.Error as exc:
        logger.warning(
            "DuckDB httpfs extension is not preloaded (%s); remote S3 queries require httpfs.",
            exc,
        )
        return

    endpoint = settings.resolved_s3_endpoint_url
    addressing_style = resolve_s3_addressing_style(endpoint)
    conn.execute(f"SET s3_region='{_escape_sql_literal(settings.S3_REGION)}'")
    conn.execute(f"SET s3_url_style='{_escape_sql_literal(addressing_style)}'")

    if endpoint:
        parsed = urlparse(endpoint)
        host_port = parsed.netloc or endpoint
        use_ssl = "true" if parsed.scheme.lower() == "https" else "false"
        conn.execute(f"SET s3_endpoint='{_escape_sql_literal(host_port)}'")
        conn.execute(f"SET s3_use_ssl={use_ssl}")

    access_key = settings.get_secret(settings.S3_ACCESS_KEY)
    secret_key = settings.get_secret(settings.S3_SECRET_KEY)
    if access_key is not None and secret_key is not None:
        conn.execute(f"SET s3_access_key_id='{_escape_sql_literal(access_key)}'")
        conn.execute(f"SET s3_secret_access_key='{_escape_sql_literal(secret_key)}'")


async def init_duckdb_client() -> None:
    """Initialize and verify the singleton DuckDB connection (local, s3_parquet, or motherduck)."""
    global _duckdb_conn, _duckdb_target

    if _duckdb_conn is not None:
        await close_duckdb_connection()

    backend = settings.DUCKDB_BACKEND

    if backend == "local":
        db_path = Path(settings.DUCKDB_NAME)
        if str(db_path) != ":memory:":
            db_path.parent.mkdir(parents=True, exist_ok=True)
        logger.info("Initializing DuckDB client (backend=local, path=%s)...", db_path)
        conn = await asyncio.to_thread(duckdb.connect, str(db_path))
        target = _normalize_local_target(db_path)
    elif backend == "motherduck":
        raw_name = settings.DUCKDB_NAME.strip()
        dsn = raw_name if raw_name.startswith("md:") else f"md:{raw_name}"
        token = settings.get_secret(settings.DUCKDB_MOTHERDUCK_TOKEN)
        logger.info("Initializing DuckDB client (backend=motherduck, target=%s)...", dsn)
        if token:
            conn = await asyncio.to_thread(
                duckdb.connect, dsn, config={"motherduck_token": token}
            )
        else:
            conn = await asyncio.to_thread(duckdb.connect, dsn)
        target = dsn
    elif backend == "s3_parquet":
        logger.info("Initializing DuckDB client (backend=s3_parquet, in-memory coordinator)...")
        conn = await asyncio.to_thread(duckdb.connect, ":memory:")
        await asyncio.to_thread(_configure_s3_httpfs, conn)
        target = "s3_parquet"
    else:
        raise ValueError(f"Unsupported DUCKDB_BACKEND: '{backend}'.")

    _duckdb_conn = conn
    _duckdb_target = target

    try:
        await asyncio.to_thread(conn.execute, "SELECT 1")
        logger.info("DuckDB client initialized successfully (backend=%s).", backend)
    except Exception as exc:
        logger.error("Failed to initialize DuckDB client: %s", exc)
        await close_duckdb_connection()
        raise


async def close_duckdb_connection() -> None:
    """Close the singleton DuckDB connection."""
    global _duckdb_conn, _duckdb_target
    with _duckdb_write_lock:
        conn = _duckdb_conn
        _duckdb_conn = None
        _duckdb_target = None
    if conn is not None:
        logger.info("Closing DuckDB connection...")
        await asyncio.to_thread(conn.close)
        logger.info("DuckDB connection closed.")


def duckdb_client() -> duckdb.DuckDBPyConnection | None:
    """Return the active singleton DuckDB connection."""
    return _duckdb_conn


@contextmanager
def duckdb_write_cursor(
    db_path: Path | str | None = None,
) -> Iterator[duckdb.DuckDBPyConnection]:
    """Provide a coordinated DuckDB write cursor without opening conflicting file locks.

    - Reuses the active singleton connection (serialized with ``_duckdb_write_lock``)
      when ``db_path`` is omitted, when running a remote backend, or when ``db_path``
      points to the same local file as the active singleton.
    - Opens an isolated temporary connection only when an explicit distinct local
      ``db_path`` is requested (e.g., standalone scripts or isolated unit tests).
    """
    use_singleton = False
    if _duckdb_conn is not None:
        if (
            db_path is None
            or settings.DUCKDB_BACKEND in ("motherduck", "s3_parquet")
            or _duckdb_target == _normalize_local_target(db_path)
        ):
            use_singleton = True

    if use_singleton:
        with _duckdb_write_lock:
            if _duckdb_conn is None:
                raise RuntimeError("DuckDB client was closed before write completed.")
            cursor = _duckdb_conn.cursor()
            try:
                yield cursor
            finally:
                cursor.close()
        return

    if db_path is None:
        raise RuntimeError(
            "DuckDB client is not initialized and no explicit db_path was provided."
        )

    target_path = Path(db_path)
    if str(target_path) != ":memory:":
        target_path.parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(target_path))
    try:
        yield con
    finally:
        con.close()
