from loguru import logger
from core.settings import settings

from core.logging import setup_logging
from contextlib import asynccontextmanager
from typing import AsyncGenerator
from fastapi import FastAPI

# import clients
from clients.duckdb_client import close_duckdb_connection, init_duckdb_client
from clients.embedder_client import close_embedder_connection, init_embedder_client
from clients.openai_client import close_model_connection, init_model_clients
from clients.postgres_client import (
    close_postgres_connection,
    init_postgres_client,
    postgres_session,
)
from clients.qdrant_client import close_qdrant_connection, init_qdrant_client
from clients.reranker_client import is_reranker_active
from clients.s3_client import close_s3_connection, init_s3_client
from clients.redis_client import init_redis_client, close_redis_connection

from modules.system.rbac.rbac_repository import RBACRepository
from modules.rag.retriever.calibration import calibrate_reranker

# import models
from modules.rag.ingestion_pipeline import *
from modules.system.authentication import auth_model  # noqa: F401
from modules.system.profile import user_profile_model  # noqa: F401
from modules.system.rbac import rbac_model  # noqa: F401
from modules.system.session import session_model  # noqa: F401
from modules.system.audit_trail import audit_trail_model  # noqa: F401

# import routers & MCP server
from modules.mcp_server.server import mcp_http_app
from modules.rag.ingestion_pipeline.router import router as ingestion_router
from modules.system.authentication.auth_router import router as auth_router
from modules.system.session.session_router import router as session_router
from modules.system.rbac.rbac_router import router as rbac_router
from modules.system.audit_trail.audit_trail_router import router as audit_trail_router

# import Middlewares
from exceptions.exception_handlers import register_exception_handlers
from core.logging_middleware import LoggingMiddleware
from middlewares.jwt_validator import JWTValidator

# Initialize Loguru logger configuration and intercept standard logging
setup_logging()


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """FastAPI Lifespan context manager for startup and shutdown hooks."""
    logger.info(
        f" Starting up {settings.APP_NAME} (Environment: {settings.ENVIRONMENT})..."
    )

    try:
        try:
            await init_postgres_client()
            logger.info(" Startup -> Postgres initialized successfully.")

            # Idempotently sync RBAC roles and permissions from code enums
            logger.info("Synchronizing RBAC enums and default presets to database...")
            session_factory = postgres_session()
            if session_factory is None:
                raise RuntimeError(
                    "PostgreSQL session factory is not initialized. Call init_postgres_client() first."
                )
            async with session_factory() as session:
                rbac_repo = RBACRepository(db=session)
                sync_result = await rbac_repo.sync_enums_to_db()
                logger.info(f"RBAC enum sync on startup completed: {sync_result}")

            await init_qdrant_client()
            logger.info(" Startup -> Qdrant initialized successfully.")
            # Per-user Qdrant collections are created on-demand during ingestion;
            # there is no default collection to index at startup.

            await init_s3_client()
            logger.info(" Startup -> S3 initialized successfully.")

            if is_reranker_active() and settings.RERANKER_CALIBRATE_ON_STARTUP:
                anchors = await calibrate_reranker()
                if anchors is not None:
                    logger.info(
                        f" Startup -> Reranker calibrated (neg={anchors.neg_anchor:.6f}, pos={anchors.pos_anchor:.6f})."
                    )
            else:
                logger.info(
                    " Startup -> Skipping reranker startup calibration (disabled by configuration)."
                )
                
            await init_redis_client()
            logger.info(" Startup -> Redis initialized successfully.")

            await init_duckdb_client()
            logger.info(" Startup -> DuckDB initialized successfully.")

            await init_model_clients()
            logger.info(" Startup -> LLM/VLM clients initialized successfully.")

            await init_embedder_client()
            logger.info(" Startup -> Embedder client initialized successfully.")
        
        except Exception:
            logger.exception("Failed during application startup.")
            raise

        async with mcp_http_app.lifespan(app):
            logger.info(" Startup -> FastMCP server initialized successfully.")
            yield
    finally:
        logger.info(f" Shutting down {settings.APP_NAME} clients...")
        for name, closer in (
            ("S3", close_s3_connection),
            ("Qdrant", close_qdrant_connection),
            ("Postgres", close_postgres_connection),
            ("Embedder", close_embedder_connection),
            ("OpenAI", close_model_connection),
            ("Redis", close_redis_connection),
            ("DuckDB", close_duckdb_connection),
        ):
            try:
                await closer()
                logger.info(" Shutdown -> Clients connection closed successfully.")
            except Exception:
                logger.exception(f" Error closing {name} client during shutdown.")


# Conditionally disable Swagger UI (/docs), ReDoc (/redoc), and OpenAPI schema (/openapi.json) in production
is_prod = settings.ENVIRONMENT == "prod"
docs_url = settings.API_DOCS_URL if is_prod else "/docs"
redoc_url = settings.API_REDOC_URL if is_prod else "/redoc"
openapi_url = settings.OPENAPI_URL if is_prod else "/openapi.json"

app = FastAPI(
    title=settings.APP_NAME,
    debug=settings.DEBUG,
    docs_url=docs_url,
    redoc_url=redoc_url,
    openapi_url=openapi_url,
    lifespan=lifespan,
)

# Register global middleware (logging & request tracking)
app.add_middleware(LoggingMiddleware)
app.add_middleware(JWTValidator)

# Register global exception handlers
register_exception_handlers(app)


# mount module routers & MCP server
app.include_router(auth_router)
app.include_router(session_router)
app.include_router(rbac_router)
app.include_router(audit_trail_router)
app.include_router(ingestion_router)
app.mount("/mcp", mcp_http_app)


@app.get("/health", tags=["System"])
async def health_check():
    """Health check endpoint for system readiness and liveness."""
    return {
        "status": "healthy",
        "app_name": settings.APP_NAME,
        "environment": settings.ENVIRONMENT,
    }
    