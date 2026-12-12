import logging

import aioboto3
from aiobotocore.client import AioBaseClient
from aiobotocore.session import ClientCreatorContext
from botocore.client import Config

from core.settings import settings

logger = logging.getLogger(__name__)

_s3_client_ctx: ClientCreatorContext | None = None
_s3_client: AioBaseClient | None = None


async def init_s3_client() -> None:
    """Initialize and verify the singleton async S3 client (MinIO / Supabase / AWS)."""
    global _s3_client_ctx, _s3_client

    if _s3_client_ctx is not None:
        await close_s3_connection()

    session = aioboto3.Session()
    ctx: ClientCreatorContext = session.client(
        settings.S3_SERVICE_PROTOCOL,
        endpoint_url=(settings.S3_ENDPOINT_URL or "").strip() or None,  # None/omitted for real AWS S3
        aws_access_key_id=settings.get_secret(settings.S3_ACCESS_KEY),
        aws_secret_access_key=settings.get_secret(settings.S3_SECRET_KEY),
        region_name=settings.S3_REGION,
        # Path-style addressing is required for MinIO and most local S3 emulators
        config=Config(signature_version="s3v4", s3={"addressing_style": "path"}),
    )

    client: AioBaseClient = await ctx.__aenter__()
    _s3_client_ctx = ctx
    _s3_client = client

    try:
        await _s3_client.head_bucket(Bucket=settings.S3_BUCKET_NAME)
        logger.info("S3 client initialized successfully (bucket: %s).", settings.S3_BUCKET_NAME)
    except Exception:
        await close_s3_connection()
        raise


async def close_s3_connection() -> None:
    """Close the singleton async S3 client and release its underlying HTTP session."""
    global _s3_client_ctx, _s3_client
    ctx = _s3_client_ctx
    _s3_client = None
    _s3_client_ctx = None
    if ctx is not None:
        await ctx.__aexit__(None, None, None)


def s3_client() -> AioBaseClient | None:
    """Return the active singleton async S3 client."""
    return _s3_client
