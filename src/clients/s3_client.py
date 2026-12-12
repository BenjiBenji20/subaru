import logging
from typing import Literal

import aioboto3
from aiobotocore.client import AioBaseClient
from aiobotocore.session import ClientCreatorContext
from botocore.client import Config
from botocore.exceptions import ClientError

from core.settings import settings

logger = logging.getLogger(__name__)

_s3_client_ctx: ClientCreatorContext | None = None
_s3_client: AioBaseClient | None = None
_s3_presigner_ctx: ClientCreatorContext | None = None
_s3_presigner_client: AioBaseClient | None = None


def resolve_s3_addressing_style(
    endpoint_url: str | None = None,
) -> Literal["path", "virtual"]:
    """Resolve S3 addressing style for the given endpoint URL.

    - ``"path"`` / ``"virtual"``: explicit configuration override.
    - ``"auto"``: ``"path"`` when a custom ``endpoint_url`` is configured
      (MinIO, Supabase Storage, LocalStack, Ceph), and ``"virtual"`` for
      native AWS S3 (``endpoint_url is None``).
    """
    configured = settings.S3_ADDRESSING_STYLE
    if configured == "path":
        return "path"
    if configured == "virtual":
        return "virtual"
    effective_endpoint = (endpoint_url or "").strip() or None
    return "path" if effective_endpoint is not None else "virtual"


def _build_s3_client_ctx(
    session: aioboto3.Session,
    endpoint_url: str | None,
) -> ClientCreatorContext:
    """Create an aioboto3 client context manager for the specified endpoint URL."""
    addressing_style = resolve_s3_addressing_style(endpoint_url)
    return session.client(
        settings.S3_SERVICE_PROTOCOL,
        endpoint_url=endpoint_url,
        aws_access_key_id=settings.get_secret(settings.S3_ACCESS_KEY),
        aws_secret_access_key=settings.get_secret(settings.S3_SECRET_KEY),
        region_name=settings.S3_REGION,
        verify=settings.S3_VERIFY_SSL,
        config=Config(
            signature_version="s3v4",
            s3={"addressing_style": addressing_style},
        ),
    )


def _is_bucket_missing_error(exc: ClientError) -> bool:
    error_code = str(exc.response.get("Error", {}).get("Code", ""))
    http_status = exc.response.get("ResponseMetadata", {}).get("HTTPStatusCode")
    return error_code in ("404", "NoSuchBucket", "NotFound") or http_status == 404


async def _ensure_bucket_exists(client: AioBaseClient, bucket: str) -> None:
    """Verify the configured bucket exists, optionally auto-creating it on 404."""
    try:
        await client.head_bucket(Bucket=bucket)
        return
    except ClientError as exc:
        if not (settings.S3_AUTO_CREATE_BUCKET and _is_bucket_missing_error(exc)):
            raise

    create_kwargs: dict[str, object] = {"Bucket": bucket}
    region = (settings.S3_REGION or "").strip()
    if region and region.lower() not in ("us-east-1", "local"):
        create_kwargs["CreateBucketConfiguration"] = {"LocationConstraint": region}

    try:
        await client.create_bucket(**create_kwargs)
        logger.info("Auto-created missing S3 bucket '%s'.", bucket)
    except ClientError as exc:
        error_code = str(exc.response.get("Error", {}).get("Code", ""))
        if error_code == "BucketAlreadyOwnedByYou":
            logger.info("S3 bucket '%s' already exists (owned by current account).", bucket)
            return
        if error_code == "BucketAlreadyExists":
            await client.head_bucket(Bucket=bucket)
            logger.info("S3 bucket '%s' verified after concurrent creation.", bucket)
            return
        raise


def _normalized_endpoint(url: str | None) -> str | None:
    cleaned = (url or "").strip().rstrip("/")
    return cleaned if cleaned else None


async def init_s3_client() -> None:
    """Initialize and verify the singleton async S3 client (and optional split-horizon presigner)."""
    global _s3_client_ctx, _s3_client, _s3_presigner_ctx, _s3_presigner_client

    if _s3_client_ctx is not None or _s3_presigner_ctx is not None:
        await close_s3_connection()

    internal_endpoint = settings.resolved_s3_endpoint_url
    public_endpoint = settings.resolved_s3_public_endpoint_url

    session = aioboto3.Session()
    ctx = _build_s3_client_ctx(session, internal_endpoint)
    client: AioBaseClient = await ctx.__aenter__()
    _s3_client_ctx = ctx
    _s3_client = client

    try:
        await _ensure_bucket_exists(_s3_client, settings.S3_BUCKET_NAME)

        # Split-horizon: create a dedicated presigner client only when the public
        # endpoint differs from the internal SDK endpoint. Presigning is purely
        # local SigV4 signing so no outbound network call is made on public_endpoint.
        if _normalized_endpoint(public_endpoint) != _normalized_endpoint(internal_endpoint):
            presigner_ctx = _build_s3_client_ctx(session, public_endpoint)
            presigner_client: AioBaseClient = await presigner_ctx.__aenter__()
            _s3_presigner_ctx = presigner_ctx
            _s3_presigner_client = presigner_client

        logger.info(
            "S3 client initialized successfully (bucket: %s, split_horizon: %s).",
            settings.S3_BUCKET_NAME,
            _s3_presigner_client is not None,
        )
    except Exception:
        await close_s3_connection()
        raise


async def close_s3_connection() -> None:
    """Close the singleton async S3 client(s) and release underlying HTTP sessions."""
    global _s3_client_ctx, _s3_client, _s3_presigner_ctx, _s3_presigner_client
    ctx = _s3_client_ctx
    presigner_ctx = _s3_presigner_ctx
    _s3_client = None
    _s3_client_ctx = None
    _s3_presigner_client = None
    _s3_presigner_ctx = None

    first_error: Exception | None = None
    for active_ctx in (presigner_ctx, ctx):
        if active_ctx is not None:
            try:
                await active_ctx.__aexit__(None, None, None)
            except Exception as exc:
                if first_error is None:
                    first_error = exc
    if first_error is not None:
        raise first_error


def s3_client() -> AioBaseClient | None:
    """Return the active singleton async S3 client for internal SDK operations."""
    return _s3_client


def s3_presigner_client() -> AioBaseClient | None:
    """Return the active async S3 client configured for external presigned URLs.

    Falls back to the internal singleton client when no distinct
    ``S3_PUBLIC_ENDPOINT_URL`` is configured.
    """
    return _s3_presigner_client if _s3_presigner_client is not None else _s3_client


def require_s3_client() -> AioBaseClient:
    """Return the initialized internal S3 client or raise a clear RuntimeError."""
    client = s3_client()
    if client is None:
        raise RuntimeError(
            "S3 client is not initialized. Call init_s3_client() first."
        )
    return client


def require_s3_presigner_client() -> AioBaseClient:
    """Return the initialized S3 presigner client or raise a clear RuntimeError."""
    client = s3_presigner_client()
    if client is None:
        raise RuntimeError(
            "S3 client is not initialized. Call init_s3_client() first."
        )
    return client
