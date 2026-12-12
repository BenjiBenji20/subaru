from typing import Annotated, Any, Literal
from uuid import UUID

from pydantic import BeforeValidator, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


def _empty_str_to_none(value: Any) -> Any:
    """Normalize empty or whitespace-only strings (and SecretStr) to None."""
    if value is None:
        return None
    if isinstance(value, SecretStr):
        return value if value.get_secret_value().strip() else None
    if isinstance(value, str):
        stripped = value.strip()
        return stripped if stripped else None
    return value


def _parse_verify_ssl(value: Any) -> bool | str:
    """Normalize SSL verification setting to bool or a custom CA bundle path."""
    if isinstance(value, bool):
        return value
    if value is None:
        return True
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return True
        lowered = stripped.lower()
        if lowered in {"true", "1", "yes", "on"}:
            return True
        if lowered in {"false", "0", "no", "off"}:
            return False
        return stripped
    return value


OptionalStr = Annotated[str | None, BeforeValidator(_empty_str_to_none)]
OptionalInt = Annotated[int | None, BeforeValidator(_empty_str_to_none)]
OptionalSecretStr = Annotated[SecretStr | None, BeforeValidator(_empty_str_to_none)]
VerifySSL = Annotated[bool | str, BeforeValidator(_parse_verify_ssl)]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore"
    )

    APP_NAME: str = "hybrid-agentic-rag"
    DEBUG: bool = True
    ENVIRONMENT: Literal["dev", "prod", "test"] = "dev"
    LOG_LEVEL: str = "INFO"
    
    API_DOCS_URL: str =  "/something"
    API_REDOC_URL: str =  "/something"
    OPENAPI_URL: str =  "/something.json"
    
    # SYSTEM
    # SECURITY
    SECRET_HEADER_NAME: OptionalStr = None
    SECRET_HEADER_VALUE: OptionalStr = None

    # JWT Settings
    ACCESS_JWT_SECRET_KEY: OptionalStr = None
    REFRESH_JWT_SECRET_KEY: OptionalStr = None
    ACCESS_JWT_EXPIRY_SEC: int | None = None
    REFRESH_JWT_EXPIRY_SEC: int | None = None
    JWT_ALGORITHM: OptionalStr = None
    
    # Cookie Settings
    COOKIE_SECURE: bool = False # not set in .env
    COOKIE_SAMESITE: Literal["lax", "strict", "none"] = "lax" # not set in .env

    # Initial Super Admin Seed Settings
    SEED_SUPERADMIN_USERNAME: str = "superadmin1"
    SEED_SUPERADMIN_EMAIL: str = "admin@system.local"
    SEED_SUPERADMIN_PASSWORD: str = "Admin@123456"
    
    # MODELS - LLM & VLM (VLM overrides fall back to LLM settings when sharing a provider)
    LLM_PROVIDER_URL: str = "https://api.openai.com/v1"
    LLM_API_KEY: OptionalSecretStr = None
    LLM_AUTH_REQUIRED: bool | None = None
    MAIN_LLM_MODEL_NAME: str = "gpt-4o-mini"

    VLM_PROVIDER_URL: OptionalStr = None
    VLM_API_KEY: OptionalSecretStr = None
    VLM_AUTH_REQUIRED: bool | None = None
    VLM_MODEL_NAME: str = "gpt-4o-mini"
    VLM_IMAGE_DELIVERY: Literal["auto", "base64", "presigned_url"] = "auto"

    # EMBEDDINGS, CHUNKING & TOKENIZATION
    EMBEDDING_MODEL_PROVIDER_URL: str = "https://api.openai.com/v1"
    EMBEDDING_MODEL_API_KEY: OptionalSecretStr = None
    EMBEDDING_AUTH_REQUIRED: bool | None = None
    EMBEDDING_MODEL_NAME: str = "text-embedding-3-small"
    EMBEDDING_DIMENSIONS: OptionalInt = None
    EMBEDDING_SEND_DIMENSIONS: bool = False

    SEMANTIC_CHUNKING_BACKEND: Literal["huggingface", "openai_compatible", "disabled"] = (
        "openai_compatible"
    )
    SEMANTIC_CHUNKING_MODEL: str = "BAAI/bge-small-en-v1.5"
    SEMANTIC_CHUNKING_DEVICE: str = "cpu"

    TOKENIZER_ENCODING: str = "cl100k_base"
    TIKTOKEN_CACHE_DIR: OptionalStr = None

    SPARSE_ENABLED: bool = True
    SPARSE_MODEL_NAME: str = "Qdrant/bm25"
    FASTEMBED_CACHE_PATH: OptionalStr = None

    DOCLING_ARTIFACTS_PATH: OptionalStr = None
    DOCLING_OCR_ENABLED: bool = True

    # RERANKER
    RERANKER_ENABLED: bool = True
    RERANKER_BACKEND: Literal[
        "litellm_rerank", "tei_http", "local_cross_encoder", "none"
    ] = "litellm_rerank"
    RERANKER_MODEL_PROVIDER_URL: str = "https://api.cohere.com/v1/rerank"
    RERANKER_PROVIDER: str = "cohere"
    RERANKER_MODEL_API_KEY: OptionalSecretStr = None
    RERANKER_MODEL_MODEL_NAME: str = "rerank-v3.5"
    RERANKER_CALIBRATE_ON_STARTUP: bool = False
    RERANKER_MIN_SCORE: float = 0.30
    RERANKER_RELATIVE_RATIO: float = 0.50
    
    DUCKDB_NAME: str = "tabular_store.duckdb"
    
    # QDrant db
    QDRANT_API_KEY: OptionalSecretStr = None
    QDRANT_CLUSTER_ENDPOINT: OptionalStr = None
    QDRANT_COLLECTION_PREFIX: str = "hybrid-agentic-rag"

    def user_collection_name(self, user_id: UUID | str) -> str:
        """Derive a per-user Qdrant collection name from the owning user ID.

        Each user gets their own physically isolated Qdrant collection:
        ``{prefix}_user_{user_id}``. Chunks from one user can never reach
        another user's collection.
        """
        if user_id is None:
            raise ValueError("user_id is required to derive a Qdrant collection name.")

        if isinstance(user_id, UUID):
            normalized_id = str(user_id)
        else:
            raw = str(user_id).strip()
            if not raw:
                raise ValueError("user_id must not be empty.")
            try:
                normalized_id = str(UUID(raw))
            except ValueError as exc:
                raise ValueError(f"Invalid user_id UUID: '{user_id}'.") from exc

        prefix = self.QDRANT_COLLECTION_PREFIX.strip()
        if not prefix:
            raise ValueError("QDRANT_COLLECTION_PREFIX must not be empty.")

        return f"{prefix}_user_{normalized_id}"
    
    # Postgres - Supabase or cloud-based compatible
    DATABASE_URL: OptionalStr = None
    TEST_DATABASE_URL: OptionalStr = None
    DB_IO_SESSION_THROTTLING_TIME_S: int = 300  # 5mins
    
    # STORAGE - compatible to local s3 (via MinIo) and Supabase cloud or self hosted
    S3_SERVICE_PROTOCOL: str = "s3"
    S3_ENDPOINT_URL: OptionalStr = "http://127.0.0.1:9000"
    S3_PUBLIC_ENDPOINT_URL: OptionalStr = None
    S3_ADDRESSING_STYLE: Literal["auto", "path", "virtual"] = "auto"
    S3_ACCESS_KEY: OptionalSecretStr = None
    S3_SECRET_KEY: OptionalSecretStr = None
    S3_BUCKET_NAME: str = "project-storage"
    S3_REGION: str = "local"
    S3_VERIFY_SSL: VerifySSL = True
    S3_AUTO_CREATE_BUCKET: bool = False
    
    # CACHE - REDIS compatible to local or remote (upstash)
    REDIS_URL: OptionalStr = None
    TEST_REDIS_URL: OptionalStr = None
    REDIS_KEY: OptionalSecretStr = None
    
    EXPIRES_IN: int = 3600

    @staticmethod
    def get_secret(field: SecretStr | None) -> str | None:
        """Return the trimmed secret string, or None when unset or blank."""
        if field is None:
            return None
        value = field.get_secret_value().strip()
        return value if value else None

    @property
    def resolved_vlm_provider_url(self) -> str:
        """Return dedicated VLM_PROVIDER_URL when configured, else LLM_PROVIDER_URL."""
        return (self.VLM_PROVIDER_URL or "").strip() or self.LLM_PROVIDER_URL

    @property
    def resolved_vlm_api_key(self) -> str | None:
        """Return dedicated VLM_API_KEY when set, or fall back to LLM_API_KEY only
        when VLM shares the same provider URL (preventing cross-provider key leakage).
        """
        dedicated = self.get_secret(self.VLM_API_KEY)
        if dedicated is not None:
            return dedicated
        custom_vlm_url = (self.VLM_PROVIDER_URL or "").strip()
        if custom_vlm_url and custom_vlm_url.rstrip("/") != self.LLM_PROVIDER_URL.rstrip("/"):
            return None
        return self.get_secret(self.LLM_API_KEY)

    @property
    def resolved_vlm_auth_required(self) -> bool | None:
        """Return explicit VLM_AUTH_REQUIRED when set, or inherit LLM_AUTH_REQUIRED
        only when sharing the same provider URL.
        """
        if self.VLM_AUTH_REQUIRED is not None:
            return self.VLM_AUTH_REQUIRED
        custom_vlm_url = (self.VLM_PROVIDER_URL or "").strip()
        if custom_vlm_url and custom_vlm_url.rstrip("/") != self.LLM_PROVIDER_URL.rstrip("/"):
            return None
        return self.LLM_AUTH_REQUIRED

    @property
    def resolved_s3_endpoint_url(self) -> str | None:
        """Return trimmed internal S3 endpoint URL, or None for native AWS S3."""
        return (self.S3_ENDPOINT_URL or "").strip() or None

    @property
    def resolved_s3_public_endpoint_url(self) -> str | None:
        """Return public S3 endpoint URL for presigned URLs, falling back to S3_ENDPOINT_URL."""
        return (self.S3_PUBLIC_ENDPOINT_URL or "").strip() or self.resolved_s3_endpoint_url

    @property
    def async_database_url(self) -> str:
        url = (
            self.TEST_DATABASE_URL
            if self.ENVIRONMENT == "test" and self.TEST_DATABASE_URL
            else self.DATABASE_URL
        )
        if not url:
            raise ValueError("DATABASE_URL is not configured.")
        if url.startswith("postgresql://"):
            url = url.replace("postgresql://", "postgresql+asyncpg://", 1)
        elif url.startswith("postgres://"):
            url = url.replace("postgres://", "postgresql+asyncpg://", 1)
        # Strip ?schema=... if present to avoid driver issues with asyncpg
        if "?schema=" in url:
            url = url.split("?schema=")[0]
        return url


settings = Settings()
