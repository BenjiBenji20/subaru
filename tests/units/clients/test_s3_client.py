from unittest.mock import AsyncMock, MagicMock

import pytest
from botocore.client import Config
from botocore.exceptions import ClientError
from pydantic import SecretStr

import clients.s3_client as s3_module
from core.settings import settings


def _s3_error(code: str, http_status: int | None = None) -> ClientError:
    payload: dict[str, object] = {"Error": {"Code": code, "Message": f"Simulated {code}"}}
    if http_status is not None:
        payload["ResponseMetadata"] = {"HTTPStatusCode": http_status}
    return ClientError(payload, "S3Op")


class FakeS3ClientContext:
    """Offline stand-in for aioboto3's ClientCreatorContext with zero network calls."""

    def __init__(self, client: MagicMock, *, aenter_error: Exception | None = None):
        self.client = client
        self.__aenter__ = (
            AsyncMock(side_effect=aenter_error)
            if aenter_error is not None
            else AsyncMock(return_value=client)
        )
        self.__aexit__ = AsyncMock(return_value=None)


class FakeAioboto3Session:
    """Offline stand-in for aioboto3.Session that records client() arguments."""

    def __init__(self, *ctxs: FakeS3ClientContext):
        self._ctxs = list(ctxs)
        self.calls: list[tuple[tuple, dict]] = []

    def client(self, *args, **kwargs) -> FakeS3ClientContext:
        idx = len(self.calls)
        self.calls.append((args, kwargs))
        return self._ctxs[min(idx, len(self._ctxs) - 1)]


def _reset_s3_state(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(s3_module, "_s3_client", None)
    monkeypatch.setattr(s3_module, "_s3_client_ctx", None)
    monkeypatch.setattr(s3_module, "_s3_presigner_client", None)
    monkeypatch.setattr(s3_module, "_s3_presigner_ctx", None)


# =======================================================
# Fixture-Backed S3 Client Tests
# =======================================================


@pytest.mark.anyio
class TestMockedS3Client:
    async def test_happy_fixture_replaces_s3_singleton(
        self, mock_s3_client: MagicMock
    ) -> None:
        assert s3_module.s3_client() is mock_s3_client
        assert s3_module.s3_presigner_client() is mock_s3_client
        assert s3_module.require_s3_client() is mock_s3_client
        assert s3_module.require_s3_presigner_client() is mock_s3_client

    async def test_happy_default_bucket_and_object_operations(
        self, mock_s3_client: MagicMock
    ) -> None:
        client = s3_module.s3_client()

        head_bucket_res = await client.head_bucket(Bucket="project-storage")
        put_res = await client.put_object(
            Bucket="project-storage", Key="docs/a.pdf", Body=b"pdf-bytes"
        )
        get_res = await client.get_object(Bucket="project-storage", Key="docs/a.pdf")
        body = await get_res["Body"].read()
        head_obj_res = await client.head_object(
            Bucket="project-storage", Key="docs/a.pdf"
        )
        list_res = await client.list_objects_v2(
            Bucket="project-storage", Prefix="docs/"
        )
        del_res = await client.delete_object(Bucket="project-storage", Key="docs/a.pdf")
        url = await client.generate_presigned_url(
            "get_object", Params={"Bucket": "project-storage", "Key": "docs/a.pdf"}
        )

        assert head_bucket_res == {}
        assert put_res == {"ETag": '"mock-etag"'}
        assert body == b""
        assert head_obj_res == {"ContentLength": 0}
        assert list_res == {"Contents": [], "IsTruncated": False}
        assert del_res == {}
        assert url == "https://s3.example.test/project-storage/test-key"

        mock_s3_client.head_bucket.assert_awaited_once_with(Bucket="project-storage")
        mock_s3_client.put_object.assert_awaited_once_with(
            Bucket="project-storage", Key="docs/a.pdf", Body=b"pdf-bytes"
        )
        mock_s3_client.delete_object.assert_awaited_once_with(
            Bucket="project-storage", Key="docs/a.pdf"
        )

    async def test_happy_close_s3_connection_exits_context_and_clears_singleton(
        self, mock_s3_client: MagicMock
    ) -> None:
        ctx = s3_module._s3_client_ctx

        await s3_module.close_s3_connection()

        ctx.__aexit__.assert_awaited_once_with(None, None, None)
        assert s3_module.s3_client() is None
        assert s3_module.s3_presigner_client() is None
        assert s3_module._s3_client_ctx is None

    async def test_sad_s3_operation_propagates_error(
        self, mock_s3_client: MagicMock
    ) -> None:
        mock_s3_client.put_object.side_effect = RuntimeError("S3 endpoint unreachable")

        with pytest.raises(RuntimeError, match="S3 endpoint unreachable"):
            await s3_module.s3_client().put_object(
                Bucket="project-storage", Key="docs/fail.pdf", Body=b"x"
            )

    async def test_sad_close_propagates_error_and_clears_singleton(
        self, mock_s3_client: MagicMock
    ) -> None:
        s3_module._s3_client_ctx.__aexit__.side_effect = RuntimeError(
            "S3 close failed"
        )

        with pytest.raises(RuntimeError, match="S3 close failed"):
            await s3_module.close_s3_connection()

        assert s3_module.s3_client() is None
        assert s3_module._s3_client_ctx is None


# =======================================================
# S3 Client Lifecycle & Settings Tests (No Network)
# =======================================================


@pytest.mark.anyio
class TestS3ClientLifecycleAndConfig:
    async def test_edge_s3_client_returns_none_and_require_raises_before_init(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _reset_s3_state(monkeypatch)

        assert s3_module.s3_client() is None
        assert s3_module.s3_presigner_client() is None
        with pytest.raises(RuntimeError, match="S3 client is not initialized"):
            s3_module.require_s3_client()
        with pytest.raises(RuntimeError, match="S3 client is not initialized"):
            s3_module.require_s3_presigner_client()

    async def test_edge_close_is_noop_when_uninitialized(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _reset_s3_state(monkeypatch)

        await s3_module.close_s3_connection()

        assert s3_module.s3_client() is None
        assert s3_module._s3_client_ctx is None
        assert s3_module._s3_presigner_client is None
        assert s3_module._s3_presigner_ctx is None

    async def test_happy_init_uses_configured_settings_and_verifies_bucket(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        fake_client = MagicMock()
        fake_client.head_bucket = AsyncMock(return_value={})
        fake_ctx = FakeS3ClientContext(fake_client)
        fake_session = FakeAioboto3Session(fake_ctx)

        _reset_s3_state(monkeypatch)
        monkeypatch.setattr(s3_module.aioboto3, "Session", lambda: fake_session)
        monkeypatch.setattr(settings, "S3_SERVICE_PROTOCOL", "s3")
        monkeypatch.setattr(settings, "S3_ENDPOINT_URL", "http://minio.test:9000")
        monkeypatch.setattr(settings, "S3_PUBLIC_ENDPOINT_URL", None)
        monkeypatch.setattr(settings, "S3_ADDRESSING_STYLE", "auto")
        monkeypatch.setattr(settings, "S3_ACCESS_KEY", SecretStr("minio-access"))
        monkeypatch.setattr(settings, "S3_SECRET_KEY", SecretStr("minio-secret"))
        monkeypatch.setattr(settings, "S3_REGION", "us-east-1")
        monkeypatch.setattr(settings, "S3_BUCKET_NAME", "rag-assets")
        monkeypatch.setattr(settings, "S3_VERIFY_SSL", True)

        await s3_module.init_s3_client()

        assert s3_module.s3_client() is fake_client
        assert s3_module.s3_presigner_client() is fake_client
        fake_ctx.__aenter__.assert_awaited_once()
        fake_client.head_bucket.assert_awaited_once_with(Bucket="rag-assets")

        assert len(fake_session.calls) == 1
        args, kwargs = fake_session.calls[0]
        assert args == ("s3",)
        assert kwargs["endpoint_url"] == "http://minio.test:9000"
        assert kwargs["aws_access_key_id"] == "minio-access"
        assert kwargs["aws_secret_access_key"] == "minio-secret"
        assert kwargs["region_name"] == "us-east-1"
        assert kwargs["verify"] is True
        assert isinstance(kwargs["config"], Config)
        assert kwargs["config"].signature_version == "s3v4"
        assert kwargs["config"].s3 == {"addressing_style": "path"}

        await s3_module.close_s3_connection()
        fake_ctx.__aexit__.assert_awaited_once_with(None, None, None)

    async def test_edge_init_native_aws_uses_virtual_addressing_and_iam_chain(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        fake_client = MagicMock()
        fake_client.head_bucket = AsyncMock(return_value={})
        fake_ctx = FakeS3ClientContext(fake_client)
        fake_session = FakeAioboto3Session(fake_ctx)

        _reset_s3_state(monkeypatch)
        monkeypatch.setattr(s3_module.aioboto3, "Session", lambda: fake_session)
        monkeypatch.setattr(settings, "S3_ENDPOINT_URL", "")
        monkeypatch.setattr(settings, "S3_PUBLIC_ENDPOINT_URL", None)
        monkeypatch.setattr(settings, "S3_ADDRESSING_STYLE", "auto")
        monkeypatch.setattr(settings, "S3_ACCESS_KEY", None)
        monkeypatch.setattr(settings, "S3_SECRET_KEY", SecretStr(""))

        await s3_module.init_s3_client()

        _, kwargs = fake_session.calls[0]
        assert kwargs["endpoint_url"] is None
        assert kwargs["aws_access_key_id"] is None
        assert kwargs["aws_secret_access_key"] is None
        assert kwargs["config"].s3 == {"addressing_style": "virtual"}

        await s3_module.close_s3_connection()

    @pytest.mark.parametrize(
        ("style", "endpoint", "expected"),
        [
            ("auto", "http://minio:9000", "path"),
            ("auto", None, "virtual"),
            ("path", None, "path"),
            ("virtual", "https://files.example.com", "virtual"),
        ],
    )
    async def test_happy_resolve_s3_addressing_style(
        self,
        monkeypatch: pytest.MonkeyPatch,
        style: str,
        endpoint: str | None,
        expected: str,
    ) -> None:
        monkeypatch.setattr(settings, "S3_ADDRESSING_STYLE", style)
        assert s3_module.resolve_s3_addressing_style(endpoint) == expected

    @pytest.mark.parametrize("verify_ssl", [False, "/etc/ssl/certs/custom-ca.pem"])
    async def test_happy_init_passes_s3_verify_ssl_to_session_client(
        self, monkeypatch: pytest.MonkeyPatch, verify_ssl: bool | str
    ) -> None:
        fake_client = MagicMock()
        fake_client.head_bucket = AsyncMock(return_value={})
        fake_ctx = FakeS3ClientContext(fake_client)
        fake_session = FakeAioboto3Session(fake_ctx)

        _reset_s3_state(monkeypatch)
        monkeypatch.setattr(s3_module.aioboto3, "Session", lambda: fake_session)
        monkeypatch.setattr(settings, "S3_ENDPOINT_URL", "https://minio.local:9000")
        monkeypatch.setattr(settings, "S3_PUBLIC_ENDPOINT_URL", None)
        monkeypatch.setattr(settings, "S3_VERIFY_SSL", verify_ssl)

        await s3_module.init_s3_client()

        _, kwargs = fake_session.calls[0]
        assert kwargs["verify"] == verify_ssl

        await s3_module.close_s3_connection()

    async def test_happy_split_horizon_creates_separate_presigner_client_and_closes_both(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        internal_client = MagicMock()
        internal_client.head_bucket = AsyncMock(return_value={})
        internal_ctx = FakeS3ClientContext(internal_client)

        presigner_client = MagicMock()
        presigner_client.head_bucket = AsyncMock(return_value={})
        presigner_ctx = FakeS3ClientContext(presigner_client)

        fake_session = FakeAioboto3Session(internal_ctx, presigner_ctx)

        _reset_s3_state(monkeypatch)
        monkeypatch.setattr(s3_module.aioboto3, "Session", lambda: fake_session)
        monkeypatch.setattr(settings, "S3_ENDPOINT_URL", "http://minio:9000")
        monkeypatch.setattr(settings, "S3_PUBLIC_ENDPOINT_URL", "http://localhost:9000")
        monkeypatch.setattr(settings, "S3_ADDRESSING_STYLE", "auto")

        await s3_module.init_s3_client()

        assert len(fake_session.calls) == 2
        assert fake_session.calls[0][1]["endpoint_url"] == "http://minio:9000"
        assert fake_session.calls[1][1]["endpoint_url"] == "http://localhost:9000"
        assert s3_module.s3_client() is internal_client
        assert s3_module.s3_presigner_client() is presigner_client
        internal_client.head_bucket.assert_awaited_once()
        # Presigner must NOT make outbound network calls to public endpoint
        presigner_client.head_bucket.assert_not_awaited()

        await s3_module.close_s3_connection()
        internal_ctx.__aexit__.assert_awaited_once_with(None, None, None)
        presigner_ctx.__aexit__.assert_awaited_once_with(None, None, None)
        assert s3_module.s3_client() is None
        assert s3_module.s3_presigner_client() is None

    async def test_edge_matching_public_endpoint_reuses_single_client(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        fake_client = MagicMock()
        fake_client.head_bucket = AsyncMock(return_value={})
        fake_ctx = FakeS3ClientContext(fake_client)
        fake_session = FakeAioboto3Session(fake_ctx)

        _reset_s3_state(monkeypatch)
        monkeypatch.setattr(s3_module.aioboto3, "Session", lambda: fake_session)
        monkeypatch.setattr(settings, "S3_ENDPOINT_URL", "http://minio:9000")
        monkeypatch.setattr(settings, "S3_PUBLIC_ENDPOINT_URL", "http://minio:9000/")

        await s3_module.init_s3_client()

        assert len(fake_session.calls) == 1
        assert s3_module.s3_client() is fake_client
        assert s3_module.s3_presigner_client() is fake_client

        await s3_module.close_s3_connection()

    async def test_sad_presigner_aenter_failure_closes_internal_client(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        internal_client = MagicMock()
        internal_client.head_bucket = AsyncMock(return_value={})
        internal_ctx = FakeS3ClientContext(internal_client)

        presigner_ctx = FakeS3ClientContext(
            MagicMock(), aenter_error=RuntimeError("Presigner init failed")
        )
        fake_session = FakeAioboto3Session(internal_ctx, presigner_ctx)

        _reset_s3_state(monkeypatch)
        monkeypatch.setattr(s3_module.aioboto3, "Session", lambda: fake_session)
        monkeypatch.setattr(settings, "S3_ENDPOINT_URL", "http://minio:9000")
        monkeypatch.setattr(settings, "S3_PUBLIC_ENDPOINT_URL", "http://localhost:9000")

        with pytest.raises(RuntimeError, match="Presigner init failed"):
            await s3_module.init_s3_client()

        internal_ctx.__aexit__.assert_awaited_once_with(None, None, None)
        presigner_ctx.__aexit__.assert_not_awaited()
        assert s3_module.s3_client() is None
        assert s3_module.s3_presigner_client() is None

    async def test_happy_auto_create_bucket_on_404_local_and_regional(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Local/us-east-1 omits LocationConstraint
        fake_client = MagicMock()
        fake_client.head_bucket = AsyncMock(side_effect=_s3_error("404", http_status=404))
        fake_client.create_bucket = AsyncMock(return_value={})
        fake_ctx = FakeS3ClientContext(fake_client)
        fake_session = FakeAioboto3Session(fake_ctx)

        _reset_s3_state(monkeypatch)
        monkeypatch.setattr(s3_module.aioboto3, "Session", lambda: fake_session)
        monkeypatch.setattr(settings, "S3_ENDPOINT_URL", "http://127.0.0.1:9000")
        monkeypatch.setattr(settings, "S3_PUBLIC_ENDPOINT_URL", None)
        monkeypatch.setattr(settings, "S3_BUCKET_NAME", "dev-bucket")
        monkeypatch.setattr(settings, "S3_REGION", "local")
        monkeypatch.setattr(settings, "S3_AUTO_CREATE_BUCKET", True)

        await s3_module.init_s3_client()
        fake_client.create_bucket.assert_awaited_once_with(Bucket="dev-bucket")
        await s3_module.close_s3_connection()

        # Non-us-east-1 cloud region sends LocationConstraint
        regional_client = MagicMock()
        regional_client.head_bucket = AsyncMock(side_effect=_s3_error("NoSuchBucket"))
        regional_client.create_bucket = AsyncMock(return_value={})
        regional_ctx = FakeS3ClientContext(regional_client)
        regional_session = FakeAioboto3Session(regional_ctx)

        monkeypatch.setattr(s3_module.aioboto3, "Session", lambda: regional_session)
        monkeypatch.setattr(settings, "S3_REGION", "ap-southeast-1")

        await s3_module.init_s3_client()
        regional_client.create_bucket.assert_awaited_once_with(
            Bucket="dev-bucket",
            CreateBucketConfiguration={"LocationConstraint": "ap-southeast-1"},
        )
        await s3_module.close_s3_connection()

    async def test_edge_auto_create_bucket_handles_concurrent_creation_race(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        fake_client = MagicMock()
        fake_client.head_bucket = AsyncMock(side_effect=_s3_error("404", http_status=404))
        fake_client.create_bucket = AsyncMock(
            side_effect=_s3_error("BucketAlreadyOwnedByYou")
        )
        fake_ctx = FakeS3ClientContext(fake_client)
        fake_session = FakeAioboto3Session(fake_ctx)

        _reset_s3_state(monkeypatch)
        monkeypatch.setattr(s3_module.aioboto3, "Session", lambda: fake_session)
        monkeypatch.setattr(settings, "S3_PUBLIC_ENDPOINT_URL", None)
        monkeypatch.setattr(settings, "S3_AUTO_CREATE_BUCKET", True)

        await s3_module.init_s3_client()
        assert s3_module.s3_client() is fake_client
        await s3_module.close_s3_connection()

    async def test_sad_auto_create_bucket_does_not_mask_403_or_disabled_404(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # 403 AccessDenied must NOT attempt create_bucket even when auto-create is enabled
        forbidden_client = MagicMock()
        forbidden_client.head_bucket = AsyncMock(
            side_effect=_s3_error("403", http_status=403)
        )
        forbidden_client.create_bucket = AsyncMock()
        forbidden_ctx = FakeS3ClientContext(forbidden_client)

        _reset_s3_state(monkeypatch)
        monkeypatch.setattr(
            s3_module.aioboto3, "Session", lambda: FakeAioboto3Session(forbidden_ctx)
        )
        monkeypatch.setattr(settings, "S3_PUBLIC_ENDPOINT_URL", None)
        monkeypatch.setattr(settings, "S3_AUTO_CREATE_BUCKET", True)

        with pytest.raises(ClientError):
            await s3_module.init_s3_client()
        forbidden_client.create_bucket.assert_not_awaited()
        forbidden_ctx.__aexit__.assert_awaited_once_with(None, None, None)

        # 404 with S3_AUTO_CREATE_BUCKET=False must NOT attempt create_bucket
        missing_client = MagicMock()
        missing_client.head_bucket = AsyncMock(
            side_effect=_s3_error("404", http_status=404)
        )
        missing_client.create_bucket = AsyncMock()
        missing_ctx = FakeS3ClientContext(missing_client)

        monkeypatch.setattr(
            s3_module.aioboto3, "Session", lambda: FakeAioboto3Session(missing_ctx)
        )
        monkeypatch.setattr(settings, "S3_AUTO_CREATE_BUCKET", False)

        with pytest.raises(ClientError):
            await s3_module.init_s3_client()
        missing_client.create_bucket.assert_not_awaited()
        missing_ctx.__aexit__.assert_awaited_once_with(None, None, None)

    async def test_edge_reinit_closes_previous_context_before_opening_new_one(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        first_client = MagicMock()
        first_client.head_bucket = AsyncMock(return_value={})
        first_ctx = FakeS3ClientContext(first_client)

        second_client = MagicMock()
        second_client.head_bucket = AsyncMock(return_value={})
        second_ctx = FakeS3ClientContext(second_client)

        sessions = iter(
            [FakeAioboto3Session(first_ctx), FakeAioboto3Session(second_ctx)]
        )
        _reset_s3_state(monkeypatch)
        monkeypatch.setattr(s3_module.aioboto3, "Session", lambda: next(sessions))
        monkeypatch.setattr(settings, "S3_PUBLIC_ENDPOINT_URL", None)

        await s3_module.init_s3_client()
        assert s3_module.s3_client() is first_client

        await s3_module.init_s3_client()
        first_ctx.__aexit__.assert_awaited_once_with(None, None, None)
        assert s3_module.s3_client() is second_client

        await s3_module.close_s3_connection()
        second_ctx.__aexit__.assert_awaited_once_with(None, None, None)

    async def test_sad_head_bucket_failure_closes_context_clears_singleton_and_reraises(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        fake_client = MagicMock()
        fake_client.head_bucket = AsyncMock(side_effect=RuntimeError("NoSuchBucket"))
        fake_ctx = FakeS3ClientContext(fake_client)
        fake_session = FakeAioboto3Session(fake_ctx)

        _reset_s3_state(monkeypatch)
        monkeypatch.setattr(s3_module.aioboto3, "Session", lambda: fake_session)
        monkeypatch.setattr(settings, "S3_PUBLIC_ENDPOINT_URL", None)

        with pytest.raises(RuntimeError, match="NoSuchBucket"):
            await s3_module.init_s3_client()

        fake_ctx.__aexit__.assert_awaited_once_with(None, None, None)
        assert s3_module.s3_client() is None
        assert s3_module._s3_client_ctx is None

    async def test_sad_aenter_failure_leaves_singleton_none_without_calling_aexit(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        fake_client = MagicMock()
        fake_ctx = FakeS3ClientContext(
            fake_client, aenter_error=ConnectionError("Cannot create S3 session")
        )
        fake_session = FakeAioboto3Session(fake_ctx)

        _reset_s3_state(monkeypatch)
        monkeypatch.setattr(s3_module.aioboto3, "Session", lambda: fake_session)
        monkeypatch.setattr(settings, "S3_PUBLIC_ENDPOINT_URL", None)

        with pytest.raises(ConnectionError, match="Cannot create S3 session"):
            await s3_module.init_s3_client()

        fake_ctx.__aexit__.assert_not_awaited()
        assert s3_module.s3_client() is None
        assert s3_module._s3_client_ctx is None
