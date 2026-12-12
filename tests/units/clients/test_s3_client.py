from unittest.mock import AsyncMock, MagicMock

import pytest
from botocore.client import Config
from pydantic import SecretStr

import clients.s3_client as s3_module
from core.settings import settings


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

    def __init__(self, ctx: FakeS3ClientContext):
        self.ctx = ctx
        self.calls: list[tuple[tuple, dict]] = []

    def client(self, *args, **kwargs) -> FakeS3ClientContext:
        self.calls.append((args, kwargs))
        return self.ctx


# =======================================================
# Fixture-Backed S3 Client Tests
# =======================================================


@pytest.mark.anyio
class TestMockedS3Client:
    async def test_happy_fixture_replaces_s3_singleton(
        self, mock_s3_client: MagicMock
    ) -> None:
        assert s3_module.s3_client() is mock_s3_client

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
    async def test_edge_s3_client_returns_none_before_init(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(s3_module, "_s3_client", None)
        monkeypatch.setattr(s3_module, "_s3_client_ctx", None)

        assert s3_module.s3_client() is None

    async def test_edge_close_is_noop_when_uninitialized(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(s3_module, "_s3_client", None)
        monkeypatch.setattr(s3_module, "_s3_client_ctx", None)

        await s3_module.close_s3_connection()

        assert s3_module.s3_client() is None
        assert s3_module._s3_client_ctx is None

    async def test_happy_init_uses_configured_settings_and_verifies_bucket(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        fake_client = MagicMock()
        fake_client.head_bucket = AsyncMock(return_value={})
        fake_ctx = FakeS3ClientContext(fake_client)
        fake_session = FakeAioboto3Session(fake_ctx)

        monkeypatch.setattr(s3_module, "_s3_client", None)
        monkeypatch.setattr(s3_module, "_s3_client_ctx", None)
        monkeypatch.setattr(s3_module.aioboto3, "Session", lambda: fake_session)
        monkeypatch.setattr(settings, "S3_SERVICE_PROTOCOL", "s3")
        monkeypatch.setattr(settings, "S3_ENDPOINT_URL", "http://minio.test:9000")
        monkeypatch.setattr(settings, "S3_ACCESS_KEY", SecretStr("minio-access"))
        monkeypatch.setattr(settings, "S3_SECRET_KEY", SecretStr("minio-secret"))
        monkeypatch.setattr(settings, "S3_REGION", "us-east-1")
        monkeypatch.setattr(settings, "S3_BUCKET_NAME", "rag-assets")

        await s3_module.init_s3_client()

        assert s3_module.s3_client() is fake_client
        fake_ctx.__aenter__.assert_awaited_once()
        fake_client.head_bucket.assert_awaited_once_with(Bucket="rag-assets")

        assert len(fake_session.calls) == 1
        args, kwargs = fake_session.calls[0]
        assert args == ("s3",)
        assert kwargs["endpoint_url"] == "http://minio.test:9000"
        assert kwargs["aws_access_key_id"] == "minio-access"
        assert kwargs["aws_secret_access_key"] == "minio-secret"
        assert kwargs["region_name"] == "us-east-1"
        assert isinstance(kwargs["config"], Config)
        assert kwargs["config"].signature_version == "s3v4"
        assert kwargs["config"].s3 == {"addressing_style": "path"}

        await s3_module.close_s3_connection()
        fake_ctx.__aexit__.assert_awaited_once_with(None, None, None)

    async def test_edge_init_passes_none_endpoint_and_none_credentials_for_iam_chain(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        fake_client = MagicMock()
        fake_client.head_bucket = AsyncMock(return_value={})
        fake_ctx = FakeS3ClientContext(fake_client)
        fake_session = FakeAioboto3Session(fake_ctx)

        monkeypatch.setattr(s3_module, "_s3_client", None)
        monkeypatch.setattr(s3_module, "_s3_client_ctx", None)
        monkeypatch.setattr(s3_module.aioboto3, "Session", lambda: fake_session)
        monkeypatch.setattr(settings, "S3_ENDPOINT_URL", "")
        monkeypatch.setattr(settings, "S3_ACCESS_KEY", None)
        monkeypatch.setattr(settings, "S3_SECRET_KEY", SecretStr(""))

        await s3_module.init_s3_client()

        _, kwargs = fake_session.calls[0]
        assert kwargs["endpoint_url"] is None
        assert kwargs["aws_access_key_id"] is None
        assert kwargs["aws_secret_access_key"] is None

        await s3_module.close_s3_connection()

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
        monkeypatch.setattr(s3_module, "_s3_client", None)
        monkeypatch.setattr(s3_module, "_s3_client_ctx", None)
        monkeypatch.setattr(s3_module.aioboto3, "Session", lambda: next(sessions))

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

        monkeypatch.setattr(s3_module, "_s3_client", None)
        monkeypatch.setattr(s3_module, "_s3_client_ctx", None)
        monkeypatch.setattr(s3_module.aioboto3, "Session", lambda: fake_session)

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

        monkeypatch.setattr(s3_module, "_s3_client", None)
        monkeypatch.setattr(s3_module, "_s3_client_ctx", None)
        monkeypatch.setattr(s3_module.aioboto3, "Session", lambda: fake_session)

        with pytest.raises(ConnectionError, match="Cannot create S3 session"):
            await s3_module.init_s3_client()

        fake_ctx.__aexit__.assert_not_awaited()
        assert s3_module.s3_client() is None
        assert s3_module._s3_client_ctx is None
