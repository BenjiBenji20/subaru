import hashlib
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest
from botocore.exceptions import ClientError

import clients.s3_client as s3_module
from core.settings import settings
from database.s3_service import S3StorageService


def _client_error(code: str | None = None) -> ClientError:
    error_body: dict[str, object] = (
        {"Error": {"Code": code, "Message": f"Simulated {code}"}}
        if code is not None
        else {}
    )
    return ClientError(error_body, "S3Operation")


@pytest.fixture
def service() -> S3StorageService:
    return S3StorageService()


# =======================================================
# get_file_byte_size
# =======================================================


@pytest.mark.anyio
class TestGetFileByteSize:
    async def test_happy_returns_content_length(
        self, service: S3StorageService, mock_s3_client: MagicMock
    ) -> None:
        mock_s3_client.head_object.return_value = {"ContentLength": 4096}

        size = await service.get_file_byte_size("docs/report.pdf")

        assert size == 4096
        mock_s3_client.head_object.assert_awaited_once_with(
            Bucket=settings.S3_BUCKET_NAME,
            Key="docs/report.pdf",
        )

    async def test_edge_returns_zero_for_empty_object(
        self, service: S3StorageService, mock_s3_client: MagicMock
    ) -> None:
        mock_s3_client.head_object.return_value = {"ContentLength": 0}

        size = await service.get_file_byte_size("docs/empty.txt")

        assert size == 0

    @pytest.mark.parametrize("error_code", ["404", "NoSuchKey", "NotFound"])
    async def test_edge_returns_none_for_missing_object_error_codes(
        self,
        service: S3StorageService,
        mock_s3_client: MagicMock,
        error_code: str,
    ) -> None:
        mock_s3_client.head_object.side_effect = _client_error(error_code)

        size = await service.get_file_byte_size("docs/missing.pdf")

        assert size is None

    @pytest.mark.parametrize("error_code", ["403", "AccessDenied", "500", None])
    async def test_sad_reraises_non_not_found_client_error(
        self,
        service: S3StorageService,
        mock_s3_client: MagicMock,
        error_code: str | None,
    ) -> None:
        mock_s3_client.head_object.side_effect = _client_error(error_code)

        with pytest.raises(ClientError):
            await service.get_file_byte_size("docs/forbidden.pdf")

    async def test_sad_propagates_unexpected_error(
        self, service: S3StorageService, mock_s3_client: MagicMock
    ) -> None:
        mock_s3_client.head_object.side_effect = RuntimeError("S3 timeout")

        with pytest.raises(RuntimeError, match="S3 timeout"):
            await service.get_file_byte_size("docs/report.pdf")

    async def test_sad_raises_runtime_error_when_s3_client_uninitialized(
        self,
        service: S3StorageService,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
    ) -> None:
        monkeypatch.setattr(s3_module, "_s3_client", None)
        monkeypatch.setattr(s3_module, "_s3_presigner_client", None)

        with pytest.raises(RuntimeError, match="S3 client is not initialized"):
            await service.get_file_byte_size("docs/report.pdf")
        with pytest.raises(RuntimeError, match="S3 client is not initialized"):
            await service.upload_bytes("docs/report.pdf", b"abc")
        with pytest.raises(RuntimeError, match="S3 client is not initialized"):
            await service.download_bytes("docs/report.pdf")
        with pytest.raises(RuntimeError, match="S3 client is not initialized"):
            await service.download_to_file("docs/report.pdf", tmp_path / "out.pdf")
        with pytest.raises(RuntimeError, match="S3 client is not initialized"):
            await service.generate_upload_url("docs/report.pdf", "application/pdf")
        with pytest.raises(RuntimeError, match="S3 client is not initialized"):
            await service.generate_download_url("docs/report.pdf")
        with pytest.raises(RuntimeError, match="S3 client is not initialized"):
            await service.generate_delete_url("docs/report.pdf")


# =======================================================
# generate_upload_url & generate_update_url
# =======================================================


@pytest.mark.anyio
class TestGenerateUploadAndUpdateUrl:
    async def test_happy_generate_upload_url_defaults(
        self, service: S3StorageService, mock_s3_client: MagicMock
    ) -> None:
        mock_s3_client.generate_presigned_url.return_value = (
            "https://s3.example.test/upload-url"
        )

        url = await service.generate_upload_url(
            object_key="docs/new.pdf",
            content_type="application/pdf",
        )

        assert url == "https://s3.example.test/upload-url"
        mock_s3_client.generate_presigned_url.assert_awaited_once_with(
            ClientMethod="put_object",
            Params={
                "Bucket": settings.S3_BUCKET_NAME,
                "Key": "docs/new.pdf",
                "ContentType": "application/pdf",
            },
            ExpiresIn=3600,
            HttpMethod="PUT",
        )

    async def test_happy_generate_upload_url_custom_expiry_and_bucket(
        self,
        service: S3StorageService,
        mock_s3_client: MagicMock,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setattr(settings, "S3_BUCKET_NAME", "custom-rag-bucket")
        mock_s3_client.generate_presigned_url.return_value = (
            "https://s3.example.test/custom-upload"
        )

        url = await service.generate_upload_url(
            object_key="images/chart.png",
            content_type="image/png",
            expires_in=600,
        )

        assert url == "https://s3.example.test/custom-upload"
        mock_s3_client.generate_presigned_url.assert_awaited_once_with(
            ClientMethod="put_object",
            Params={
                "Bucket": "custom-rag-bucket",
                "Key": "images/chart.png",
                "ContentType": "image/png",
            },
            ExpiresIn=600,
            HttpMethod="PUT",
        )

    async def test_happy_generate_update_url_uses_put_presigned_url(
        self, service: S3StorageService, mock_s3_client: MagicMock
    ) -> None:
        mock_s3_client.generate_presigned_url.return_value = (
            "https://s3.example.test/update-url"
        )

        url = await service.generate_update_url(
            object_key="docs/report.pdf",
            content_type="application/pdf",
            expires_in=900,
        )

        assert url == "https://s3.example.test/update-url"
        mock_s3_client.generate_presigned_url.assert_awaited_once_with(
            ClientMethod="put_object",
            Params={
                "Bucket": settings.S3_BUCKET_NAME,
                "Key": "docs/report.pdf",
                "ContentType": "application/pdf",
            },
            ExpiresIn=900,
            HttpMethod="PUT",
        )

    async def test_sad_generate_upload_url_propagates_client_error(
        self, service: S3StorageService, mock_s3_client: MagicMock
    ) -> None:
        mock_s3_client.generate_presigned_url.side_effect = _client_error("403")

        with pytest.raises(ClientError):
            await service.generate_upload_url("docs/a.pdf", "application/pdf")


# =======================================================
# generate_download_url
# =======================================================


@pytest.mark.anyio
class TestGenerateDownloadUrl:
    async def test_happy_inline_preview_omits_content_disposition(
        self, service: S3StorageService, mock_s3_client: MagicMock
    ) -> None:
        mock_s3_client.generate_presigned_url.return_value = (
            "https://s3.example.test/preview-url"
        )

        url = await service.generate_download_url("docs/report.pdf")

        assert url == "https://s3.example.test/preview-url"
        mock_s3_client.generate_presigned_url.assert_awaited_once_with(
            ClientMethod="get_object",
            Params={
                "Bucket": settings.S3_BUCKET_NAME,
                "Key": "docs/report.pdf",
            },
            ExpiresIn=3600,
            HttpMethod="GET",
        )

    async def test_happy_with_download_filename_sets_attachment_disposition(
        self, service: S3StorageService, mock_s3_client: MagicMock
    ) -> None:
        mock_s3_client.generate_presigned_url.return_value = (
            "https://s3.example.test/download-url"
        )

        url = await service.generate_download_url(
            object_key="docs/abc123.pdf",
            expires_in=120,
            download_filename="Q3 Report.pdf",
        )

        assert url == "https://s3.example.test/download-url"
        mock_s3_client.generate_presigned_url.assert_awaited_once_with(
            ClientMethod="get_object",
            Params={
                "Bucket": settings.S3_BUCKET_NAME,
                "Key": "docs/abc123.pdf",
                "ResponseContentDisposition": 'attachment; filename="Q3 Report.pdf"',
            },
            ExpiresIn=120,
            HttpMethod="GET",
        )

    async def test_edge_empty_download_filename_omits_content_disposition(
        self, service: S3StorageService, mock_s3_client: MagicMock
    ) -> None:
        await service.generate_download_url(
            object_key="docs/report.pdf",
            download_filename="",
        )

        call_kwargs = mock_s3_client.generate_presigned_url.await_args.kwargs
        assert "ResponseContentDisposition" not in call_kwargs["Params"]

    async def test_sad_generate_download_url_propagates_client_error(
        self, service: S3StorageService, mock_s3_client: MagicMock
    ) -> None:
        mock_s3_client.generate_presigned_url.side_effect = _client_error("500")

        with pytest.raises(ClientError):
            await service.generate_download_url("docs/report.pdf")


# =======================================================
# generate_delete_url
# =======================================================


@pytest.mark.anyio
class TestGenerateDeleteUrl:
    async def test_happy_default_expiration(
        self, service: S3StorageService, mock_s3_client: MagicMock
    ) -> None:
        mock_s3_client.generate_presigned_url.return_value = (
            "https://s3.example.test/delete-url"
        )

        url = await service.generate_delete_url("docs/old.pdf")

        assert url == "https://s3.example.test/delete-url"
        mock_s3_client.generate_presigned_url.assert_awaited_once_with(
            ClientMethod="delete_object",
            Params={
                "Bucket": settings.S3_BUCKET_NAME,
                "Key": "docs/old.pdf",
            },
            ExpiresIn=300,
            HttpMethod="DELETE",
        )

    async def test_happy_custom_expiration(
        self, service: S3StorageService, mock_s3_client: MagicMock
    ) -> None:
        mock_s3_client.generate_presigned_url.return_value = (
            "https://s3.example.test/delete-short"
        )

        url = await service.generate_delete_url("docs/old.pdf", expires_in=90)

        assert url == "https://s3.example.test/delete-short"
        mock_s3_client.generate_presigned_url.assert_awaited_once_with(
            ClientMethod="delete_object",
            Params={
                "Bucket": settings.S3_BUCKET_NAME,
                "Key": "docs/old.pdf",
            },
            ExpiresIn=90,
            HttpMethod="DELETE",
        )

    async def test_sad_generate_delete_url_propagates_client_error(
        self, service: S3StorageService, mock_s3_client: MagicMock
    ) -> None:
        mock_s3_client.generate_presigned_url.side_effect = _client_error("403")

        with pytest.raises(ClientError):
            await service.generate_delete_url("docs/old.pdf")


# =======================================================
# Split-Horizon Presigner Routing & Direct Streaming
# =======================================================


@pytest.mark.anyio
class TestSplitHorizonAndStreaming:
    async def test_happy_split_horizon_routes_presigning_to_public_client_and_io_to_internal_client(
        self,
        service: S3StorageService,
        mock_s3_client: MagicMock,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        presigner = MagicMock()
        presigner.generate_presigned_url = AsyncMock(
            return_value="https://public.example.test/signed"
        )
        monkeypatch.setattr(s3_module, "_s3_presigner_client", presigner)

        mock_s3_client.head_object.return_value = {"ContentLength": 123}
        assert await service.get_file_byte_size("docs/a.pdf") == 123
        mock_s3_client.head_object.assert_awaited_once()

        upload_url = await service.generate_upload_url("docs/a.pdf", "application/pdf")
        download_url = await service.generate_download_url("docs/a.pdf")
        delete_url = await service.generate_delete_url("docs/a.pdf")

        assert upload_url == "https://public.example.test/signed"
        assert download_url == "https://public.example.test/signed"
        assert delete_url == "https://public.example.test/signed"
        assert presigner.generate_presigned_url.await_count == 3
        mock_s3_client.generate_presigned_url.assert_not_awaited()

    async def test_happy_download_to_file_streams_iter_chunks_and_computes_sha256(
        self,
        service: S3StorageService,
        mock_s3_client: MagicMock,
        tmp_path: Path,
    ) -> None:
        class _StreamingBodyStub:
            async def iter_chunks(self, chunk_size: int = 65536):
                assert chunk_size == 4
                yield b"part1-"
                yield b"part2-"
                yield b"part3"

        mock_s3_client.get_object.return_value = {
            "Body": _StreamingBodyStub(),
            "ContentType": "application/pdf",
        }
        dest = tmp_path / "nested" / "streamed.pdf"

        digest, content_type = await service.download_to_file(
            "rag/document/streamed.pdf", dest, chunk_size=4
        )

        expected = b"part1-part2-part3"
        assert dest.read_bytes() == expected
        assert digest == hashlib.sha256(expected).hexdigest()
        assert content_type == "application/pdf"
        mock_s3_client.get_object.assert_awaited_once_with(
            Bucket=settings.S3_BUCKET_NAME,
            Key="rag/document/streamed.pdf",
        )

    async def test_happy_download_to_file_falls_back_to_read_for_mock_body(
        self,
        service: S3StorageService,
        mock_s3_client: MagicMock,
        tmp_path: Path,
    ) -> None:
        payload = b"%PDF-1.4 mock-bytes"
        mock_body = MagicMock()
        mock_body.read = AsyncMock(return_value=payload)
        mock_s3_client.get_object.return_value = {
            "Body": mock_body,
            "ContentType": "application/pdf",
        }
        dest = tmp_path / "fallback.pdf"

        digest, content_type = await service.download_to_file("docs/fallback.pdf", dest)

        assert dest.read_bytes() == payload
        assert digest == hashlib.sha256(payload).hexdigest()
        assert content_type == "application/pdf"

    async def test_sad_download_to_file_removes_partial_file_on_stream_error(
        self,
        service: S3StorageService,
        mock_s3_client: MagicMock,
        tmp_path: Path,
    ) -> None:
        class _BrokenStream:
            async def iter_chunks(self, chunk_size: int = 65536):
                yield b"partial"
                raise RuntimeError("Connection reset mid-stream")

        mock_s3_client.get_object.return_value = {
            "Body": _BrokenStream(),
            "ContentType": "application/pdf",
        }
        dest = tmp_path / "broken.pdf"

        with pytest.raises(RuntimeError, match="Connection reset mid-stream"):
            await service.download_to_file("docs/broken.pdf", dest)

        assert not dest.exists()
