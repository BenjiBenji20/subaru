import hashlib
import inspect
from pathlib import Path
from typing import Any, BinaryIO

from aiobotocore.response import StreamingBody
from botocore.exceptions import ClientError

from clients.s3_client import require_s3_client, require_s3_presigner_client
from core.settings import settings


async def _write_body_to_file(
    body: Any,
    out_file: BinaryIO,
    hasher: Any,
    chunk_size: int,
) -> None:
    """Stream chunks from an S3 response body into ``out_file`` while updating ``hasher``."""
    iter_chunks = getattr(body, "iter_chunks", None)
    if callable(iter_chunks):
        chunks = iter_chunks(chunk_size=chunk_size)
        if inspect.isasyncgen(chunks):
            async for chunk in chunks:
                if chunk:
                    out_file.write(chunk)
                    hasher.update(chunk)
            return

    data = await body.read()
    if data:
        out_file.write(data)
        hasher.update(data)


# store documents and images
class S3StorageService:

    async def upload_bytes(
        self,
        object_key: str,
        data: bytes,
        content_type: str = "application/octet-stream",
    ) -> str:
        """Upload raw bytes directly to S3 and return the ``s3://bucket/key`` URI."""
        await require_s3_client().put_object(
            Bucket=settings.S3_BUCKET_NAME,
            Key=object_key,
            Body=data,
            ContentType=content_type,
        )
        return f"s3://{settings.S3_BUCKET_NAME}/{object_key}"

    async def download_bytes(self, object_key: str) -> tuple[bytes, str | None]:
        """Download raw object bytes and optional Content-Type directly from S3."""
        response = await require_s3_client().get_object(
            Bucket=settings.S3_BUCKET_NAME,
            Key=object_key,
        )
        body = response["Body"]
        if isinstance(body, StreamingBody):
            async with body as stream:
                data = await stream.read()
        else:
            data = await body.read()
        content_type = response.get("ContentType")
        return data, content_type

    async def download_to_file(
        self,
        object_key: str,
        destination: Path | str,
        *,
        chunk_size: int = 65536,
    ) -> tuple[str, str | None]:
        """Stream an S3 object directly to ``destination`` and return ``(sha256_hex, content_type)``."""
        dest_path = Path(destination)
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        response = await require_s3_client().get_object(
            Bucket=settings.S3_BUCKET_NAME,
            Key=object_key,
        )
        body = response["Body"]
        hasher = hashlib.sha256()

        try:
            with dest_path.open("wb") as out_file:
                if isinstance(body, StreamingBody):
                    async with body as stream:
                        await _write_body_to_file(stream, out_file, hasher, chunk_size)
                else:
                    await _write_body_to_file(body, out_file, hasher, chunk_size)
        except Exception:
            dest_path.unlink(missing_ok=True)
            raise

        return hasher.hexdigest(), response.get("ContentType")

    async def get_file_byte_size(self, object_key: str) -> int | None:
        """
        Returns the object's size in bytes using a lightweight HEAD request.
        Returns None if the object does not exist.
        """
        try:
            response = await require_s3_client().head_object(
                Bucket=settings.S3_BUCKET_NAME,
                Key=object_key,
            )
            return response["ContentLength"]
        except ClientError as ce:
            error_code = ce.response.get("Error", {}).get("Code")
            if error_code in ("404", "NoSuchKey", "NotFound"):
                return None
            raise

    async def generate_upload_url(
        self,
        object_key: str,
        content_type: str,
        expires_in: int = 3600,
    ) -> str:
        """
        Generates a presigned PUT URL for creating OR updating/overwriting a file.
        """
        return await require_s3_presigner_client().generate_presigned_url(
            ClientMethod="put_object",
            Params={
                "Bucket": settings.S3_BUCKET_NAME,
                "Key": object_key,
                "ContentType": content_type,
            },
            ExpiresIn=expires_in,
            HttpMethod="PUT",
        )

    async def generate_update_url(
        self,
        object_key: str,
        content_type: str,
        expires_in: int = 3600,
    ) -> str:
        """
        In S3, updating/replacing an object is identical to uploading to the same key.
        """
        return await self.generate_upload_url(
            object_key=object_key,
            content_type=content_type,
            expires_in=expires_in,
        )

    async def generate_download_url(
        self,
        object_key: str,
        expires_in: int = 3600,
        download_filename: str | None = None,
    ) -> str:
        """
        Generates a presigned GET URL for viewing or downloading a file.
        Pass `download_filename` to force the browser to download instead of previewing inline.
        """
        params = {
            "Bucket": settings.S3_BUCKET_NAME,
            "Key": object_key,
        }

        if download_filename:
            params["ResponseContentDisposition"] = (
                f'attachment; filename="{download_filename}"'
            )

        return await require_s3_presigner_client().generate_presigned_url(
            ClientMethod="get_object",
            Params=params,
            ExpiresIn=expires_in,
            HttpMethod="GET",
        )

    async def generate_delete_url(
        self,
        object_key: str,
        expires_in: int = 300,
    ) -> str:
        """
        Generates a presigned DELETE URL so the client can delete the object directly.
        """
        return await require_s3_presigner_client().generate_presigned_url(
            ClientMethod="delete_object",
            Params={
                "Bucket": settings.S3_BUCKET_NAME,
                "Key": object_key,
            },
            ExpiresIn=expires_in,
            HttpMethod="DELETE",
        )
