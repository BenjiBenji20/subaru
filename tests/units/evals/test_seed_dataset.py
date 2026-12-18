"""Offline unit tests for evals/seed_dataset.py."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

import httpx
from openai import RateLimitError
from PIL import Image
import pytest

from evals.seed_dataset import (
    FallbackVLMConfig,
    ResilientVLMDispatcher,
    discover_dataset_files,
    is_daily_rate_limit_error,
    resolve_mime_type,
    seed_single_file,
)
from modules.rag.chunkings.base import BaseChunker, ImageTask
from modules.rag.chunkings.schema import DocumentChunk, DocumentMetadata
from modules.rag.ingestion_pipeline.schema import ALLOWED_MIME_TYPES


def _make_rate_limit_error(message: str) -> RateLimitError:
    req = httpx.Request("POST", "https://example.test/v1/chat/completions")
    resp = httpx.Response(status_code=429, request=req, text=message)
    return RateLimitError(message=message, response=resp, body={"error": {"message": message}})


class _DummyChunker(BaseChunker):
    def chunk(self, document_id, path=None, source=None, content_hash=None):
        return []


def _make_image_task(label: str) -> ImageTask:
    chunk = DocumentChunk(
        id=uuid4(),
        document_id=uuid4(),
        type="image",
        content=None,
        metadata=DocumentMetadata(source="paper.pdf", page=1, path=f"Figure > {label}"),
    )
    img = Image.new("RGB", (200, 200), color="white")
    return ImageTask(chunk=chunk, image=img, caption=f"Caption for {label}")


def _mock_completion(text: str) -> SimpleNamespace:
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=text))]
    )


def test_discover_dataset_files_filters_supported_and_ignores_temp(tmp_path: Path) -> None:
    (tmp_path / "a.pdf").write_bytes(b"%PDF-1.4 sample")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "notes.md").write_text("# Hello", encoding="utf-8")
    (tmp_path / "sub" / "App.tsx").write_text("export const A = () => <div/>;", encoding="utf-8")
    (tmp_path / "sub" / "script.py").write_text("print('hi')", encoding="utf-8")
    (tmp_path / "sub" / "sheet.xlsx").write_bytes(b"PK\x03\x04dummy")
    (tmp_path / "sub" / "data.csv").write_text("a,b\n1,2\n", encoding="utf-8")

    # Ignored files
    (tmp_path / "~$sheet.xlsx").write_bytes(b"lock")
    (tmp_path / ".DS_Store").write_bytes(b"meta")
    (tmp_path / "empty.md").write_text("", encoding="utf-8")
    (tmp_path / "binary.bin").write_bytes(b"\x00\x01\x02")

    valid, skipped = discover_dataset_files(tmp_path)
    names = [p.name for p in valid]
    assert names == ["a.pdf", "App.tsx", "data.csv", "notes.md", "script.py", "sheet.xlsx"]
    assert len(skipped) == 4

    for path in valid:
        assert resolve_mime_type(path) in ALLOWED_MIME_TYPES

    pdf_only, _ = discover_dataset_files(tmp_path, extensions={"pdf"})
    assert [p.name for p in pdf_only] == ["a.pdf"]


def test_is_daily_rate_limit_error_detection() -> None:
    daily = _make_rate_limit_error("Quota exceeded for metric GenerateRequestsPerDayPerProject")
    rpm = _make_rate_limit_error("Rate limit reached for requests per min (RPM): Limit 15")
    assert is_daily_rate_limit_error(daily) is True
    assert is_daily_rate_limit_error(rpm) is False
    assert is_daily_rate_limit_error(RuntimeError("daily quota")) is False


@pytest.mark.asyncio
async def test_resilient_vlm_dispatcher_sticky_failover_on_daily_quota() -> None:
    primary_client = MagicMock()
    primary_client.chat.completions.create = AsyncMock(
        side_effect=_make_rate_limit_error("You exceeded your current quota per day (RPD).")
    )
    primary_client.close = AsyncMock()

    fallback_client = MagicMock()
    fallback_client.chat.completions.create = AsyncMock(
        side_effect=[
            _mock_completion("Fallback description 1"),
            _mock_completion("Fallback description 2"),
        ]
    )
    fallback_client.close = AsyncMock()

    dispatcher = ResilientVLMDispatcher(
        fallback_config=FallbackVLMConfig(
            model_name="eval-vision-model",
            base_url="https://eval.example/v1",
            api_key="eval-key",
        ),
        max_concurrency=1,
        primary_max_retries=3,
        fallback_max_retries=2,
        base_backoff_sec=0.0,
        primary_client_factory=lambda: primary_client,
        fallback_client_factory=lambda: fallback_client,
    )
    dispatcher.telemetry.set_active_file("paper1.pdf")

    chunker = _DummyChunker()
    tasks = [_make_image_task("fig1"), _make_image_task("fig2")]
    results = await dispatcher.describe_image_chunks(chunker=chunker, image_tasks=tasks, image_from_pdf=True)

    assert len(results) == 2
    assert results[0][0].content == "Fallback description 1"
    assert results[1][0].content == "Fallback description 2"
    # Primary was attempted ONCE (immediate failover on daily quota), never called for image #2
    assert primary_client.chat.completions.create.await_count == 1
    assert fallback_client.chat.completions.create.await_count == 2
    snap = dispatcher.telemetry.snapshot()
    assert snap["using_eval_fallback"] is True
    assert snap["primary_calls"] == 0
    assert snap["fallback_calls"] == 2
    assert snap["failover_triggered_file"] == "paper1.pdf"
    primary_client.close.assert_awaited_once()
    fallback_client.close.assert_awaited_once()


@pytest.mark.asyncio
async def test_resilient_vlm_dispatcher_retries_rpm_then_fails_over() -> None:
    primary_client = MagicMock()
    primary_client.chat.completions.create = AsyncMock(
        side_effect=_make_rate_limit_error("Too many requests (RPM)")
    )
    primary_client.close = AsyncMock()

    fallback_client = MagicMock()
    fallback_client.chat.completions.create = AsyncMock(
        return_value=_mock_completion("Recovered via eval model")
    )
    fallback_client.close = AsyncMock()

    dispatcher = ResilientVLMDispatcher(
        fallback_config=FallbackVLMConfig(
            model_name="eval-vision-model",
            base_url="https://eval.example/v1",
            api_key="eval-key",
        ),
        max_concurrency=1,
        primary_max_retries=2,
        fallback_max_retries=2,
        base_backoff_sec=0.0,
        primary_client_factory=lambda: primary_client,
        fallback_client_factory=lambda: fallback_client,
    )

    chunker = _DummyChunker()
    results = await dispatcher.describe_image_chunks(
        chunker=chunker,
        image_tasks=[_make_image_task("fig_rpm")],
    )
    assert len(results) == 1
    assert results[0][0].content == "Recovered via eval model"
    assert primary_client.chat.completions.create.await_count == 2
    assert dispatcher.telemetry.snapshot()["primary_retries"] == 1
    assert dispatcher.telemetry.snapshot()["fallback_calls"] == 1


def test_patch_base_chunker_restores_original_method() -> None:
    original = BaseChunker.describe_image_chunks
    dispatcher = ResilientVLMDispatcher(fallback_config=None)
    with dispatcher.patch_base_chunker():
        assert BaseChunker.describe_image_chunks is not original
    assert BaseChunker.describe_image_chunks is original


@pytest.mark.asyncio
async def test_seed_single_file_skips_pre_upload_duplicate(tmp_path: Path) -> None:
    sample = tmp_path / "doc.md"
    sample.write_text("# Duplicate Doc\ncontent", encoding="utf-8")
    existing_uuid = uuid4()

    fake_session = AsyncMock()
    fake_session.__aenter__ = AsyncMock(return_value=fake_session)
    fake_session.__aexit__ = AsyncMock(return_value=None)
    fake_factory = MagicMock(return_value=fake_session)

    dispatcher = ResilientVLMDispatcher(fallback_config=None)

    with (
        patch("evals.seed_dataset.postgres_session", return_value=fake_factory),
        patch(
            "evals.seed_dataset.IngestionRepository.compare_hash_content",
            new=AsyncMock(return_value=existing_uuid),
        ),
        patch("evals.seed_dataset.S3StorageService") as mock_s3_cls,
        patch("evals.seed_dataset.IngestionPipelineService") as mock_svc_cls,
    ):
        result = await seed_single_file(
            file_path=sample,
            dataset_root=tmp_path,
            user_id=uuid4(),
            collection_name="rem_user_test",
            upload_source_to_s3=True,
            dry_run=False,
            dispatcher=dispatcher,
        )

    assert result["status"] == "skipped_duplicate"
    assert result["existing_document_id"] == str(existing_uuid)
    mock_s3_cls.assert_not_called()
    mock_svc_cls.assert_not_called()
