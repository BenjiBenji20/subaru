import base64
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import pytest
from fastmcp import Client
from fastmcp.exceptions import ToolError
from tenacity import wait_none

import modules.mcp_server.router.single_step.repository as repo_mod
from database.s3_service import S3StorageService
from modules.mcp_server.context import tool_request_scope
from modules.mcp_server.exceptions import GuardrailError
from modules.mcp_server.router.single_step import (
    InspectImageResponse,
    SingleStepRepository,
    SingleStepService,
    VisionGuardrail,
)
from modules.mcp_server.schema import ToolRequestScope
from modules.mcp_server.server import rag_mcp


def _make_vlm_completion(text: str | None) -> SimpleNamespace:
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=text))]
    )


@pytest.mark.anyio
class TestInspectImageService:
    async def test_cloud_mode_uses_presigned_url_and_returns_analysis(
        self,
        mock_s3_client: MagicMock,
        mock_model_client: MagicMock,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setattr(repo_mod.settings, "RUNNING_LOCALLY", False)
        monkeypatch.setattr(
            repo_mod.settings,
            "S3_ENDPOINT_URL",
            "https://example.storage.supabase.co/storage/v1/s3",
        )
        mock_model_client.chat.completions.create = AsyncMock(
            return_value=_make_vlm_completion("Bar Q3 is 42.5M and Q4 is 51.0M.")
        )

        asset_key = "s3://project-storage/docs/report/fig1.png"
        user_id = uuid4()
        scope = ToolRequestScope(
            user_id=user_id, allowed_asset_keys={asset_key}
        )
        service = SingleStepService(
            repo=SingleStepRepository(
                s3_service=S3StorageService(),
                vlm_client=mock_model_client,
            ),
            vision_guardrail=VisionGuardrail(),
            scope=scope,
        )

        res = await service.inspect_image(
            asset_key=asset_key,
            question="Read the exact Q3 and Q4 bar values.",
        )

        assert isinstance(res, InspectImageResponse)
        assert res.asset_key == asset_key
        assert res.analysis == "Bar Q3 is 42.5M and Q4 is 51.0M."
        mock_s3_client.generate_presigned_url.assert_awaited_once()

        call_kwargs = mock_model_client.chat.completions.create.call_args.kwargs
        user_content = call_kwargs["messages"][1]["content"]
        assert user_content[1]["image_url"]["url"] == (
            "https://s3.example.test/project-storage/test-key"
        )

    async def test_local_mode_inlines_base64_data_uri(
        self,
        mock_s3_client: MagicMock,
        mock_model_client: MagicMock,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setattr(repo_mod.settings, "RUNNING_LOCALLY", True)
        png_bytes = b"\x89PNG\r\n\x1a\nfake-image-payload"
        mock_body = MagicMock()
        mock_body.read = AsyncMock(return_value=png_bytes)
        mock_s3_client.get_object = AsyncMock(
            return_value={"Body": mock_body, "ContentType": "image/png"}
        )
        mock_model_client.chat.completions.create = AsyncMock(
            return_value=_make_vlm_completion("Legend shows APAC in blue.")
        )

        asset_key = "s3://project-storage/docs/local_chart.png"
        service = SingleStepService(
            repo=SingleStepRepository(
                s3_service=S3StorageService(),
                vlm_client=mock_model_client,
            ),
            vision_guardrail=VisionGuardrail(),
        )

        res = await service.inspect_image(
            asset_key=asset_key,
            question="What color represents APAC?",
        )

        assert res.analysis == "Legend shows APAC in blue."
        expected_b64 = base64.b64encode(png_bytes).decode("ascii")
        call_kwargs = mock_model_client.chat.completions.create.call_args.kwargs
        sent_url = call_kwargs["messages"][1]["content"][1]["image_url"]["url"]
        assert sent_url == f"data:image/png;base64,{expected_b64}"

    async def test_local_mode_rejects_oversized_image(
        self,
        mock_s3_client: MagicMock,
        mock_model_client: MagicMock,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setattr(repo_mod.settings, "RUNNING_LOCALLY", True)
        monkeypatch.setattr(repo_mod, "_MAX_IMAGE_BYTES", 10)
        mock_body = MagicMock()
        mock_body.read = AsyncMock(return_value=b"0123456789ABCDEF")
        mock_s3_client.get_object = AsyncMock(
            return_value={"Body": mock_body, "ContentType": "image/png"}
        )

        service = SingleStepService(
            repo=SingleStepRepository(
                s3_service=S3StorageService(),
                vlm_client=mock_model_client,
            ),
            vision_guardrail=VisionGuardrail(),
        )

        with pytest.raises(ValueError, match="exceeds maximum size"):
            await service.inspect_image(
                asset_key="s3://project-storage/docs/huge.png",
                question="Describe it.",
            )

    async def test_blocks_unlisted_asset_key_in_active_scope(
        self,
        mock_s3_client: MagicMock,
        mock_model_client: MagicMock,
    ) -> None:
        user_id = uuid4()
        scope = ToolRequestScope(
            user_id=user_id,
            allowed_asset_keys={"s3://project-storage/docs/allowed.png"},
        )
        service = SingleStepService(
            repo=SingleStepRepository(
                s3_service=S3StorageService(),
                vlm_client=mock_model_client,
            ),
            vision_guardrail=VisionGuardrail(),
            scope=scope,
        )

        with pytest.raises(GuardrailError, match="active retrieved chunks"):
            await service.inspect_image(
                asset_key="s3://project-storage/docs/other.png",
                question="Read this chart.",
            )

    async def test_empty_vlm_reply_returns_safe_fallback(
        self,
        mock_s3_client: MagicMock,
        mock_model_client: MagicMock,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setattr(repo_mod.settings, "RUNNING_LOCALLY", False)
        monkeypatch.setattr(
            repo_mod.settings,
            "S3_ENDPOINT_URL",
            "https://example.storage.supabase.co/storage/v1/s3",
        )
        monkeypatch.setattr(
            SingleStepRepository.analyze_image_with_vlm.retry, "wait", wait_none()
        )
        mock_model_client.chat.completions.create = AsyncMock(
            return_value=_make_vlm_completion("   ")
        )

        service = SingleStepService(
            repo=SingleStepRepository(
                s3_service=S3StorageService(),
                vlm_client=mock_model_client,
            ),
            vision_guardrail=VisionGuardrail(),
        )
        res = await service.inspect_image(
            asset_key="s3://project-storage/docs/blank.png",
            question="Any text?",
        )
        assert "No readable visual details" in res.analysis


@pytest.mark.anyio
class TestInspectImageMCPTool:
    async def test_tool_registered_and_executes_end_to_end(
        self,
        mock_s3_client: MagicMock,
        mock_model_client: MagicMock,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setattr(repo_mod.settings, "RUNNING_LOCALLY", False)
        monkeypatch.setattr(
            repo_mod.settings,
            "S3_ENDPOINT_URL",
            "https://example.storage.supabase.co/storage/v1/s3",
        )
        mock_model_client.chat.completions.create = AsyncMock(
            return_value=_make_vlm_completion("Architecture diagram shows 3 layers.")
        )

        asset_key = "s3://project-storage/docs/arch.png"
        user_id = uuid4()
        async with Client(rag_mcp) as client:
            tools = {t.name: t for t in await client.list_tools()}
            assert "inspect_image" in tools
            tool = tools["inspect_image"]
            assert "single_step" not in (tool.description or "").lower()
            assert tool.output_schema is not None
            tags = set((tool.meta or {}).get("fastmcp", {}).get("tags", []))
            assert {"single_step", "multi_step", "agentic"}.issubset(tags)

            async with tool_request_scope(
                ToolRequestScope(user_id=user_id, allowed_asset_keys={asset_key})
            ):
                result = await client.call_tool(
                    "inspect_image",
                    {
                        "asset_key": asset_key,
                        "question": "How many layers are shown?",
                    },
                )

        parsed = InspectImageResponse.model_validate(result.structured_content)
        assert parsed.asset_key == asset_key
        assert parsed.analysis == "Architecture diagram shows 3 layers."

    async def test_tool_blocks_unauthorized_asset_key(
        self,
        mock_s3_client: MagicMock,
        mock_model_client: MagicMock,
    ) -> None:
        user_id = uuid4()
        async with Client(rag_mcp) as client:
            async with tool_request_scope(
                ToolRequestScope(user_id=user_id, allowed_asset_keys={"s3://project-storage/docs/a.png"})
            ):
                with pytest.raises(ToolError, match="active retrieved chunks"):
                    await client.call_tool(
                        "inspect_image",
                        {
                            "asset_key": "s3://project-storage/docs/b.png",
                            "question": "Read it.",
                        },
                    )
