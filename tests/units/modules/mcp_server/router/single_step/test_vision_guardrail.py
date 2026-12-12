from uuid import uuid4

import pytest

from modules.mcp_server.exceptions import GuardrailError
from modules.mcp_server.router.single_step import VisionGuardrail
from modules.mcp_server.schema import ToolRequestScope


@pytest.fixture
def guardrail() -> VisionGuardrail:
    return VisionGuardrail(max_question_length=200)


class TestVisionGuardrail:
    def test_accepts_valid_s3_key_without_scope(self, guardrail: VisionGuardrail) -> None:
        params = guardrail.validate(
            asset_key="  s3://hybrid-agentic-rag/docs/doc1/page_2_img_1.png  ",
            question="  What are the Q3 bar heights?  ",
        )
        assert params.asset_key == "s3://hybrid-agentic-rag/docs/doc1/page_2_img_1.png"
        assert params.object_key == "docs/doc1/page_2_img_1.png"
        assert params.question == "What are the Q3 bar heights?"

    def test_allows_key_present_in_active_scope(self, guardrail: VisionGuardrail) -> None:
        user_id = uuid4()
        scope = ToolRequestScope(
            user_id=user_id,
            allowed_asset_keys={"s3://bucket/docs/chart.png"},
        )
        params = guardrail.validate(
            asset_key="s3://bucket/docs/chart.png",
            question="Explain the legend.",
            scope=scope,
        )
        assert params.object_key == "docs/chart.png"

    def test_rejects_key_missing_from_active_scope(self, guardrail: VisionGuardrail) -> None:
        user_id = uuid4()
        scope = ToolRequestScope(
            user_id=user_id,
            allowed_asset_keys={"s3://bucket/docs/chart_a.png"},
        )
        with pytest.raises(GuardrailError, match="active retrieved chunks"):
            guardrail.validate(
                asset_key="s3://bucket/docs/secret_chart.png",
                question="Read this image.",
                scope=scope,
            )

    @pytest.mark.parametrize(
        "bad_key",
        [
            "",
            "   ",
            "https://example.com/image.png",
            "s3://bucket-only",
            "s3://bucket/",
            "s3:///missing-bucket.png",
            "s3://bucket/docs/../secrets/key.png",
            "s3://bucket/docs/img\x00.png",
        ],
    )
    def test_rejects_invalid_asset_keys(
        self,
        guardrail: VisionGuardrail,
        bad_key: str,
    ) -> None:
        with pytest.raises(GuardrailError):
            guardrail.validate(asset_key=bad_key, question="Describe it.")

    def test_rejects_empty_or_oversized_question(self, guardrail: VisionGuardrail) -> None:
        with pytest.raises(GuardrailError, match="question"):
            guardrail.validate(asset_key="s3://bucket/a.png", question="   ")

        with pytest.raises(GuardrailError, match="maximum allowed length"):
            guardrail.validate(asset_key="s3://bucket/a.png", question="x" * 201)
