from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

import modules.rag.retriever.calibration as cal_mod
from modules.rag.retriever.calibration import (
    CALIBRATION_NEG_DOC,
    CALIBRATION_POS_DOC,
    CALIBRATION_QUERY,
    RerankerAnchors,
    calibrate_reranker,
    clear_calibration_cache,
    get_cached_anchors,
    normalize_score,
)


@pytest.fixture(autouse=True)
def reset_calibration_cache():
    clear_calibration_cache()
    yield
    clear_calibration_cache()


@pytest.fixture
def mock_cal_reranker_client(monkeypatch: pytest.MonkeyPatch) -> AsyncMock:
    mock = AsyncMock()
    monkeypatch.setattr(cal_mod, "reranker_client", mock)
    return mock


@pytest.mark.anyio
class TestCalibrateReranker:
    async def test_happy_calibrates_once_and_caches_per_model(
        self, mock_cal_reranker_client: AsyncMock
    ) -> None:
        mock_cal_reranker_client.return_value = SimpleNamespace(
            results=[
                {"index": 0, "relevance_score": 0.160},
                {"index": 1, "relevance_score": 0.022},
            ]
        )

        anchors = await calibrate_reranker(model_name="model-a")
        cached = await calibrate_reranker(model_name="model-a")

        assert anchors == RerankerAnchors(neg_anchor=0.022, pos_anchor=0.160)
        assert cached is anchors
        assert get_cached_anchors("model-a") is anchors
        mock_cal_reranker_client.assert_awaited_once_with(
            query=CALIBRATION_QUERY,
            documents=[CALIBRATION_POS_DOC, CALIBRATION_NEG_DOC],
            top_k=2,
        )

        # Switching models triggers a fresh probe without overwriting model-a
        mock_cal_reranker_client.return_value = SimpleNamespace(
            results=[
                {"index": 0, "relevance_score": 0.95},
                {"index": 1, "relevance_score": 0.01},
            ]
        )
        anchors_b = await calibrate_reranker(model_name="model-b")
        assert anchors_b == RerankerAnchors(neg_anchor=0.01, pos_anchor=0.95)
        assert get_cached_anchors("model-a") == anchors
        assert mock_cal_reranker_client.await_count == 2

    async def test_happy_force_recalibrates_existing_model(
        self, mock_cal_reranker_client: AsyncMock
    ) -> None:
        mock_cal_reranker_client.side_effect = [
            SimpleNamespace(
                results=[
                    {"index": 0, "relevance_score": 0.15},
                    {"index": 1, "relevance_score": 0.02},
                ]
            ),
            SimpleNamespace(
                results=[
                    {"index": 0, "relevance_score": 0.20},
                    {"index": 1, "relevance_score": 0.03},
                ]
            ),
        ]

        first = await calibrate_reranker(model_name="model-x")
        second = await calibrate_reranker(model_name="model-x", force=True)

        assert first == RerankerAnchors(neg_anchor=0.02, pos_anchor=0.15)
        assert second == RerankerAnchors(neg_anchor=0.03, pos_anchor=0.20)
        assert mock_cal_reranker_client.await_count == 2

    async def test_sad_provider_error_returns_none_without_caching(
        self, mock_cal_reranker_client: AsyncMock
    ) -> None:
        mock_cal_reranker_client.side_effect = RuntimeError("timeout")

        assert await calibrate_reranker(model_name="failing-model") is None
        assert get_cached_anchors("failing-model") is None

    @pytest.mark.parametrize(
        "results",
        [
            None,
            [],
            [{"index": 0, "relevance_score": 0.5}],
            [
                {"index": 0, "relevance_score": 0.05},
                {"index": 1, "relevance_score": 0.05},
            ],
            [
                {"index": 0, "relevance_score": 0.02},
                {"index": 1, "relevance_score": 0.10},
            ],
        ],
    )
    async def test_edge_incomplete_or_degenerate_anchors_return_none(
        self, mock_cal_reranker_client: AsyncMock, results: list | None
    ) -> None:
        mock_cal_reranker_client.return_value = SimpleNamespace(results=results)

        assert await calibrate_reranker(model_name="bad-model") is None
        assert get_cached_anchors("bad-model") is None

    async def test_disabled_reranker_returns_none_without_probing(
        self, mock_cal_reranker_client: AsyncMock, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(cal_mod.settings, "RERANKER_ENABLED", False)
        assert await calibrate_reranker(model_name="model-disabled") is None
        mock_cal_reranker_client.assert_not_awaited()

        monkeypatch.setattr(cal_mod.settings, "RERANKER_ENABLED", True)
        monkeypatch.setattr(cal_mod.settings, "RERANKER_BACKEND", "none")
        assert await calibrate_reranker(model_name="model-none") is None
        mock_cal_reranker_client.assert_not_awaited()


class TestNormalizeScore:
    @pytest.mark.parametrize(
        ("neg", "pos", "off_topic", "direct_hit"),
        [
            (0.022, 0.160, 0.023, 0.123),       # Compressed 0.0NNN–0.1N scale
            (0.0010, 0.0080, 0.0012, 0.0060),   # Very small 0.00NN scale
            (0.01, 0.95, 0.02, 0.85),           # Cohere rerank-v3.5 scale
            (-6.0, 4.0, -5.8, 2.5),             # Unbounded raw logits
        ],
    )
    def test_maps_diverse_model_scales_into_consistent_0_to_1_range(
        self, neg: float, pos: float, off_topic: float, direct_hit: float
    ) -> None:
        anchors = RerankerAnchors(neg_anchor=neg, pos_anchor=pos)

        norm_off = normalize_score(off_topic, anchors)
        norm_hit = normalize_score(direct_hit, anchors)

        assert 0.0 <= norm_off < 0.05
        assert 0.70 <= norm_hit <= 1.0

    def test_clips_out_of_range_scores_and_handles_missing_anchors(self) -> None:
        anchors = RerankerAnchors(neg_anchor=0.02, pos_anchor=0.16)
        assert normalize_score(0.01, anchors) == 0.0
        assert normalize_score(0.25, anchors) == 1.0
        assert normalize_score(0.16, anchors) == 1.0
        assert normalize_score(0.02, anchors) == 0.0

        # None or degenerate anchors pass raw score through untouched
        assert normalize_score(0.42, None) == pytest.approx(0.42)
        assert normalize_score(0.42, RerankerAnchors(neg_anchor=0.5, pos_anchor=0.5)) == pytest.approx(0.42)
