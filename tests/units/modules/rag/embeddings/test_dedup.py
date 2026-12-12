import hashlib
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock
from uuid import UUID, uuid4

import pytest

from modules.rag.chunkings.schema import DocumentChunk, DocumentMetadata
from core.settings import settings
from modules.rag.embeddings.dedup import Deduplication, DedupResult
from modules.rag.embeddings.schema import EmbeddedChunk


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def make_embedded_chunk(
    *,
    document_id: UUID | None = None,
    source: str = "docs/Q3_Report_v2.pdf",
    content_hash: str | None = "incoming-hash-123",
    vectors: list[float] | None = None,
) -> EmbeddedChunk:
    chunk = DocumentChunk(
        id=uuid4(),
        document_id=document_id or uuid4(),
        type="text",
        content="Sample chunk body",
        embed_text="Sample chunk body",
        metadata=DocumentMetadata(
            source=source,
            page=1,
            content_hash=content_hash,
        ),
    )
    return EmbeddedChunk(chunk=chunk, vectors=vectors or [0.1, 0.2, 0.3])


def make_scored_point(
    *,
    score: float,
    document_id: str | None = "old-doc-1",
    source: str | None = "docs/Q3_Report_v1.pdf",
    uploader: str | None = "alice",
) -> SimpleNamespace:
    payload = {}
    if document_id is not None:
        payload["document_id"] = document_id
    if source is not None:
        payload["source"] = source
    if uploader is not None:
        payload["uploader"] = uploader
    return SimpleNamespace(score=score, payload=payload)


# ---------------------------------------------------------------------------
# Initialization & Schema
# ---------------------------------------------------------------------------


def test_init_defaults_and_custom_params() -> None:
    default = Deduplication()
    assert default.collection_name is None
    assert default.vector_name == "dense"
    assert default.similarity_threshold == 80.0
    assert default.sample_size == 8

    custom = Deduplication(
        collection_name="custom_col",
        vector_name="dense",
        similarity_threshold=85.0,
        sample_size=4,
    )
    assert custom.collection_name == "custom_col"
    assert custom.vector_name == "dense"
    assert custom.similarity_threshold == 85.0
    assert custom.sample_size == 4


def test_dedup_result_defaults() -> None:
    res = DedupResult(is_duplicate=False)
    assert res.match_type == "none"
    assert res.score == 0.0
    assert res.content_hash is None
    assert res.existing_document_id is None


# ---------------------------------------------------------------------------
# compute_file_hash
# ---------------------------------------------------------------------------


def test_compute_file_hash_empty_small_and_multichunk(tmp_path: Path) -> None:
    dedup = Deduplication()

    empty = tmp_path / "empty.bin"
    empty.write_bytes(b"")
    assert dedup.compute_file_hash(empty) == hashlib.sha256(b"").hexdigest()

    small = tmp_path / "small.txt"
    small.write_bytes(b"hello world")
    assert dedup.compute_file_hash(small) == hashlib.sha256(b"hello world").hexdigest()

    large = tmp_path / "large.bin"
    large_bytes = b"0123456789abcdef" * 10_000  # 160 KB (> 64 KB read chunk)
    large.write_bytes(large_bytes)
    assert dedup.compute_file_hash(large) == hashlib.sha256(large_bytes).hexdigest()


def test_compute_file_hash_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        Deduplication().compute_file_hash(tmp_path / "missing.pdf")


# ---------------------------------------------------------------------------
# Stage 1: check_content_matching
# ---------------------------------------------------------------------------


@pytest.mark.anyio
class TestCheckContentMatching:
    async def test_happy_exact_match_via_content_hash(
        self, mock_qdrant_client: MagicMock
    ) -> None:
        record = SimpleNamespace(
            payload={"document_id": "doc-uuid-123", "content_hash": "abc123"}
        )
        mock_qdrant_client.scroll.return_value = ([record], None)

        dedup = Deduplication(collection_name="test_col")
        result = await dedup.check_content_matching(content_hash="abc123")

        assert result.is_duplicate is True
        assert result.match_type == "exact"
        assert result.score == 100.0
        assert result.content_hash == "abc123"
        assert result.existing_document_id == "doc-uuid-123"

        mock_qdrant_client.scroll.assert_awaited_once()
        kwargs = mock_qdrant_client.scroll.call_args.kwargs
        assert kwargs["collection_name"] == "test_col"
        assert kwargs["limit"] == 1
        assert kwargs["with_vectors"] is False
        assert kwargs["scroll_filter"].must[0].key == "content_hash"
        assert kwargs["scroll_filter"].must[0].match.value == "abc123"

    async def test_happy_exact_match_computes_hash_from_path(
        self, mock_qdrant_client: MagicMock, tmp_path: Path
    ) -> None:
        f = tmp_path / "doc.txt"
        f.write_bytes(b"exact content")
        expected_hash = hashlib.sha256(b"exact content").hexdigest()
        mock_qdrant_client.scroll.return_value = (
            [SimpleNamespace(payload={"document_id": "doc-999"})],
            None,
        )

        result = await Deduplication(collection_name="test_col").check_content_matching(path=f)

        assert result.is_duplicate is True
        assert result.content_hash == expected_hash
        assert result.existing_document_id == "doc-999"

    async def test_happy_no_match_returns_not_duplicate(
        self, mock_qdrant_client: MagicMock
    ) -> None:
        mock_qdrant_client.scroll.return_value = ([], None)

        result = await Deduplication(collection_name="test_col").check_content_matching(
            content_hash="fresh-hash"
        )

        assert result.is_duplicate is False
        assert result.match_type == "none"
        assert result.score == 0.0
        assert result.content_hash == "fresh-hash"
        assert result.existing_document_id is None

    async def test_edge_collection_missing_returns_not_duplicate_without_scroll(
        self, mock_qdrant_client: MagicMock
    ) -> None:
        mock_qdrant_client.collection_exists.return_value = False

        result = await Deduplication(collection_name="test_col").check_content_matching(
            content_hash="hash-1"
        )

        assert result.is_duplicate is False
        assert result.content_hash == "hash-1"
        mock_qdrant_client.scroll.assert_not_awaited()

    async def test_edge_hit_with_empty_payload_sets_existing_doc_id_none(
        self, mock_qdrant_client: MagicMock
    ) -> None:
        mock_qdrant_client.scroll.return_value = ([SimpleNamespace(payload=None)], None)

        result = await Deduplication(collection_name="test_col").check_content_matching(
            content_hash="hash-2"
        )

        assert result.is_duplicate is True
        assert result.match_type == "exact"
        assert result.existing_document_id is None

    async def test_sad_missing_both_path_and_content_hash_raises_value_error(
        self, mock_qdrant_client: MagicMock
    ) -> None:
        with pytest.raises(ValueError, match="Provide either 'path' or 'content_hash'"):
            await Deduplication(collection_name="test_col").check_content_matching()

    async def test_sad_missing_collection_name_raises_value_error(
        self, mock_qdrant_client: MagicMock
    ) -> None:
        with pytest.raises(ValueError, match="No Qdrant collection name configured"):
            await Deduplication().check_content_matching(content_hash="hash-no-col")

    async def test_sad_qdrant_scroll_error_propagates(
        self, mock_qdrant_client: MagicMock
    ) -> None:
        mock_qdrant_client.scroll.side_effect = RuntimeError("Qdrant unavailable")

        with pytest.raises(RuntimeError, match="Qdrant unavailable"):
            await Deduplication(collection_name="test_col").check_content_matching(
                content_hash="hash-err"
            )


# ---------------------------------------------------------------------------
# Stage 2: check_vector_similarity, filename & uploader scoring
# ---------------------------------------------------------------------------


@pytest.mark.anyio
class TestCheckVectorSimilarity:
    async def test_edge_empty_chunks_or_missing_collection_returns_empty_dict(
        self, mock_qdrant_client: MagicMock
    ) -> None:
        dedup = Deduplication(collection_name="test_col", vector_name="dense")

        assert await dedup.check_vector_similarity([]) == {}
        mock_qdrant_client.collection_exists.assert_not_awaited()

        mock_qdrant_client.collection_exists.return_value = False
        assert await dedup.check_vector_similarity([make_embedded_chunk()]) == {}
        mock_qdrant_client.query_points.assert_not_awaited()

    async def test_sad_missing_collection_name_raises_value_error(
        self, mock_qdrant_client: MagicMock
    ) -> None:
        dedup = Deduplication(vector_name="dense")
        with pytest.raises(ValueError, match="No Qdrant collection name configured"):
            await dedup.check_vector_similarity([make_embedded_chunk()])
        mock_qdrant_client.collection_exists.assert_not_awaited()

    async def test_happy_scores_candidates_excludes_self_and_dedupes_per_chunk(
        self, mock_qdrant_client: MagicMock
    ) -> None:
        incoming_doc_id = uuid4()
        c1 = make_embedded_chunk(document_id=incoming_doc_id, vectors=[1.0, 0.0])
        c2 = make_embedded_chunk(document_id=incoming_doc_id, vectors=[0.0, 1.0])

        # Chunk 1 hits: self (ignored), missing doc_id (ignored), doc-A twice (0.95 & 0.70 -> keeps 0.95), doc-B (0.40)
        # Chunk 2 hits: doc-A (1.2 -> clamped to 1.0), doc-B absent (0.0)
        mock_qdrant_client.query_points.side_effect = [
            SimpleNamespace(
                points=[
                    make_scored_point(score=1.0, document_id=str(incoming_doc_id)),
                    make_scored_point(score=0.99, document_id=None),
                    make_scored_point(score=0.95, document_id="doc-A", source="a.pdf", uploader="alice"),
                    make_scored_point(score=0.70, document_id="doc-A", source="a.pdf", uploader="alice"),
                    make_scored_point(score=0.40, document_id="doc-B", source="b.pdf", uploader="bob"),
                ]
            ),
            SimpleNamespace(
                points=[
                    make_scored_point(score=1.2, document_id="doc-A", source="a.pdf", uploader="alice"),
                ]
            ),
        ]

        dedup = Deduplication(collection_name="test_col", vector_name="dense")
        candidates = await dedup.check_vector_similarity([c1, c2])

        assert set(candidates.keys()) == {"doc-A", "doc-B"}
        # doc-A avg = (0.95 + 1.0) / 2 = 0.975 -> * 80 = 78.0
        assert candidates["doc-A"]["content_score"] == pytest.approx(78.0)
        assert candidates["doc-A"]["source"] == "a.pdf"
        assert candidates["doc-A"]["uploader"] == "alice"
        # doc-B avg = (0.40 + 0.0) / 2 = 0.20 -> * 80 = 16.0
        assert candidates["doc-B"]["content_score"] == pytest.approx(16.0)

        for call in mock_qdrant_client.query_points.call_args_list:
            assert call.kwargs["using"] == "dense"
            assert call.kwargs["with_vectors"] is False

    async def test_edge_samples_evenly_when_chunks_exceed_sample_size(
        self, mock_qdrant_client: MagicMock
    ) -> None:
        doc_id = uuid4()
        chunks = [
            make_embedded_chunk(document_id=doc_id, vectors=[float(i)])
            for i in range(12)
        ]
        mock_qdrant_client.query_points.return_value = SimpleNamespace(points=[])

        dedup = Deduplication(collection_name="test_col", vector_name="dense", sample_size=3)
        await dedup.check_vector_similarity(chunks)

        assert mock_qdrant_client.query_points.await_count == 3
        queried_vectors = [
            call.kwargs["query"]
            for call in mock_qdrant_client.query_points.call_args_list
        ]
        assert queried_vectors == [[0.0], [4.0], [8.0]]


@pytest.mark.parametrize(
    ("incoming", "stored", "min_expected", "max_expected"),
    [
        ("docs/Report.pdf", "archive/report.docx", 15.0, 15.0),
        ("Q3_Report_v2.pdf", "Q3_Report_v1.pdf", 12.0, 14.9),
        (
            "https://bucket.example.com/files/My%20Doc.pdf?sig=secret",
            r"C:\Users\docs\My Doc.pdf",
            15.0,
            15.0,
        ),
        ("alpha.pdf", "zzzzz.pdf", 0.0, 3.0),
        (None, "doc.pdf", 0.0, 0.0),
        ("doc.pdf", None, 0.0, 0.0),
        ("", "doc.pdf", 0.0, 0.0),
    ],
)
def test_check_filename_similarity_edge_cases(
    incoming: str | None,
    stored: str | None,
    min_expected: float,
    max_expected: float,
) -> None:
    score = Deduplication().check_filename_similarity(incoming, stored)
    assert min_expected <= score <= max_expected


@pytest.mark.parametrize(
    ("incoming", "stored", "expected"),
    [
        ("alice", "alice", 5.0),
        ("  Alice  ", "alice", 5.0),
        ("alice", "bob", 0.0),
        (None, "alice", 0.0),
        ("alice", None, 0.0),
        ("", "alice", 0.0),
    ],
)
def test_check_uploader_match_edge_cases(
    incoming: str | None, stored: str | None, expected: float
) -> None:
    assert Deduplication().check_uploader_match(incoming, stored) == expected


# ---------------------------------------------------------------------------
# Orchestrator: deduplicate()
# ---------------------------------------------------------------------------


@pytest.mark.anyio
class TestDeduplicateOrchestrator:
    async def test_happy_no_embedded_chunks_returns_not_duplicate(
        self, mock_qdrant_client: MagicMock
    ) -> None:
        result = await Deduplication().deduplicate(content_hash="brand-new-hash")

        assert result.is_duplicate is False
        assert result.match_type == "none"
        assert result.score == 0.0
        assert result.content_hash == "brand-new-hash"
        mock_qdrant_client.query_points.assert_not_awaited()

    async def test_happy_stage2_picks_highest_weighted_near_duplicate(
        self, mock_qdrant_client: MagicMock
    ) -> None:
        mock_qdrant_client.scroll.return_value = ([], None)
        # Candidate A: content 0.85 * 80 = 68 + filename 0 + uploader 0 = 68
        # Candidate B: content 0.82 * 80 = 65.6 + filename ~13.75 + uploader 5 = 84.35 (>= 80!)
        mock_qdrant_client.query_points.return_value = SimpleNamespace(
            points=[
                make_scored_point(
                    score=0.85,
                    document_id="doc-A",
                    source="totally_unrelated_xyz.pdf",
                    uploader="charlie",
                ),
                make_scored_point(
                    score=0.82,
                    document_id="doc-B",
                    source="docs/Q3_Report_v1.pdf",
                    uploader="alice",
                ),
            ]
        )

        embedded = [make_embedded_chunk(source="docs/Q3_Report_v2.pdf", content_hash="h-v2")]
        user_collection = settings.user_collection_name(uuid4())
        result = await Deduplication(vector_name="dense").deduplicate(
            content_hash="h-v2",
            embedded_chunks=embedded,
            uploader="alice",
            collection_name=user_collection,
        )

        assert result.is_duplicate is True
        assert result.match_type == "near"
        assert result.existing_document_id == "doc-B"
        assert result.score >= 80.0
        assert result.content_hash == "h-v2"
        assert mock_qdrant_client.query_points.call_args.kwargs["collection_name"] == user_collection

    async def test_edge_stage2_below_threshold_returns_not_duplicate(
        self, mock_qdrant_client: MagicMock
    ) -> None:
        mock_qdrant_client.query_points.return_value = SimpleNamespace(
            points=[
                make_scored_point(
                    score=0.60,
                    document_id="doc-weak",
                    source="other.pdf",
                    uploader="bob",
                )
            ]
        )

        embedded = [make_embedded_chunk(source="fresh.pdf", content_hash="h-fresh")]
        result = await Deduplication(collection_name="test_col", vector_name="dense").deduplicate(
            embedded_chunks=embedded,
            uploader="alice",
        )

        assert result.is_duplicate is False
        assert result.match_type == "none"
        assert result.score < 80.0
        assert result.content_hash == "h-fresh"
        assert result.existing_document_id == "doc-weak"

    async def test_edge_stage2_exact_threshold_80_is_duplicate(
        self, mock_qdrant_client: MagicMock
    ) -> None:
        # 0.75 * 80 = 60.0 + exact filename 15.0 + matching uploader 5.0 = 80.0
        mock_qdrant_client.query_points.return_value = SimpleNamespace(
            points=[
                make_scored_point(
                    score=0.75,
                    document_id="doc-boundary",
                    source="report.pdf",
                    uploader="alice",
                )
            ]
        )

        embedded = [make_embedded_chunk(source="report.pdf", content_hash="h-b")]
        result = await Deduplication(collection_name="test_col", vector_name="dense").deduplicate(
            embedded_chunks=embedded,
            uploader="alice",
        )

        assert result.is_duplicate is True
        assert result.match_type == "near"
        assert result.score == 80.0
        assert result.existing_document_id == "doc-boundary"

    async def test_edge_stage2_no_candidates_or_no_inputs(
        self, mock_qdrant_client: MagicMock
    ) -> None:
        mock_qdrant_client.query_points.return_value = SimpleNamespace(points=[])
        dedup = Deduplication(collection_name="test_col", vector_name="dense")

        empty_res = await dedup.deduplicate()
        assert empty_res.is_duplicate is False
        assert empty_res.match_type == "none"
        assert empty_res.content_hash is None

        no_cand_res = await dedup.deduplicate(embedded_chunks=[make_embedded_chunk()])
        assert no_cand_res.is_duplicate is False
        assert no_cand_res.match_type == "none"

    async def test_per_call_collection_name_isolates_users(
        self, mock_qdrant_client: MagicMock
    ) -> None:
        col_a = settings.user_collection_name(uuid4())
        col_b = settings.user_collection_name(uuid4())
        mock_qdrant_client.query_points.return_value = SimpleNamespace(points=[])

        dedup = Deduplication(collection_name=col_a, vector_name="dense")
        await dedup.deduplicate(
            embedded_chunks=[make_embedded_chunk()],
            collection_name=col_b,
        )

        mock_qdrant_client.collection_exists.assert_awaited_once_with(col_b)
        assert mock_qdrant_client.query_points.call_args.kwargs["collection_name"] == col_b
