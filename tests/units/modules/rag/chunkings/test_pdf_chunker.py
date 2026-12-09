import hashlib
from pathlib import Path
from types import SimpleNamespace
from typing import Any, get_args, get_origin, get_type_hints
from unittest.mock import MagicMock
from uuid import NAMESPACE_URL, UUID, uuid4, uuid5

import pytest

from docling.chunking import HybridChunker
from docling.datamodel.base_models import InputFormat
from docling_core.transforms.chunker.tokenizer.openai import OpenAITokenizer
from docling_core.types.doc.base import BoundingBox, CoordOrigin
from docling_core.types.doc.document import (
    DoclingDocument,
    DocumentOrigin,
    ProvenanceItem,
    TableCell,
    TableData,
)
from docling_core.types.doc.labels import DocItemLabel
from llama_index.core.schema import NodeRelationship, RelatedNodeInfo, TextNode
from llama_index.node_parser.docling import DoclingNodeParser
from pydantic import ValidationError

from modules.rag.chunkings.base import BaseChunker
from modules.rag.chunkings.pdf_chunker import PDFChunker
from modules.rag.chunkings.schema import AssetMetadata, DocumentChunk, DocumentMetadata


@pytest.fixture
def pdf_chunker() -> PDFChunker:
    return PDFChunker("nonexistent/sample.pdf")


@pytest.fixture
def sample_doc() -> DoclingDocument:
    """Realistic DoclingDocument with headings, text paragraphs, and a captioned table."""
    doc = DoclingDocument(
        name="sample",
        origin=DocumentOrigin(
            mimetype="application/pdf",
            binary_hash=987654321,
            filename="sample.pdf",
        ),
    )
    doc.add_heading(text="Results", level=1)
    doc.add_heading(text="Model Comparison", level=2)
    doc.add_text(
        label=DocItemLabel.TEXT,
        text="First paragraph describing model accuracy.",
        prov=ProvenanceItem(
            page_no=1,
            bbox=BoundingBox(
                l=10.2, t=20.8, r=300.1, b=60.4, coord_origin=CoordOrigin.TOPLEFT
            ),
            charspan=(0, 40),
        ),
    )
    doc.add_text(
        label=DocItemLabel.TEXT,
        text="Second paragraph discussing latency trade-offs.",
        prov=ProvenanceItem(
            page_no=2,
            bbox=BoundingBox(
                l=12.0, t=80.0, r=310.0, b=120.0, coord_origin=CoordOrigin.TOPLEFT
            ),
            charspan=(0, 47),
        ),
    )
    cap_tbl = doc.add_text(
        label=DocItemLabel.CAPTION,
        text="Table 1: Benchmark results",
        prov=ProvenanceItem(
            page_no=3,
            bbox=BoundingBox(
                l=1.0, t=2.0, r=3.0, b=4.0, coord_origin=CoordOrigin.TOPLEFT
            ),
            charspan=(0, 26),
        ),
    )
    tbl_data = TableData(
        num_rows=2,
        num_cols=2,
        table_cells=[
            TableCell(
                text="Model",
                start_row_offset_idx=0,
                end_row_offset_idx=1,
                start_col_offset_idx=0,
                end_col_offset_idx=1,
                column_header=True,
            ),
            TableCell(
                text="Score",
                start_row_offset_idx=0,
                end_row_offset_idx=1,
                start_col_offset_idx=1,
                end_col_offset_idx=2,
                column_header=True,
            ),
            TableCell(
                text="Alpha",
                start_row_offset_idx=1,
                end_row_offset_idx=2,
                start_col_offset_idx=0,
                end_col_offset_idx=1,
            ),
            TableCell(
                text="0.95",
                start_row_offset_idx=1,
                end_row_offset_idx=2,
                start_col_offset_idx=1,
                end_col_offset_idx=2,
            ),
        ],
    )
    doc.add_table(
        data=tbl_data,
        caption=cap_tbl,
        prov=ProvenanceItem(
            page_no=3,
            bbox=BoundingBox(
                l=15.6, t=100.4, r=400.9, b=250.2, coord_origin=CoordOrigin.TOPLEFT
            ),
            charspan=(0, 0),
        ),
    )
    return doc


# ---------------------------------------------------------------------------
# Initialization
# ---------------------------------------------------------------------------


def test_init_does_not_check_path_existence(monkeypatch):
    def fail_exists(self):
        raise AssertionError("Path.exists() must not be called")

    monkeypatch.setattr(Path, "exists", fail_exists)

    chunker = PDFChunker("does/not/exist/report.pdf")
    assert isinstance(chunker, BaseChunker)
    assert isinstance(chunker.path, Path)
    assert chunker.path == Path("does/not/exist/report.pdf")
    assert chunker.source == str(Path("does/not/exist/report.pdf"))


def test_init_with_no_path_and_custom_source():
    reusable = PDFChunker()
    assert reusable.path is None
    assert reusable.source is None

    with_source = PDFChunker(
        path="tmp/downloaded.pdf",
        source="https://bucket.example.com/docs/report.pdf",
    )
    assert with_source.path == Path("tmp/downloaded.pdf")
    assert with_source.source == "https://bucket.example.com/docs/report.pdf"


@pytest.mark.parametrize(
    "url",
    [
        "https://example.com/papers/Ann Frank.pdf",
        "http://example.com/papers/sample.pdf",
    ],
)
def test_init_preserves_urls_as_str(url):
    chunker = PDFChunker(url)
    assert isinstance(chunker.path, str)
    assert chunker.path == url
    assert chunker.source == url


def test_init_forwards_pdf_pipeline_and_hybrid_chunker_options():
    chunker = PDFChunker(
        "sample.pdf",
        do_ocr=True,
        do_tbl_structure=False,
        max_tokens=256,
        merge_peers=False,
    )
    pdf_option = chunker.converter.format_to_options[InputFormat.PDF]
    assert pdf_option.pipeline_options.do_ocr is True
    assert pdf_option.pipeline_options.do_table_structure is False

    assert isinstance(chunker.node_parser, DoclingNodeParser)
    assert isinstance(chunker.node_parser.chunker, HybridChunker)
    assert isinstance(chunker.node_parser.chunker.tokenizer, OpenAITokenizer)
    assert chunker.node_parser.chunker.max_tokens == 256
    assert chunker.node_parser.chunker.merge_peers is False


# ---------------------------------------------------------------------------
# Method Return Type vs Actual Return Type
# ---------------------------------------------------------------------------


def test_chunk_return_type_matches_annotation(pdf_chunker, sample_doc, monkeypatch):
    ret_hint = get_type_hints(PDFChunker.chunk)["return"]
    assert get_origin(ret_hint) is list
    assert get_args(ret_hint) == (DocumentChunk,)

    monkeypatch.setattr(
        pdf_chunker.converter,
        "convert",
        lambda *args, **kwargs: SimpleNamespace(document=sample_doc),
    )
    doc_id = uuid4()
    result = pdf_chunker.chunk(document_id=doc_id)

    assert isinstance(result, list)
    assert len(result) > 0
    assert all(isinstance(item, DocumentChunk) for item in result)
    assert all(item.document_id == doc_id for item in result)


def test_helper_return_types_match_annotations(pdf_chunker):
    node = TextNode(
        id_=str(uuid4()),
        text="Sample text",
        metadata={
            "headings": ["Intro"],
            "doc_items": [
                {
                    "label": "table",
                    "prov": [
                        {
                            "page_no": 1,
                            "bbox": {"l": 1.1, "t": 2.2, "r": 3.3, "b": 4.4},
                        }
                    ],
                }
            ],
            "origin": {"binary_hash": 42},
        },
    )

    ntc_hint = get_type_hints(PDFChunker._node_to_chunk)["return"]
    assert get_origin(ntc_hint) is tuple
    assert get_args(ntc_hint) == (DocumentChunk, int)
    doc_id = uuid4()
    chunk, counter = pdf_chunker._node_to_chunk(doc_id, node, "src.pdf", 0)
    assert isinstance(chunk, DocumentChunk)
    assert chunk.document_id == doc_id
    assert type(counter) is int

    assert set(get_args(get_type_hints(PDFChunker.to_uuid)["return"])) == {
        UUID,
        type(None),
    }
    assert isinstance(pdf_chunker.to_uuid(str(uuid4())), UUID)
    assert pdf_chunker.to_uuid(None) is None

    assert get_type_hints(PDFChunker._resolve_chunk_type)["return"] is str
    assert isinstance(pdf_chunker._resolve_chunk_type(node.metadata["doc_items"]), str)

    assert set(get_args(get_type_hints(PDFChunker._extract_page)["return"])) == {
        int,
        type(None),
    }
    assert type(pdf_chunker._extract_page(node.metadata["doc_items"])) is int
    assert pdf_chunker._extract_page([]) is None

    bbox_hint = get_type_hints(PDFChunker._extract_bbox)["return"]
    assert get_origin(bbox_hint) is list
    assert get_args(bbox_hint) == (int,)
    bbox = pdf_chunker._extract_bbox(node.metadata["doc_items"])
    assert isinstance(bbox, list)
    assert all(type(coord) is int for coord in bbox)

    assert set(get_args(get_type_hints(PDFChunker._build_embed_text)["return"])) == {
        str,
        type(None),
    }
    assert isinstance(
        pdf_chunker._build_embed_text("text", "hello", {"headings": ["H"]}), str
    )
    assert pdf_chunker._build_embed_text("text", "", {}) is None

    assert get_type_hints(PDFChunker.extract_content_hash)["return"] is str
    assert isinstance(
        pdf_chunker.extract_content_hash(node, node.metadata, "hello"), str
    )


# ---------------------------------------------------------------------------
# Happy Paths
# ---------------------------------------------------------------------------


def test_chunk_default_parser_maps_all_fields(sample_doc, monkeypatch):
    source_url = "https://example.com/Ann Frank.pdf"
    chunker = PDFChunker(source_url, merge_peers=False)
    monkeypatch.setattr(
        chunker.converter,
        "convert",
        lambda *args, **kwargs: SimpleNamespace(document=sample_doc),
    )

    doc_id = uuid4()
    chunks = chunker.chunk(document_id=doc_id)

    assert len(chunks) == 3

    doc_ids = {c.document_id for c in chunks}
    assert doc_ids == {doc_id}

    parent_ids = {c.metadata.parent_id for c in chunks}
    assert len(parent_ids) == 1
    assert next(iter(parent_ids)) is not None
    for c in chunks:
        assert c.metadata.source == source_url
        assert c.metadata.path == "Results > Model Comparison"
        assert c.metadata.content_hash == "987654321"

    # Linked-list neighbor pointers
    assert chunks[0].metadata.prev_id is None
    assert chunks[0].metadata.next_id == chunks[1].id
    assert chunks[1].metadata.prev_id == chunks[0].id
    assert chunks[1].metadata.next_id == chunks[2].id
    assert chunks[2].metadata.prev_id == chunks[1].id
    assert chunks[2].metadata.next_id is None

    # Text chunk
    assert chunks[0].type == "text"
    assert chunks[0].metadata.page == 1
    assert chunks[0].content == "First paragraph describing model accuracy."
    assert (
        chunks[0].embed_text
        == "Results > Model Comparison\nFirst paragraph describing model accuracy."
    )
    assert chunks[0].asset_metadata is None

    # Second text chunk
    assert chunks[1].type == "text"
    assert chunks[1].metadata.page == 2
    assert chunks[1].asset_metadata is None

    # Table chunk (prefers table bbox over caption bbox)
    assert chunks[2].type == "table"
    assert chunks[2].metadata.page == 3
    assert chunks[2].asset_metadata is not None
    assert chunks[2].asset_metadata.bbox == [16, 100, 401, 250]
    assert chunks[2].asset_metadata.asset_id == "ann-frank_987654321_001"
    assert chunks[2].asset_metadata.asset_key is None
    assert "Results > Model Comparison" in chunks[2].embed_text
    assert "Table 1: Benchmark results" in chunks[2].embed_text
    assert "Alpha, Score = 0.95" in chunks[2].embed_text


def test_chunk_merges_peers_when_enabled(sample_doc, monkeypatch):
    chunker = PDFChunker("docs/paper.pdf", max_tokens=512, merge_peers=True)
    monkeypatch.setattr(
        chunker.converter,
        "convert",
        lambda *args, **kwargs: SimpleNamespace(document=sample_doc),
    )

    chunks = chunker.chunk(document_id=uuid4())

    assert len(chunks) == 1
    assert isinstance(chunks[0], DocumentChunk)
    assert "First paragraph" in (chunks[0].content or "")
    assert "Second paragraph" in (chunks[0].content or "")


def test_chunk_reusable_instance_with_path_and_source_override(sample_doc, monkeypatch):
    reusable = PDFChunker()
    seen_paths: list[Path | str] = []

    def fake_convert(source, *args, **kwargs):
        seen_paths.append(source)
        return SimpleNamespace(document=sample_doc)

    monkeypatch.setattr(reusable.converter, "convert", fake_convert)

    url_source = "https://bucket.example.com/docs/a.pdf"
    chunks_a = reusable.chunk(document_id=uuid4(), path=Path("tmp/a.pdf"), source=url_source)
    chunks_b = reusable.chunk(document_id=uuid4(), path=Path("tmp/b.pdf"))

    assert seen_paths == [Path("tmp/a.pdf"), Path("tmp/b.pdf")]
    assert all(c.metadata.source == url_source for c in chunks_a)
    assert all(c.metadata.source == str(Path("tmp/b.pdf")) for c in chunks_b)


# ---------------------------------------------------------------------------
# Sad Paths
# ---------------------------------------------------------------------------


def test_chunk_raises_value_error_when_no_path_provided():
    reusable = PDFChunker()
    with pytest.raises(ValueError, match="Provide a file path."):
        reusable.chunk(document_id=uuid4())


def test_chunk_propagates_converter_error(pdf_chunker, monkeypatch):
    monkeypatch.setattr(
        pdf_chunker.converter,
        "convert",
        MagicMock(side_effect=FileNotFoundError("File does not exist")),
    )
    with pytest.raises(FileNotFoundError, match="File does not exist"):
        pdf_chunker.chunk(document_id=uuid4())


def test_chunk_raises_validation_error_on_invalid_docling_json(
    pdf_chunker, monkeypatch
):
    bad_doc = SimpleNamespace(export_to_dict=lambda: {"invalid": "schema"})
    monkeypatch.setattr(
        pdf_chunker.converter,
        "convert",
        lambda *args, **kwargs: SimpleNamespace(document=bad_doc),
    )
    with pytest.raises(ValidationError):
        pdf_chunker.chunk(document_id=uuid4())


def test_schema_rejects_invalid_values():
    with pytest.raises(ValidationError):
        DocumentMetadata(source="x" * 501)

    with pytest.raises(ValidationError):
        DocumentChunk(
            id="not-a-valid-uuid",
            document_id=uuid4(),
            metadata=DocumentMetadata(source="doc.pdf"),
        )

    with pytest.raises(ValidationError):
        DocumentChunk(
            id=uuid4(),
            document_id="not-a-valid-uuid",
            metadata=DocumentMetadata(source="doc.pdf"),
        )

    with pytest.raises(ValidationError):
        DocumentChunk(
            id=uuid4(),
            metadata=DocumentMetadata(source="doc.pdf"),
        )

    with pytest.raises(ValidationError):
        AssetMetadata()


# ---------------------------------------------------------------------------
# Schema Min & Max Boundaries
# ---------------------------------------------------------------------------


def test_schema_min_empty_and_all_optionals_none():
    chunker = PDFChunker("")
    node = TextNode(id_=str(uuid4()), text="", metadata={})
    doc_id = uuid4()

    chunk, counter = chunker._node_to_chunk(
        document_id=doc_id, node=node, source="", asset_counter=0
    )

    assert counter == 0
    assert isinstance(chunk, DocumentChunk)
    assert chunk.document_id == doc_id
    assert chunk.type == "text"
    assert chunk.content is None
    assert chunk.embed_text is None
    assert chunk.asset_metadata is None
    assert chunk.metadata.source == ""
    assert chunk.metadata.page is None
    assert chunk.metadata.path is None
    assert chunk.metadata.parent_id is None
    assert chunk.metadata.prev_id is None
    assert chunk.metadata.next_id is None
    assert chunk.metadata.content_hash == hashlib.sha256(b"").hexdigest()


@pytest.mark.parametrize("extra_chars", [0, 100])
def test_schema_source_at_and_above_max_500_chars(extra_chars, monkeypatch):
    prefix = "https://example.com/"
    source = prefix + "a" * (500 - len(prefix) + extra_chars)
    chunker = PDFChunker(source)

    doc = DoclingDocument(name="boundary")
    doc.add_text(label=DocItemLabel.TEXT, text="Single line.")
    monkeypatch.setattr(
        chunker.converter,
        "convert",
        lambda *args, **kwargs: SimpleNamespace(document=doc),
    )

    chunks = chunker.chunk(document_id=uuid4())

    assert len(chunks) == 1
    assert len(chunks[0].metadata.source) == 500
    assert chunks[0].metadata.source == source[:500]


def test_schema_max_all_fields_populated_for_asset_chunk():
    chunker = PDFChunker("docs/full.pdf")
    parent_uuid = str(uuid4())
    prev_uuid = str(uuid4())
    next_uuid = str(uuid4())
    node_uuid = str(uuid4())

    node = TextNode(
        id_=node_uuid,
        text="Figure 1: Complete system overview",
        metadata={
            "headings": ["Chapter 1", "Section 2", "Subsection 3"],
            "captions": ["Figure 1: Complete system overview"],
            "doc_items": [
                {
                    "label": "picture",
                    "prov": [
                        {
                            "page_no": 99999,
                            "bbox": {"l": 0.4, "t": 0.6, "r": 10000.2, "b": 20000.8},
                        }
                    ],
                }
            ],
            "origin": {"binary_hash": (1 << 64) - 1},
        },
        relationships={
            NodeRelationship.SOURCE: RelatedNodeInfo(node_id=parent_uuid),
            NodeRelationship.PREVIOUS: RelatedNodeInfo(node_id=prev_uuid),
            NodeRelationship.NEXT: RelatedNodeInfo(node_id=next_uuid),
        },
    )

    doc_id = uuid4()
    chunk, counter = chunker._node_to_chunk(
        document_id=doc_id,
        node=node,
        source="docs/full.pdf",
        asset_counter=999,
    )

    assert counter == 1000
    assert chunk.id == UUID(node_uuid)
    assert chunk.document_id == doc_id
    assert chunk.type == "image"
    assert (
        chunk.embed_text
        == "Chapter 1 > Section 2 > Subsection 3\nFigure 1: Complete system overview"
    )
    assert chunk.content == "Figure 1: Complete system overview"
    assert chunk.metadata.page == 99999
    assert chunk.metadata.path == "Chapter 1 > Section 2 > Subsection 3"
    assert chunk.metadata.parent_id == UUID(parent_uuid)
    assert chunk.metadata.prev_id == UUID(prev_uuid)
    assert chunk.metadata.next_id == UUID(next_uuid)
    assert chunk.metadata.content_hash == str((1 << 64) - 1)
    assert chunk.asset_metadata is not None
    assert chunk.asset_metadata.bbox == [0, 1, 10000, 20001]
    assert chunk.asset_metadata.asset_id == "full_184467440737_1000"
    assert chunk.asset_metadata.asset_key is None


def test_asset_metadata_min_empty_bbox_when_prov_missing():
    chunker = PDFChunker("docs/no_bbox.pdf")
    node = TextNode(
        id_=str(uuid4()),
        text="A, B = 1",
        metadata={"doc_items": [{"label": "table", "prov": []}]},
    )

    doc_id = uuid4()
    chunk, counter = chunker._node_to_chunk(
        document_id=doc_id,
        node=node,
        source="docs/no_bbox.pdf",
        asset_counter=0,
    )

    assert counter == 1
    assert chunk.document_id == doc_id
    assert chunk.type == "table"
    assert chunk.asset_metadata is not None
    assert chunk.asset_metadata.bbox == []
    expected_short_hash = hashlib.sha256(b"A, B = 1").hexdigest()[:12]
    assert chunk.asset_metadata.asset_id == f"no-bbox_{expected_short_hash}_001"


# ---------------------------------------------------------------------------
# Edge Cases
# ---------------------------------------------------------------------------


def test_empty_document_returns_empty_list(pdf_chunker, monkeypatch):
    empty_doc = DoclingDocument(name="empty")
    monkeypatch.setattr(
        pdf_chunker.converter,
        "convert",
        lambda *args, **kwargs: SimpleNamespace(document=empty_doc),
    )

    chunks = pdf_chunker.chunk(document_id=uuid4())

    assert isinstance(chunks, list)
    assert chunks == []


def test_single_chunk_document_has_no_prev_or_next(pdf_chunker, monkeypatch):
    doc = DoclingDocument(name="single")
    doc.add_text(label=DocItemLabel.TEXT, text="Only paragraph.")
    monkeypatch.setattr(
        pdf_chunker.converter,
        "convert",
        lambda *args, **kwargs: SimpleNamespace(document=doc),
    )

    chunks = pdf_chunker.chunk(document_id=uuid4())

    assert len(chunks) == 1
    assert chunks[0].metadata.prev_id is None
    assert chunks[0].metadata.next_id is None
    assert chunks[0].metadata.parent_id is not None


def test_non_uuid_node_ids_fall_back_deterministically_to_uuid5(pdf_chunker):
    raw = "custom-node-id-42"
    expected = uuid5(NAMESPACE_URL, raw)
    assert pdf_chunker.to_uuid(raw) == expected
    assert pdf_chunker.to_uuid(raw) == expected


@pytest.mark.parametrize(
    "chunk_type,content,metadata,expected",
    [
        # images = header + caption (prefers metadata caption over raw image payload)
        (
            "image",
            "<raw image payload>",
            {"headings": ["H1", "H2"], "captions": ["Fig 1: Diagram"]},
            "H1 > H2\nFig 1: Diagram",
        ),
        # images fallback when Docling v2 stores caption in content and captions=None
        (
            "image",
            "Fig 2: Pipeline",
            {"headings": ["H1"], "captions": None},
            "H1\nFig 2: Pipeline",
        ),
        # tables = header + caption + rows
        (
            "table",
            "Row1, Col1 = 10",
            {"headings": ["Results"], "captions": ["Table 1: Stats"]},
            "Results\nTable 1: Stats\nRow1, Col1 = 10",
        ),
        # tables avoid duplicating caption if already present in content
        (
            "table",
            "Table 1: Stats\n\nRow1, Col1 = 10",
            {"headings": ["Results"], "captions": ["Table 1: Stats"]},
            "Results\nTable 1: Stats\n\nRow1, Col1 = 10",
        ),
        # text = header + paragraph (ignores captions)
        (
            "text",
            "Paragraph body.",
            {"headings": ["Intro"], "captions": ["Ignored caption"]},
            "Intro\nParagraph body.",
        ),
        # empty everything returns None
        ("text", "", {}, None),
    ],
)
def test_build_embed_text_rules(pdf_chunker, chunk_type, content, metadata, expected):
    assert pdf_chunker._build_embed_text(chunk_type, content, metadata) == expected


@pytest.mark.parametrize(
    "doc_items,expected_type",
    [
        ([{"label": "chart"}], "image"),
        ([{"label": "picture"}], "image"),
        ([{"label": "picture"}, {"label": "table"}], "table"),
        (["bad-entry", {"label": "code"}], "text"),
        ([], "text"),
    ],
)
def test_resolve_chunk_type_and_priority(pdf_chunker, doc_items, expected_type):
    assert pdf_chunker._resolve_chunk_type(doc_items) == expected_type


def test_extract_bbox_and_page_handle_malformed_entries(pdf_chunker):
    malformed_items: list[Any] = [
        "not-a-dict",
        {
            "label": "caption",
            "prov": ["not-a-dict", {"page_no": None, "bbox": {"l": 1}}],
        },
        {
            "label": "picture",
            "prov": [
                {"page_no": 4, "bbox": {"l": -5.6, "t": 0.4, "r": 12.5, "b": 99.9}}
            ],
        },
    ]
    assert pdf_chunker._extract_page(malformed_items) == 4
    assert pdf_chunker._extract_bbox(
        malformed_items, preferred_labels={"picture"}
    ) == [-6, 0, 12, 100]


def test_extract_content_hash_fallback_order(pdf_chunker):
    node_with_source = TextNode(
        id_=str(uuid4()),
        text="hello",
        relationships={
            NodeRelationship.SOURCE: RelatedNodeInfo(
                node_id=str(uuid4()), hash="doc-hash-from-llama"
            )
        },
    )
    assert (
        pdf_chunker.extract_content_hash(
            node_with_source, {"origin": {"binary_hash": 777}}, "hello"
        )
        == "777"
    )
    assert (
        pdf_chunker.extract_content_hash(node_with_source, {}, "hello")
        == "doc-hash-from-llama"
    )

    plain_node = TextNode(id_=str(uuid4()), text="hello")
    assert (
        pdf_chunker.extract_content_hash(plain_node, {}, "hello")
        == hashlib.sha256(b"hello").hexdigest()
    )


def test_headings_with_only_empty_strings_produces_none_path(pdf_chunker):
    node = TextNode(
        id_=str(uuid4()),
        text="Body text",
        metadata={"headings": ["", ""]},
    )
    chunk, _ = pdf_chunker._node_to_chunk(uuid4(), node, "src.pdf", 0)
    assert chunk.metadata.path is None
    assert chunk.embed_text == "Body text"


@pytest.mark.parametrize(
    "source,content_hash,counter,expected",
    [
        (
            r"c:\Users\imper\Documents\AI-ENG\documents\Test table and image.pdf",
            "75d9a324b53d1da6e59f60b5784e7ecf",
            2,
            "test-table-and-image_75d9a324b53d_002",
        ),
        (
            "https://bucket.example.com/files/Ann%20Frank.pdf?X-Amz-Signature=secret123",
            "abcdef0123456789",
            1,
            "ann-frank_abcdef012345_001",
        ),
        (
            "a" * 80 + ".pdf",
            "1234567890abcdef",
            10,
            f"{'a' * 40}_1234567890ab_010",
        ),
        ("", None, 3, "doc_003"),
    ],
)
def test_build_asset_id_produces_bucket_safe_ids(
    pdf_chunker, source, content_hash, counter, expected
):
    assert get_type_hints(PDFChunker.build_asset_id)["return"] is str
    assert pdf_chunker.build_asset_id(source, content_hash, counter) == expected
