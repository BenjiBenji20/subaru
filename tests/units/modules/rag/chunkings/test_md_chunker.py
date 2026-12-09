import hashlib
from pathlib import Path
from types import SimpleNamespace
from typing import get_args, get_origin, get_type_hints
from unittest.mock import MagicMock
from uuid import NAMESPACE_URL, UUID, uuid4, uuid5

import pymupdf
import pytest
import tiktoken
from llama_index.core.ingestion import IngestionPipeline
from llama_index.core.schema import NodeRelationship, RelatedNodeInfo, TextNode

from modules.rag.chunkings.base import BaseChunker
from modules.rag.chunkings.md_chunker import MDChunker
from modules.rag.chunkings.schema import DocumentChunk


@pytest.fixture
def md_chunker() -> MDChunker:
    return MDChunker()


@pytest.fixture
def sample_md_file(tmp_path: Path) -> Path:
    md_file = tmp_path / "guide.md"
    md_file.write_text(
        "# Results\n\n"
        "Overview of experimental results.\n\n"
        "## Model Comparison\n\n"
        "Alpha achieved higher accuracy than Beta across all benchmarks.\n",
        encoding="utf-8",
    )
    return md_file


@pytest.fixture
def sample_simple_pdf(tmp_path: Path) -> Path:
    pdf_file = tmp_path / "simple.pdf"
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text(
        (72, 72),
        "Simple PDF content for LiteParse markdown conversion without images or tables.",
    )
    doc.save(pdf_file)
    doc.close()
    return pdf_file


# ---------------------------------------------------------------------------
# Initialization
# ---------------------------------------------------------------------------


def test_init_inherits_base_and_does_not_check_path_existence(monkeypatch):
    def fail_exists(self):
        raise AssertionError("Path.exists() must not be called")

    monkeypatch.setattr(Path, "exists", fail_exists)

    chunker = MDChunker("nonexistent/notes.md")
    assert isinstance(chunker, BaseChunker)
    assert isinstance(chunker.path, Path)
    assert chunker.path == Path("nonexistent/notes.md")
    assert chunker.source == str(Path("nonexistent/notes.md"))


def test_init_defaults_and_source_override():
    reusable = MDChunker()
    assert reusable.path is None
    assert reusable.source is None
    assert isinstance(reusable.tokenizer, tiktoken.Encoding)
    assert reusable.tokenizer.name == "cl100k_base"

    with_source = MDChunker(
        path="tmp/downloaded.md",
        source="https://bucket.example.com/docs/readme.md",
    )
    assert with_source.path == Path("tmp/downloaded.md")
    assert with_source.source == "https://bucket.example.com/docs/readme.md"


@pytest.mark.parametrize(
    "url",
    [
        "https://example.com/docs/guide.md",
        "http://example.com/docs/guide.md",
    ],
)
def test_init_preserves_urls_as_str(url):
    chunker = MDChunker(url)
    assert isinstance(chunker.path, str)
    assert chunker.path == url
    assert chunker.source == url


# ---------------------------------------------------------------------------
# Method Return Type vs Actual Return Type
# ---------------------------------------------------------------------------


def test_chunk_return_type_matches_annotation(sample_md_file):
    ret_hint = get_type_hints(MDChunker.chunk)["return"]
    assert get_origin(ret_hint) is list
    assert get_args(ret_hint) == (DocumentChunk,)

    doc_id = uuid4()
    result = MDChunker(sample_md_file).chunk(document_id=doc_id)
    assert isinstance(result, list)
    assert len(result) > 0
    assert all(isinstance(item, DocumentChunk) for item in result)
    assert all(item.document_id == doc_id for item in result)


def test_helper_return_types_match_annotations(md_chunker):
    node = TextNode(
        id_=str(uuid4()),
        text="Body paragraph",
        metadata={"header_path": "/Results/Model Comparison/"},
    )
    doc_id = uuid4()

    assert get_type_hints(MDChunker._node_to_chunk)["return"] is DocumentChunk
    assert isinstance(md_chunker._node_to_chunk(doc_id, node, "guide.md"), DocumentChunk)

    assert get_type_hints(MDChunker._pipeline)["return"] is IngestionPipeline
    assert isinstance(md_chunker._pipeline(), IngestionPipeline)

    assert set(get_args(get_type_hints(MDChunker.to_uuid)["return"])) == {
        UUID,
        type(None),
    }
    assert isinstance(md_chunker.to_uuid(str(uuid4())), UUID)
    assert md_chunker.to_uuid(None) is None

    assert set(get_args(get_type_hints(MDChunker._extract_header_path)["return"])) == {
        str,
        type(None),
    }
    assert isinstance(md_chunker._extract_header_path(node.metadata), str)
    assert md_chunker._extract_header_path({}) is None

    assert set(get_args(get_type_hints(MDChunker._build_embed_text)["return"])) == {
        str,
        type(None),
    }
    assert isinstance(md_chunker._build_embed_text("Body", "Results"), str)
    assert md_chunker._build_embed_text("", None) is None

    assert get_type_hints(MDChunker.extract_content_hash)["return"] is str
    assert isinstance(
        md_chunker.extract_content_hash(node, node.metadata, "Body"), str
    )


# ---------------------------------------------------------------------------
# Happy Paths
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("suffix", [".md", ".markdown"])
def test_chunk_reads_markdown_directly_without_liteparse(
    tmp_path, suffix, monkeypatch
):
    md_file = tmp_path / f"doc{suffix}"
    md_file.write_text(
        "# Results\n\nSummary text.\n\n## Details\n\nDetailed breakdown.\n",
        encoding="utf-8",
    )

    chunker = MDChunker(md_file)
    mock_parse = MagicMock(side_effect=AssertionError("LiteParse must not be called for .md"))
    monkeypatch.setattr(chunker.parser, "parse", mock_parse)

    doc_id = uuid4()
    chunks = chunker.chunk(document_id=doc_id)

    mock_parse.assert_not_called()
    assert len(chunks) == 2
    assert all(isinstance(c, DocumentChunk) for c in chunks)
    assert all(c.document_id == doc_id for c in chunks)
    assert all(c.type == "text" for c in chunks)
    assert all(c.metadata.page == 1 for c in chunks)
    assert all(c.asset_metadata is None for c in chunks)
    assert all(c.metadata.source == str(md_file) for c in chunks)

    # Shared parent_id and linked prev/next neighbors
    assert chunks[0].metadata.parent_id is not None
    assert chunks[0].metadata.parent_id == chunks[1].metadata.parent_id
    assert chunks[0].metadata.prev_id is None
    assert chunks[0].metadata.next_id == chunks[1].id
    assert chunks[1].metadata.prev_id == chunks[0].id
    assert chunks[1].metadata.next_id is None

    # Second section sits under "# Results" header_path
    assert chunks[1].metadata.path == "Results"
    assert chunks[1].embed_text is not None
    assert chunks[1].embed_text.startswith("Results\n")


def test_chunk_converts_simple_pdf_via_liteparse(md_chunker, sample_simple_pdf):
    doc_id = uuid4()
    chunks = md_chunker.chunk(document_id=doc_id, path=sample_simple_pdf)

    assert len(chunks) >= 1
    assert all(isinstance(c, DocumentChunk) for c in chunks)
    assert all(c.document_id == doc_id for c in chunks)
    assert all(c.type == "text" for c in chunks)
    assert all(c.asset_metadata is None for c in chunks)
    assert any("Simple PDF content" in (c.content or "") for c in chunks)


def test_chunk_reusable_instance_with_path_and_source_override(
    md_chunker, tmp_path
):
    file_a = tmp_path / "a.md"
    file_b = tmp_path / "b.md"
    file_a.write_text("# A\n\nAlpha content.\n", encoding="utf-8")
    file_b.write_text("# B\n\nBeta content.\n", encoding="utf-8")

    url_source = "https://bucket.example.com/docs/a.md"
    chunks_a = md_chunker.chunk(document_id=uuid4(), path=file_a, source=url_source)
    chunks_b = md_chunker.chunk(document_id=uuid4(), path=file_b)

    assert all(c.metadata.source == url_source for c in chunks_a)
    assert all(c.metadata.source == str(file_b) for c in chunks_b)


def test_chunk_splits_long_markdown_using_tiktoken(md_chunker, tmp_path):
    long_md = tmp_path / "long.md"
    sentences = " ".join(f"Sentence number {i} has several words." for i in range(40))
    long_md.write_text(f"# Long Section\n\n{sentences}\n", encoding="utf-8")

    chunks = md_chunker.chunk(
        document_id=uuid4(),
        path=long_md,
        chunk_size=100,
        chunk_overlap=10,
    )

    assert len(chunks) > 1
    assert all(isinstance(c, DocumentChunk) for c in chunks)


# ---------------------------------------------------------------------------
# Sad Paths
# ---------------------------------------------------------------------------


def test_chunk_raises_value_error_when_no_path_provided(md_chunker):
    with pytest.raises(ValueError, match="Provide a file path."):
        md_chunker.chunk(document_id=uuid4())


def test_chunk_raises_file_not_found_for_missing_md(md_chunker, tmp_path):
    with pytest.raises(FileNotFoundError):
        md_chunker.chunk(document_id=uuid4(), path=tmp_path / "missing.md")


def test_chunk_propagates_liteparse_error_for_pdf(md_chunker, monkeypatch):
    monkeypatch.setattr(
        md_chunker.parser,
        "parse",
        MagicMock(side_effect=RuntimeError("corrupt pdf")),
    )
    with pytest.raises(RuntimeError, match="corrupt pdf"):
        md_chunker.chunk(document_id=uuid4(), path="corrupt.pdf")


# ---------------------------------------------------------------------------
# Schema Min & Max Boundaries
# ---------------------------------------------------------------------------


def test_schema_min_empty_node_and_all_optionals_none(md_chunker):
    node = TextNode(id_=str(uuid4()), text="", metadata={})
    doc_id = uuid4()

    chunk = md_chunker._node_to_chunk(document_id=doc_id, node=node, source="")

    assert isinstance(chunk, DocumentChunk)
    assert chunk.document_id == doc_id
    assert chunk.type == "text"
    assert chunk.content is None
    assert chunk.embed_text is None
    assert chunk.asset_metadata is None
    assert chunk.metadata.source == ""
    assert chunk.metadata.page == 1
    assert chunk.metadata.path is None
    assert chunk.metadata.parent_id is None
    assert chunk.metadata.prev_id is None
    assert chunk.metadata.next_id is None
    assert chunk.metadata.content_hash == hashlib.sha256(b"").hexdigest()


@pytest.mark.parametrize("extra_chars", [0, 100])
def test_schema_source_at_and_above_max_500_chars(
    md_chunker, sample_md_file, extra_chars
):
    prefix = "https://example.com/"
    source = prefix + "a" * (500 - len(prefix) + extra_chars)

    chunks = md_chunker.chunk(document_id=uuid4(), path=sample_md_file, source=source)

    assert len(chunks) > 0
    for c in chunks:
        assert len(c.metadata.source) == 500
        assert c.metadata.source == source[:500]


def test_schema_max_all_fields_populated(md_chunker):
    parent_uuid = str(uuid4())
    prev_uuid = str(uuid4())
    next_uuid = str(uuid4())
    node_uuid = str(uuid4())

    node = TextNode(
        id_=node_uuid,
        text="Full paragraph text.",
        metadata={
            "header_path": "/Chapter 1/Section 2/Subsection 3/",
            "origin": {"binary_hash": (1 << 64) - 1},
        },
        relationships={
            NodeRelationship.SOURCE: RelatedNodeInfo(node_id=parent_uuid),
            NodeRelationship.PREVIOUS: RelatedNodeInfo(node_id=prev_uuid),
            NodeRelationship.NEXT: RelatedNodeInfo(node_id=next_uuid),
        },
    )

    doc_id = uuid4()
    chunk = md_chunker._node_to_chunk(document_id=doc_id, node=node, source="docs/full.md")

    assert chunk.id == UUID(node_uuid)
    assert chunk.document_id == doc_id
    assert chunk.type == "text"
    assert chunk.content == "Full paragraph text."
    assert (
        chunk.embed_text
        == "Chapter 1 > Section 2 > Subsection 3\nFull paragraph text."
    )
    assert chunk.metadata.page == 1
    assert chunk.metadata.path == "Chapter 1 > Section 2 > Subsection 3"
    assert chunk.metadata.parent_id == UUID(parent_uuid)
    assert chunk.metadata.prev_id == UUID(prev_uuid)
    assert chunk.metadata.next_id == UUID(next_uuid)
    assert chunk.metadata.content_hash == str((1 << 64) - 1)
    assert chunk.asset_metadata is None


# ---------------------------------------------------------------------------
# Edge Cases
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("raw_content", ["", "   \n\n\t  "])
def test_empty_or_whitespace_md_returns_empty_list(
    md_chunker, tmp_path, raw_content
):
    empty_md = tmp_path / "empty.md"
    empty_md.write_text(raw_content, encoding="utf-8")

    chunks = md_chunker.chunk(document_id=uuid4(), path=empty_md)

    assert isinstance(chunks, list)
    assert chunks == []


def test_markdown_without_headers_has_none_path(md_chunker, tmp_path):
    plain_md = tmp_path / "plain.md"
    plain_md.write_text("Just a plain paragraph with no headings.\n", encoding="utf-8")

    chunks = md_chunker.chunk(document_id=uuid4(), path=plain_md)

    assert len(chunks) == 1
    assert chunks[0].metadata.path is None
    assert chunks[0].embed_text == chunks[0].content


def test_markdown_headers_inside_code_block_are_not_split(md_chunker, tmp_path):
    code_md = tmp_path / "code.md"
    code_md.write_text(
        "# Code Example\n\n"
        "```python\n"
        "# Not a markdown header\n"
        "x = 1\n"
        "```\n",
        encoding="utf-8",
    )

    chunks = md_chunker.chunk(document_id=uuid4(), path=code_md)

    assert len(chunks) == 1
    assert "# Not a markdown header" in (chunks[0].content or "")


def test_non_uuid_node_ids_fall_back_deterministically_to_uuid5(md_chunker):
    raw = "custom-md-node-99"
    expected = uuid5(NAMESPACE_URL, raw)
    assert md_chunker.to_uuid(raw) == expected
    assert md_chunker.to_uuid(raw) == expected


@pytest.mark.parametrize(
    "metadata,expected",
    [
        ({}, None),
        ({"header_path": None}, None),
        ({"header_path": ""}, None),
        ({"header_path": "/"}, None),
        ({"header_path": "///"}, None),
        ({"header_path": "/Intro/"}, "Intro"),
        ({"header_path": "/ Results / Model Comparison /"}, "Results > Model Comparison"),
        ({"header_path": 123}, None),
    ],
)
def test_extract_header_path_edge_cases(md_chunker, metadata, expected):
    assert md_chunker._extract_header_path(metadata) == expected


def test_extract_content_hash_fallback_order(md_chunker):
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
        md_chunker.extract_content_hash(
            node_with_source, {"origin": {"binary_hash": 777}}, "hello"
        )
        == "777"
    )
    assert (
        md_chunker.extract_content_hash(node_with_source, {}, "hello")
        == "doc-hash-from-llama"
    )

    plain_node = TextNode(id_=str(uuid4()), text="hello")
    assert (
        md_chunker.extract_content_hash(plain_node, {}, "hello")
        == hashlib.sha256(b"hello").hexdigest()
    )


def test_chunk_pdf_mocked_liteparse_uses_target_path(md_chunker, monkeypatch):
    seen_paths: list[str] = []

    def fake_parse(path_str: str):
        seen_paths.append(path_str)
        return SimpleNamespace(text="# Heading\n\nConverted PDF text.", total_pages=3)

    monkeypatch.setattr(md_chunker.parser, "parse", fake_parse)

    chunks = md_chunker.chunk(
        document_id=uuid4(),
        path=Path("tmp/report.pdf"),
        source="https://example.com/report.pdf",
    )

    assert seen_paths == [str(Path("tmp/report.pdf"))]
    assert len(chunks) == 1
    assert chunks[0].metadata.source == "https://example.com/report.pdf"
    assert "Converted PDF text." in (chunks[0].content or "")
