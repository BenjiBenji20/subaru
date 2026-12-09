import hashlib
from pathlib import Path
from types import SimpleNamespace
from typing import get_args, get_origin, get_type_hints
from unittest.mock import MagicMock
from uuid import NAMESPACE_URL, UUID, uuid4, uuid5

import pytest
import tiktoken
from llama_index.core.ingestion import IngestionPipeline
from llama_index.core.node_parser import CodeSplitter, SentenceSplitter
from llama_index.core.schema import NodeRelationship, RelatedNodeInfo, TextNode

from modules.rag.chunkings.base import BaseChunker
from modules.rag.chunkings.code_chunker import CodeChunker, EXT_TO_LANG
from modules.rag.chunkings.schema import DocumentChunk


class FakeTreeSitterParser:
    """Offline AST parser stub splitting source bytes into block nodes separated by blank lines."""

    def parse(self, text_bytes: bytes):
        children = []
        cursor = 0
        for block in text_bytes.split(b"\n\n"):
            start = text_bytes.find(block, cursor)
            end = start + len(block)
            if block.strip():
                children.append(
                    SimpleNamespace(
                        type="function_definition",
                        start_byte=start,
                        end_byte=end,
                        children=[],
                    )
                )
            cursor = end
        root = SimpleNamespace(type="module", children=children)
        return SimpleNamespace(root_node=root)


class FakeErrorParser:
    """Stub parser returning an AST ERROR node to exercise parse failures."""

    def parse(self, text_bytes: bytes):
        err_node = SimpleNamespace(
            type="ERROR", start_byte=0, end_byte=len(text_bytes), children=[]
        )
        return SimpleNamespace(root_node=SimpleNamespace(type="module", children=[err_node]))


@pytest.fixture
def fake_get_parser(monkeypatch):
    mock = MagicMock(side_effect=lambda lang: FakeTreeSitterParser())
    monkeypatch.setattr("modules.rag.chunkings.code_chunker.get_parser", mock)
    return mock


@pytest.fixture
def code_chunker() -> CodeChunker:
    return CodeChunker()


@pytest.fixture
def sample_py_file(tmp_path: Path) -> Path:
    py_file = tmp_path / "app.py"
    py_file.write_text(
        "def add(a: int, b: int) -> int:\n    return a + b\n\n"
        "def sub(a: int, b: int) -> int:\n    return a - b\n\n"
        "def mul(a: int, b: int) -> int:\n    return a * b\n",
        encoding="utf-8",
    )
    return py_file


# ---------------------------------------------------------------------------
# Initialization
# ---------------------------------------------------------------------------


def test_init_inherits_base_and_does_not_check_path_existence(monkeypatch):
    def fail_exists(self):
        raise AssertionError("Path.exists() must not be called")

    monkeypatch.setattr(Path, "exists", fail_exists)

    chunker = CodeChunker(path="nonexistent/main.py")
    assert isinstance(chunker, BaseChunker)
    assert isinstance(chunker.path, Path)
    assert chunker.path == Path("nonexistent/main.py")
    assert chunker.source == str(Path("nonexistent/main.py"))
    assert chunker.chunk_lines == 40
    assert chunker.chunk_lines_overlap == 15
    assert chunker.max_chars == 1500
    assert chunker._splitters == {}
    assert isinstance(chunker.tokenizer, tiktoken.Encoding)
    assert chunker.tokenizer.name == "cl100k_base"


def test_init_defaults_and_custom_params():
    reusable = CodeChunker()
    assert reusable.path is None
    assert reusable.source is None

    custom = CodeChunker(
        path="tmp/downloaded.ts",
        source="https://bucket.example.com/src/index.ts",
        chunk_lines=20,
        chunk_lines_overlap=5,
        max_chars=500,
    )
    assert custom.path == Path("tmp/downloaded.ts")
    assert custom.source == "https://bucket.example.com/src/index.ts"
    assert custom.chunk_lines == 20
    assert custom.chunk_lines_overlap == 5
    assert custom.max_chars == 500


@pytest.mark.parametrize(
    "url",
    [
        "https://example.com/repo/app.py",
        "http://example.com/repo/index.ts",
    ],
)
def test_init_preserves_urls_as_str(url):
    chunker = CodeChunker(path=url)
    assert isinstance(chunker.path, str)
    assert chunker.path == url
    assert chunker.source == url


def test_ext_to_lang_entries_are_lowercase_dot_prefixed():
    assert len(EXT_TO_LANG) > 0
    for ext, lang in EXT_TO_LANG.items():
        assert ext.startswith(".")
        assert ext == ext.lower()
        assert isinstance(lang, str) and len(lang) > 0


# ---------------------------------------------------------------------------
# Method Return Type vs Actual Return Type
# ---------------------------------------------------------------------------


def test_chunk_return_type_matches_annotation(sample_py_file, fake_get_parser):
    ret_hint = get_type_hints(CodeChunker.chunk)["return"]
    assert get_origin(ret_hint) is list
    assert get_args(ret_hint) == (DocumentChunk,)

    doc_id = uuid4()
    result = CodeChunker(path=sample_py_file).chunk(document_id=doc_id)
    assert isinstance(result, list)
    assert len(result) > 0
    assert all(isinstance(item, DocumentChunk) for item in result)
    assert all(item.document_id == doc_id for item in result)


def test_helper_return_types_match_annotations(code_chunker, fake_get_parser):
    node = TextNode(id_=str(uuid4()), text="def f(): return 1")
    doc_id = uuid4()

    assert get_type_hints(CodeChunker._node_to_chunk)["return"] is DocumentChunk
    assert isinstance(code_chunker._node_to_chunk(doc_id, node, "app.py"), DocumentChunk)

    assert get_type_hints(CodeChunker._pipeline)["return"] is IngestionPipeline
    assert isinstance(code_chunker._pipeline(lang="python"), IngestionPipeline)
    assert isinstance(code_chunker._pipeline(lang=None), IngestionPipeline)

    assert set(get_args(get_type_hints(CodeChunker.to_uuid)["return"])) == {
        UUID,
        type(None),
    }
    assert isinstance(code_chunker.to_uuid(str(uuid4())), UUID)
    assert code_chunker.to_uuid(None) is None

    assert get_type_hints(CodeChunker.extract_content_hash)["return"] is str
    assert isinstance(
        code_chunker.extract_content_hash(node, node.metadata, "def f(): pass"), str
    )


# ---------------------------------------------------------------------------
# Happy Paths
# ---------------------------------------------------------------------------


def test_chunk_known_code_file_splits_and_links_neighbors(
    sample_py_file, fake_get_parser
):
    chunker = CodeChunker(
        path=sample_py_file,
        chunk_lines=5,
        chunk_lines_overlap=2,
        max_chars=60,
    )

    doc_id = uuid4()
    chunks = chunker.chunk(document_id=doc_id)

    assert len(chunks) == 3
    assert all(isinstance(c, DocumentChunk) for c in chunks)
    assert all(c.document_id == doc_id for c in chunks)
    assert all(c.type == "code" for c in chunks)
    assert all(c.metadata.source == str(sample_py_file) for c in chunks)
    assert all(c.metadata.page == 1 for c in chunks)
    assert all(c.metadata.path is None for c in chunks)
    assert all(c.asset_metadata is None for c in chunks)
    assert all(c.embed_text == c.content for c in chunks)

    # Verify CodeSplitter received chunk_lines, chunk_lines_overlap, max_chars
    cached = chunker._splitters["python"]
    assert isinstance(cached, CodeSplitter)
    assert cached.chunk_lines == 5
    assert cached.chunk_lines_overlap == 2
    assert cached.max_chars == 60

    # Verify symmetric doubly-linked neighbor chain and shared parent_id
    parent_ids = {c.metadata.parent_id for c in chunks}
    assert len(parent_ids) == 1
    assert next(iter(parent_ids)) is not None
    assert chunks[0].metadata.prev_id is None
    assert chunks[0].metadata.next_id == chunks[1].id
    assert chunks[1].metadata.prev_id == chunks[0].id
    assert chunks[1].metadata.next_id == chunks[2].id
    assert chunks[2].metadata.prev_id == chunks[1].id
    assert chunks[2].metadata.next_id is None


def test_pipeline_caches_code_splitter_per_language(
    code_chunker, tmp_path, fake_get_parser
):
    py1 = tmp_path / "one.py"
    py2 = tmp_path / "two.py"
    js1 = tmp_path / "app.js"
    py1.write_text("def one():\n    return 1\n", encoding="utf-8")
    py2.write_text("def two():\n    return 2\n", encoding="utf-8")
    js1.write_text("function hi() { return 1; }\n", encoding="utf-8")

    code_chunker.chunk(document_id=uuid4(), path=py1)
    first_py_splitter = code_chunker._splitters["python"]
    code_chunker.chunk(document_id=uuid4(), path=py2)
    code_chunker.chunk(document_id=uuid4(), path=js1)

    # get_parser called once per unique language, not twice for python
    assert fake_get_parser.call_count == 2
    assert code_chunker._splitters["python"] is first_py_splitter
    assert "javascript" in code_chunker._splitters

    # Second python pipeline still uses cached CodeSplitter (not SentenceSplitter)
    pipeline = code_chunker._pipeline(lang="python")
    assert len(pipeline.transformations) == 1
    assert pipeline.transformations[0] is first_py_splitter


def test_chunk_unknown_extension_falls_back_to_sentence_splitter(
    code_chunker, tmp_path, fake_get_parser
):
    unknown_file = tmp_path / "config.conf"
    lines = "\n".join(f"Setting number {i} controls behavior cleanly." for i in range(40))
    unknown_file.write_text(lines, encoding="utf-8")

    pipeline = code_chunker._pipeline(lang=None, chunk_size=100, chunk_overlap=10)
    assert len(pipeline.transformations) == 1
    assert isinstance(pipeline.transformations[0], SentenceSplitter)

    chunks = code_chunker.chunk(
        document_id=uuid4(), path=unknown_file, chunk_size=100, chunk_overlap=10
    )

    fake_get_parser.assert_not_called()
    assert len(chunks) > 1
    assert all(c.type == "code" for c in chunks)
    assert all(c.metadata.page == 1 for c in chunks)
    assert chunks[0].metadata.prev_id is None
    assert chunks[-1].metadata.next_id is None
    for i in range(len(chunks)):
        if i > 0:
            assert chunks[i].metadata.prev_id == chunks[i - 1].id
        if i < len(chunks) - 1:
            assert chunks[i].metadata.next_id == chunks[i + 1].id


def test_chunk_reusable_instance_with_path_and_source_override(
    code_chunker, tmp_path, fake_get_parser
):
    file_a = tmp_path / "a.py"
    file_b = tmp_path / "b.py"
    file_a.write_text("x = 1\n", encoding="utf-8")
    file_b.write_text("y = 2\n", encoding="utf-8")

    url_source = "https://bucket.example.com/src/a.py"
    chunks_a = code_chunker.chunk(document_id=uuid4(), path=file_a, source=url_source)
    chunks_b = code_chunker.chunk(document_id=uuid4(), path=file_b)

    assert all(c.metadata.source == url_source for c in chunks_a)
    assert all(c.metadata.source == str(file_b) for c in chunks_b)


# ---------------------------------------------------------------------------
# Sad Paths
# ---------------------------------------------------------------------------


def test_chunk_raises_value_error_when_no_path_provided(code_chunker):
    with pytest.raises(ValueError, match="Provide a file path."):
        code_chunker.chunk(document_id=uuid4())


def test_chunk_raises_file_not_found_for_missing_file(code_chunker, tmp_path):
    with pytest.raises(FileNotFoundError):
        code_chunker.chunk(document_id=uuid4(), path=tmp_path / "missing.py")


def test_chunk_propagates_get_parser_error(code_chunker, sample_py_file, monkeypatch):
    monkeypatch.setattr(
        "modules.rag.chunkings.code_chunker.get_parser",
        MagicMock(side_effect=RuntimeError("grammar download failed")),
    )
    with pytest.raises(RuntimeError, match="grammar download failed"):
        code_chunker.chunk(document_id=uuid4(), path=sample_py_file)


def test_chunk_raises_value_error_on_ast_parse_error(
    code_chunker, sample_py_file, monkeypatch
):
    monkeypatch.setattr(
        "modules.rag.chunkings.code_chunker.get_parser",
        MagicMock(return_value=FakeErrorParser()),
    )
    with pytest.raises(ValueError, match="Could not parse code with language python"):
        code_chunker.chunk(document_id=uuid4(), path=sample_py_file)


def test_chunk_raises_value_error_when_overlap_exceeds_chunk_size_on_fallback(
    code_chunker, tmp_path
):
    f = tmp_path / "plain.conf"
    f.write_text("key = value\n", encoding="utf-8")
    with pytest.raises(ValueError):
        code_chunker.chunk(document_id=uuid4(), path=f, chunk_size=50, chunk_overlap=100)


# ---------------------------------------------------------------------------
# Schema Min & Max Boundaries
# ---------------------------------------------------------------------------


def test_schema_min_empty_node_and_all_optionals_none(code_chunker):
    node = TextNode(id_=str(uuid4()), text="", metadata={})
    doc_id = uuid4()

    chunk = code_chunker._node_to_chunk(document_id=doc_id, node=node, source="")

    assert isinstance(chunk, DocumentChunk)
    assert chunk.document_id == doc_id
    assert chunk.type == "code"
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
    code_chunker, sample_py_file, fake_get_parser, extra_chars
):
    prefix = "https://example.com/"
    source = prefix + "a" * (500 - len(prefix) + extra_chars)

    chunks = code_chunker.chunk(document_id=uuid4(), path=sample_py_file, source=source)

    assert len(chunks) > 0
    for c in chunks:
        assert len(c.metadata.source) == 500
        assert c.metadata.source == source[:500]


def test_schema_max_all_fields_populated(code_chunker):
    parent_uuid = str(uuid4())
    prev_uuid = str(uuid4())
    next_uuid = str(uuid4())
    node_uuid = str(uuid4())

    node = TextNode(
        id_=node_uuid,
        text="def main():\n    return 0",
        metadata={"origin": {"binary_hash": (1 << 64) - 1}},
        relationships={
            NodeRelationship.SOURCE: RelatedNodeInfo(node_id=parent_uuid),
            NodeRelationship.PREVIOUS: RelatedNodeInfo(node_id=prev_uuid),
            NodeRelationship.NEXT: RelatedNodeInfo(node_id=next_uuid),
        },
    )

    doc_id = uuid4()
    chunk = code_chunker._node_to_chunk(document_id=doc_id, node=node, source="src/main.py")

    assert chunk.id == UUID(node_uuid)
    assert chunk.document_id == doc_id
    assert chunk.type == "code"
    assert chunk.content == "def main():\n    return 0"
    assert chunk.embed_text == "def main():\n    return 0"
    assert chunk.metadata.page == 1
    assert chunk.metadata.path is None
    assert chunk.metadata.parent_id == UUID(parent_uuid)
    assert chunk.metadata.prev_id == UUID(prev_uuid)
    assert chunk.metadata.next_id == UUID(next_uuid)
    assert chunk.metadata.content_hash == str((1 << 64) - 1)
    assert chunk.asset_metadata is None


# ---------------------------------------------------------------------------
# Edge Cases
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("suffix", [".py", ".conf"])
@pytest.mark.parametrize("raw_content", ["", "   \n\n\t  "])
def test_empty_or_whitespace_file_returns_empty_list(
    code_chunker, tmp_path, fake_get_parser, suffix, raw_content
):
    empty_file = tmp_path / f"empty{suffix}"
    empty_file.write_text(raw_content, encoding="utf-8")

    chunks = code_chunker.chunk(document_id=uuid4(), path=empty_file)

    fake_get_parser.assert_not_called()
    assert isinstance(chunks, list)
    assert chunks == []


def test_single_chunk_has_both_prev_and_next_none(
    code_chunker, tmp_path, fake_get_parser
):
    single = tmp_path / "single.py"
    single.write_text("x = 42\n", encoding="utf-8")

    chunks = code_chunker.chunk(document_id=uuid4(), path=single)

    assert len(chunks) == 1
    assert chunks[0].metadata.prev_id is None
    assert chunks[0].metadata.next_id is None


def test_known_code_file_ignores_invalid_utf8_bytes(
    code_chunker, tmp_path, fake_get_parser
):
    bad_bytes_file = tmp_path / "latin.py"
    bad_bytes_file.write_bytes(b"x = 1  # \xff\xfe comment\n")

    chunks = code_chunker.chunk(document_id=uuid4(), path=bad_bytes_file)

    assert len(chunks) == 1
    assert "x = 1" in (chunks[0].content or "")


def test_non_uuid_node_ids_fall_back_deterministically_to_uuid5(code_chunker):
    raw = "custom-code-node-11"
    expected = uuid5(NAMESPACE_URL, raw)
    assert code_chunker.to_uuid(raw) == expected
    assert code_chunker.to_uuid(raw) == expected


def test_extract_content_hash_fallback_order(code_chunker):
    node_with_source = TextNode(
        id_=str(uuid4()),
        text="x = 1",
        relationships={
            NodeRelationship.SOURCE: RelatedNodeInfo(
                node_id=str(uuid4()), hash="doc-hash-from-llama"
            )
        },
    )
    assert (
        code_chunker.extract_content_hash(
            node_with_source, {"origin": {"binary_hash": 777}}, "x = 1"
        )
        == "777"
    )
    assert (
        code_chunker.extract_content_hash(node_with_source, {}, "x = 1")
        == "doc-hash-from-llama"
    )

    plain_node = TextNode(id_=str(uuid4()), text="x = 1")
    assert (
        code_chunker.extract_content_hash(plain_node, {}, "x = 1")
        == hashlib.sha256(b"x = 1").hexdigest()
    )
