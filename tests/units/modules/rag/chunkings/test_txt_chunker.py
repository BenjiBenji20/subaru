import hashlib
from pathlib import Path
from typing import get_args, get_origin, get_type_hints
from uuid import NAMESPACE_URL, UUID, uuid4, uuid5

import pytest
import tiktoken
from llama_index.core.base.embeddings.base import BaseEmbedding
from llama_index.core.ingestion import IngestionPipeline
from llama_index.core.node_parser import SemanticSplitterNodeParser, SentenceSplitter
from llama_index.core.schema import NodeRelationship, RelatedNodeInfo, TextNode

from modules.rag.chunkings.base import BaseChunker
from modules.rag.chunkings.schema import DocumentChunk
from modules.rag.chunkings.txt_chunker import TXTChunker


class OfflineSemanticEmbedding(BaseEmbedding):
    """Deterministic offline BaseEmbedding for testing SemanticSplitterNodeParser."""

    def _embed(self, text: str) -> list[float]:
        lower = text.lower()
        # Produce orthogonal vectors for distinct topics so semantic breakpoints trigger
        if "python" in lower or "compiler" in lower:
            return [1.0, 0.0, 0.0, 0.0]
        if "cooking" in lower or "pasta" in lower:
            return [0.0, 1.0, 0.0, 0.0]
        return [0.0, 0.0, 1.0, 0.0]

    def _get_query_embedding(self, query: str) -> list[float]:
        return self._embed(query)

    async def _aget_query_embedding(self, query: str) -> list[float]:
        return self._embed(query)

    def _get_text_embedding(self, text: str) -> list[float]:
        return self._embed(text)

    def _get_text_embeddings(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]


@pytest.fixture
def txt_chunker() -> TXTChunker:
    return TXTChunker()


@pytest.fixture
def semantic_txt_chunker() -> TXTChunker:
    return TXTChunker(semantic_chunker=OfflineSemanticEmbedding())


@pytest.fixture
def sample_txt_file(tmp_path: Path) -> Path:
    txt_file = tmp_path / "notes.txt"
    txt_file.write_text(
        "Python is a popular programming language. "
        "The compiler optimizes bytecode efficiently. "
        "Cooking pasta requires boiling salted water! "
        "Is cooking fresh pasta faster than dried pasta?",
        encoding="utf-8",
    )
    return txt_file


# ---------------------------------------------------------------------------
# Initialization
# ---------------------------------------------------------------------------


def test_init_inherits_base_and_does_not_check_path_existence(monkeypatch):
    def fail_exists(self):
        raise AssertionError("Path.exists() must not be called")

    monkeypatch.setattr(Path, "exists", fail_exists)

    chunker = TXTChunker(path="nonexistent/notes.txt")
    assert isinstance(chunker, BaseChunker)
    assert isinstance(chunker.path, Path)
    assert chunker.path == Path("nonexistent/notes.txt")
    assert chunker.source == str(Path("nonexistent/notes.txt"))
    assert chunker.semantic_chunker is None
    assert isinstance(chunker.tokenizer, tiktoken.Encoding)
    assert chunker.tokenizer.name == "cl100k_base"


def test_init_defaults_and_source_override():
    reusable = TXTChunker()
    assert reusable.path is None
    assert reusable.source is None
    assert reusable.semantic_chunker is None

    embedder = OfflineSemanticEmbedding()
    with_source = TXTChunker(
        semantic_chunker=embedder,
        path="tmp/downloaded.txt",
        source="https://bucket.example.com/docs/notes.txt",
    )
    assert with_source.semantic_chunker is embedder
    assert with_source.path == Path("tmp/downloaded.txt")
    assert with_source.source == "https://bucket.example.com/docs/notes.txt"


@pytest.mark.parametrize(
    "url",
    [
        "https://example.com/docs/notes.txt",
        "http://example.com/docs/notes.txt",
    ],
)
def test_init_preserves_urls_as_str(url):
    chunker = TXTChunker(path=url)
    assert isinstance(chunker.path, str)
    assert chunker.path == url
    assert chunker.source == url


# ---------------------------------------------------------------------------
# Method Return Type vs Actual Return Type
# ---------------------------------------------------------------------------


def test_chunk_return_type_matches_annotation(sample_txt_file):
    ret_hint = get_type_hints(TXTChunker.chunk)["return"]
    assert get_origin(ret_hint) is list
    assert get_args(ret_hint) == (DocumentChunk,)

    doc_id = uuid4()
    result = TXTChunker(path=sample_txt_file).chunk(document_id=doc_id)
    assert isinstance(result, list)
    assert len(result) > 0
    assert all(isinstance(item, DocumentChunk) for item in result)
    assert all(item.document_id == doc_id for item in result)


def test_helper_return_types_match_annotations(txt_chunker):
    node = TextNode(id_=str(uuid4()), text="Sample sentence.")
    doc_id = uuid4()

    assert get_type_hints(TXTChunker._node_to_chunk)["return"] is DocumentChunk
    assert isinstance(txt_chunker._node_to_chunk(doc_id, node, "notes.txt"), DocumentChunk)

    assert get_type_hints(TXTChunker._pipeline)["return"] is IngestionPipeline
    assert isinstance(txt_chunker._pipeline(), IngestionPipeline)

    split_hint = get_type_hints(TXTChunker._regex_sentence_splitter)["return"]
    assert get_origin(split_hint) is list
    assert get_args(split_hint) == (str,)
    sentences = txt_chunker._regex_sentence_splitter("One. Two!")
    assert isinstance(sentences, list)
    assert all(isinstance(s, str) for s in sentences)

    assert set(get_args(get_type_hints(TXTChunker.to_uuid)["return"])) == {
        UUID,
        type(None),
    }
    assert isinstance(txt_chunker.to_uuid(str(uuid4())), UUID)
    assert txt_chunker.to_uuid(None) is None

    assert get_type_hints(TXTChunker.extract_content_hash)["return"] is str
    assert isinstance(
        txt_chunker.extract_content_hash(node, node.metadata, "Sample"), str
    )


# ---------------------------------------------------------------------------
# Happy Paths
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("suffix", [".txt", ".text"])
def test_chunk_reads_txt_without_semantic_embedder(tmp_path, suffix):
    txt_file = tmp_path / f"doc{suffix}"
    txt_file.write_text("First sentence. Second sentence.", encoding="utf-8")

    chunker = TXTChunker(path=txt_file)
    pipeline = chunker._pipeline()
    assert len(pipeline.transformations) == 1
    assert isinstance(pipeline.transformations[0], SentenceSplitter)

    doc_id = uuid4()
    chunks = chunker.chunk(document_id=doc_id)

    assert len(chunks) == 1
    assert chunks[0].document_id == doc_id
    assert chunks[0].type == "text"
    assert chunks[0].content == "First sentence. Second sentence."
    assert chunks[0].embed_text == "First sentence. Second sentence."
    assert chunks[0].metadata.source == str(txt_file)
    assert chunks[0].metadata.page == 1
    assert chunks[0].metadata.path is None
    assert chunks[0].metadata.parent_id is not None
    assert chunks[0].metadata.prev_id is None
    assert chunks[0].metadata.next_id is None
    assert chunks[0].asset_metadata is None


def test_chunk_with_semantic_splitter_splits_topics_and_links_neighbors(
    semantic_txt_chunker, sample_txt_file
):
    pipeline = semantic_txt_chunker._pipeline()
    assert len(pipeline.transformations) == 2
    assert isinstance(pipeline.transformations[0], SemanticSplitterNodeParser)
    assert isinstance(pipeline.transformations[1], SentenceSplitter)

    doc_id = uuid4()
    chunks = semantic_txt_chunker.chunk(document_id=doc_id, path=sample_txt_file)

    assert len(chunks) >= 2
    assert all(isinstance(c, DocumentChunk) for c in chunks)
    assert all(c.document_id == doc_id for c in chunks)
    assert all(c.metadata.source == str(sample_txt_file) for c in chunks)
    assert all(c.metadata.page == 1 for c in chunks)
    assert all(c.metadata.path is None for c in chunks)
    assert all(c.asset_metadata is None for c in chunks)

    # Verify symmetric doubly-linked neighbor chain
    assert chunks[0].metadata.prev_id is None
    assert chunks[-1].metadata.next_id is None
    for i in range(len(chunks)):
        if i > 0:
            assert chunks[i].metadata.prev_id == chunks[i - 1].id
        if i < len(chunks) - 1:
            assert chunks[i].metadata.next_id == chunks[i + 1].id


def test_chunk_non_txt_extension_joins_lines_without_corrupting_words(
    txt_chunker, tmp_path
):
    log_file = tmp_path / "app.log"
    log_file.write_text("Line one.\nLine two.\n", encoding="utf-8")

    chunks = txt_chunker.chunk(document_id=uuid4(), path=log_file)

    assert len(chunks) == 1
    assert chunks[0].content == "Line one. Line two."


def test_chunk_splits_long_text_using_tiktoken_and_links_neighbors(
    txt_chunker, tmp_path
):
    long_txt = tmp_path / "long.txt"
    sentences = " ".join(f"Sentence number {i} has several words." for i in range(40))
    long_txt.write_text(sentences, encoding="utf-8")

    chunks = txt_chunker.chunk(
        document_id=uuid4(),
        path=long_txt,
        chunk_size=100,
        chunk_overlap=10,
    )

    assert len(chunks) > 2
    assert chunks[0].metadata.prev_id is None
    assert chunks[-1].metadata.next_id is None
    for i in range(len(chunks)):
        if i > 0:
            assert chunks[i].metadata.prev_id == chunks[i - 1].id
        if i < len(chunks) - 1:
            assert chunks[i].metadata.next_id == chunks[i + 1].id


def test_chunk_reusable_instance_with_path_and_source_override(txt_chunker, tmp_path):
    file_a = tmp_path / "a.txt"
    file_b = tmp_path / "b.txt"
    file_a.write_text("Alpha sentence.", encoding="utf-8")
    file_b.write_text("Beta sentence.", encoding="utf-8")

    url_source = "https://bucket.example.com/docs/a.txt"
    chunks_a = txt_chunker.chunk(document_id=uuid4(), path=file_a, source=url_source)
    chunks_b = txt_chunker.chunk(document_id=uuid4(), path=file_b)

    assert all(c.metadata.source == url_source for c in chunks_a)
    assert all(c.metadata.source == str(file_b) for c in chunks_b)


# ---------------------------------------------------------------------------
# Sad Paths
# ---------------------------------------------------------------------------


def test_chunk_raises_value_error_when_no_path_provided(txt_chunker):
    with pytest.raises(ValueError, match="Provide a file path."):
        txt_chunker.chunk(document_id=uuid4())


def test_chunk_raises_file_not_found_for_missing_file(txt_chunker, tmp_path):
    with pytest.raises(FileNotFoundError):
        txt_chunker.chunk(document_id=uuid4(), path=tmp_path / "missing.txt")


def test_chunk_raises_value_error_when_overlap_exceeds_chunk_size(
    txt_chunker, sample_txt_file
):
    with pytest.raises(ValueError):
        txt_chunker.chunk(
            document_id=uuid4(), path=sample_txt_file, chunk_size=50, chunk_overlap=100
        )


# ---------------------------------------------------------------------------
# Schema Min & Max Boundaries
# ---------------------------------------------------------------------------


def test_schema_min_empty_node_and_all_optionals_none(txt_chunker):
    node = TextNode(id_=str(uuid4()), text="", metadata={})
    doc_id = uuid4()

    chunk = txt_chunker._node_to_chunk(document_id=doc_id, node=node, source="")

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
    txt_chunker, sample_txt_file, extra_chars
):
    prefix = "https://example.com/"
    source = prefix + "a" * (500 - len(prefix) + extra_chars)

    chunks = txt_chunker.chunk(document_id=uuid4(), path=sample_txt_file, source=source)

    assert len(chunks) > 0
    for c in chunks:
        assert len(c.metadata.source) == 500
        assert c.metadata.source == source[:500]


def test_schema_max_all_fields_populated(txt_chunker):
    parent_uuid = str(uuid4())
    prev_uuid = str(uuid4())
    next_uuid = str(uuid4())
    node_uuid = str(uuid4())

    node = TextNode(
        id_=node_uuid,
        text="Full paragraph text.",
        metadata={"origin": {"binary_hash": (1 << 64) - 1}},
        relationships={
            NodeRelationship.SOURCE: RelatedNodeInfo(node_id=parent_uuid),
            NodeRelationship.PREVIOUS: RelatedNodeInfo(node_id=prev_uuid),
            NodeRelationship.NEXT: RelatedNodeInfo(node_id=next_uuid),
        },
    )

    doc_id = uuid4()
    chunk = txt_chunker._node_to_chunk(document_id=doc_id, node=node, source="docs/full.txt")

    assert chunk.id == UUID(node_uuid)
    assert chunk.document_id == doc_id
    assert chunk.type == "text"
    assert chunk.content == "Full paragraph text."
    assert chunk.embed_text == "Full paragraph text."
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


@pytest.mark.parametrize("raw_content", ["", "   \n\n\t  "])
def test_empty_or_whitespace_txt_returns_empty_list(
    semantic_txt_chunker, tmp_path, raw_content
):
    empty_txt = tmp_path / "empty.txt"
    empty_txt.write_text(raw_content, encoding="utf-8")

    chunks = semantic_txt_chunker.chunk(document_id=uuid4(), path=empty_txt)

    assert isinstance(chunks, list)
    assert chunks == []


def test_single_chunk_has_both_prev_and_next_none(txt_chunker, tmp_path):
    single = tmp_path / "single.txt"
    single.write_text("Only one short sentence.", encoding="utf-8")

    chunks = txt_chunker.chunk(document_id=uuid4(), path=single)

    assert len(chunks) == 1
    assert chunks[0].metadata.prev_id is None
    assert chunks[0].metadata.next_id is None


@pytest.mark.parametrize(
    "raw_text,expected",
    [
        ("", []),
        ("   \n\t  ", []),
        ("Single sentence without punctuation", ["Single sentence without punctuation"]),
        ("One.  Two!\nThree?", ["One.", "Two!", "Three?"]),
    ],
)
def test_regex_sentence_splitter_edge_cases(txt_chunker, raw_text, expected):
    assert txt_chunker._regex_sentence_splitter(raw_text) == expected


def test_non_uuid_node_ids_fall_back_deterministically_to_uuid5(txt_chunker):
    raw = "custom-txt-node-7"
    expected = uuid5(NAMESPACE_URL, raw)
    assert txt_chunker.to_uuid(raw) == expected
    assert txt_chunker.to_uuid(raw) == expected


def test_extract_content_hash_fallback_order(txt_chunker):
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
        txt_chunker.extract_content_hash(
            node_with_source, {"origin": {"binary_hash": 777}}, "hello"
        )
        == "777"
    )
    assert (
        txt_chunker.extract_content_hash(node_with_source, {}, "hello")
        == "doc-hash-from-llama"
    )

    plain_node = TextNode(id_=str(uuid4()), text="hello")
    assert (
        txt_chunker.extract_content_hash(plain_node, {}, "hello")
        == hashlib.sha256(b"hello").hexdigest()
    )
