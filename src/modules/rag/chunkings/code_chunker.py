from pathlib import Path
from typing import Any
from uuid import UUID

from llama_index.core import Document
from llama_index.core.ingestion import IngestionPipeline
from llama_index.core.node_parser import CodeSplitter, SentenceSplitter
from llama_index.core.node_parser.text.sentence import CHUNKING_REGEX
from llama_index.core.node_parser.text.utils import split_by_regex
from llama_index.core.schema import BaseNode, MetadataMode
from tree_sitter_language_pack import get_parser

from modules.rag.chunkings.base import BaseChunker
from modules.rag.chunkings.schema import DocumentChunk, DocumentMetadata
from utils.tokenizer import get_tokenizer

# Map language-specific Tree-sitter node types to generic categories
EXT_TO_LANG: dict[str, str] = {
    ".py": "python",
    ".js": "javascript",
    ".mjs": "javascript",
    ".cjs": "javascript",
    ".jsx": "javascript",
    ".ts": "typescript",
    ".tsx": "tsx",
    ".java": "java",
    ".go": "go",
    ".rs": "rust",
    ".c": "c",
    ".h": "c",
    ".cpp": "cpp",
    ".cc": "cpp",
    ".hpp": "cpp",
    ".cs": "csharp",
    ".rb": "ruby",
    ".php": "php",
    ".kt": "kotlin",
    ".swift": "swift",
    ".sql": "sql",
    ".sh": "bash",
    ".bash": "bash",
    ".zsh": "zsh",
    ".ps1": "powershell",
    ".html": "html",
    ".htm": "html",
    ".css": "css",
    ".scss": "scss",
    ".json": "json",
    ".yaml": "yaml",
    ".yml": "yaml",
    ".toml": "toml",
    ".xml": "xml",
    ".graphql": "graphql",
    ".proto": "proto",
}


class CodeChunker(BaseChunker):
    def __init__(
        self, 
        path: Path | str | None = None, 
        source: str | None = None,
        chunk_lines: int = 40,
        chunk_lines_overlap: int = 15,
        max_chars: int = 1500,
        tokenizer_encoding: str | None = None,
    ):
        super().__init__(path=path, source=source)
        self.chunk_lines = chunk_lines
        self.chunk_lines_overlap = chunk_lines_overlap
        self.max_chars = max_chars
        self._tokenizer_encoding = tokenizer_encoding
        self._tokenizer: Any | None = None
        self._splitters: dict[str, CodeSplitter] = {}

    @property
    def tokenizer(self) -> Any:
        if self._tokenizer is None:
            self._tokenizer = get_tokenizer(self._tokenizer_encoding)
        return self._tokenizer


    def chunk(
        self,
        document_id: UUID,
        path: Path | str | None = None,
        source: str | None = None,
        content_hash: str | None = None,
        chunk_size: int = 450,
        chunk_overlap: int = 50,
    ) -> list[DocumentChunk]:
        target_path = path if path is not None else self.path
        if target_path is None:
            raise ValueError("Provide a file path.")

        resolved_source = source if source is not None else (
            self.source if path is None and self.source is not None else str(target_path)
        )
        doc_source = resolved_source[:500]
        file_path = Path(target_path)
        lang = EXT_TO_LANG.get(file_path.suffix.lower())
        total_pages = 1  # code file has only 1 page
        if lang:
            code = file_path.read_text(encoding="utf-8", errors="ignore")
        else:
            file_content = file_path.read_text(encoding="utf-8")
            code = " ".join(file_content.splitlines())
            
        if not code.strip():
            return []
        
        doc = Document(
            text=code,
            metadata={
                "source": doc_source,
                "total_pages": total_pages,
            },
        )
        
        nodes = self._pipeline(
            lang=lang, 
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap
        ).run(documents=[doc])
        
        chunks: list[DocumentChunk] = []
        for node in nodes:
            chunk = self._node_to_chunk(
                document_id=document_id,
                node=node,
                source=doc_source,
                content_hash=content_hash,
            )
            chunks.append(chunk)
            
        # properly link metadata prev/next node to correct node
        # so the first prev node[0] will equal to None,
        # and the first next node[0] will equal to the next node
        # None  <--  [ A ]  <-->  [ B ]  <-->  [ C ]  -->  None
        for i, chunk in enumerate(chunks):
            chunk.metadata.prev_id = chunks[i - 1].id if i > 0 else None
            chunk.metadata.next_id = chunks[i + 1].id if i < len(chunks) - 1 else None
            
        return chunks
            
            
    def _node_to_chunk(
        self,
        document_id: UUID,
        node: BaseNode,
        source: str,
        content_hash: str | None = None,
    ) -> DocumentChunk:
        meta = node.metadata or {}
        content = node.get_content(metadata_mode=MetadataMode.NONE)
        embed_text = content or None
        doc_metadata = DocumentMetadata(
            source=source,
            page=1, # code file has only 1 page
            path=None,
            parent_id=self.to_uuid(
                node.source_node.node_id if node.source_node else None
            ),
            prev_id=self.to_uuid(
                node.prev_node.node_id if node.prev_node else None
            ),
            next_id=self.to_uuid(
                node.next_node.node_id if node.next_node else None
            ),
            content_hash=self.extract_content_hash(
                node=node,
                metadata=meta,
                content=content,
                content_hash=content_hash,
            )
        )
        
        chunk_id = self.to_uuid(node.node_id)
        assert chunk_id is not None
        
        return DocumentChunk(
            document_id=document_id,
            id=chunk_id,
            type="code",
            embed_text=embed_text,
            content=content or None,
            metadata=doc_metadata,
            asset_metadata=None, # code file doesn't have assets
        )
        
        
    def _pipeline(
        self,
        lang: str | None,
        chunk_size: int = 450,
        chunk_overlap: int = 50,
    ) -> IngestionPipeline:
        transformations = []
        if lang is not None:
            if lang not in self._splitters:
                parser = get_parser(lang)
                self._splitters[lang] = CodeSplitter(
                    language=lang,
                    chunk_lines=self.chunk_lines,
                    chunk_lines_overlap=self.chunk_lines_overlap,
                    max_chars=self.max_chars,
                    parser=parser,
                )
            transformations.append(self._splitters[lang])
        else:
            transformations.append(
                SentenceSplitter(
                    chunk_size=chunk_size,
                    chunk_overlap=chunk_overlap,
                    tokenizer=self.tokenizer.encode,
                    chunking_tokenizer_fn=split_by_regex(CHUNKING_REGEX),
                )
            )

        return IngestionPipeline(transformations=transformations)
            