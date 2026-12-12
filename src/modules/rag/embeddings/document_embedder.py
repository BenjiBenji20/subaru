from openai import APIConnectionError, APITimeoutError, RateLimitError

from core.settings import settings
from clients.embedder_client import get_embedder_client
from modules.rag.embeddings.schema import EmbeddedChunk
from tenacity import retry, retry_if_exception_type, wait_random_exponential, stop_after_attempt
from modules.rag.chunkings.schema import DocumentChunk
import asyncio
import logging

logger = logging.getLogger(__name__)

class DocumentEmbedder:
    """Embed the DocumentChunk.content into vector float."""
    def __init__(
        self, 
        model_name: str = settings.EMBEDDING_MODEL_NAME,
        dimensions: int = 4096,
        max_concurrency: int = 5,
        batch_size: int = 32,
    ):
        self.model_name = model_name
        self.dimensions = dimensions
        self.max_concurrency = max_concurrency
        self.batch_size = batch_size
    
    @retry(
        retry=retry_if_exception_type((
            APIConnectionError,
            APITimeoutError, 
            RateLimitError, 
        )),
        wait=wait_random_exponential(min=1, max=20),
        stop=stop_after_attempt(4),
        reraise=True,
    )
    async def _embed(self, texts: list[str]) -> list[list[float]] | None:
        """Idempotency embedding."""
        embeddings = await get_embedder_client().embeddings.create(
            input=texts,
            encoding_format="float",
            dimensions=self.dimensions,
            model=self.model_name
        )
        
        # sort by index to guaranteed order matches input texts
        ordered = sorted(embeddings.data, key=lambda item: item.index)
        return [item.embedding for item in ordered]

        
    async def __call__(
        self, 
        doc_chunks: list[DocumentChunk]
    ) -> list[EmbeddedChunk]:
        # Filter out chunks that have no embeddable text (e.g., uncaptioned images before VLM)
        valid_pairs: list[tuple[DocumentChunk, str]] = []
        for doc in doc_chunks:
            text = (doc.embed_text or doc.content or "").strip()
            if text:
                valid_pairs.append((doc, text))
                
        if not valid_pairs:
            return []
        
        sem = asyncio.Semaphore(self.max_concurrency)
        batches = [
            valid_pairs[i : i + self.batch_size]
            for i in range(0, len(valid_pairs), self.batch_size)
        ]

        async def _run_batch(batch: list[tuple[DocumentChunk, str]]) -> list[EmbeddedChunk]:
            try:
                text = [text for _, text in batch]
                async with sem:
                    vectors = await self._embed(text)
                    
                    if vectors is None:
                        logger.info(f"[INFO] No embedding found: {len(batch)}")
                        return []
                    
                return [
                    EmbeddedChunk(chunk=chunk, vectors=vector)
                    for (chunk, _), vector in zip(batch, vectors)
                ]
            except Exception as exc:
                logger.error(
                    "Internal server error. Check: %s",
                    type(exc).__name__,
                )
                raise

        nested = await asyncio.gather(*(_run_batch(b) for b in batches))
        if nested is None:
            return []
        
        return [item for group in nested for item in group]


    async def embed_query(self, query: str) -> list[float]:
        """Wrapper to call priv self._embed in other module."""
        vectors = await self._embed(texts=[query])
        if not vectors:
            raise ValueError("Returned no vector embeddings for the query.")
        return vectors[0]
    