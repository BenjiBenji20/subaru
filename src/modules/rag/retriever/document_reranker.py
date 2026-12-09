import logging

from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)
import tiktoken

from clients.reranker_client import RerankerTransientError, reranker_client
from core.settings import settings
from modules.rag.retriever.calibration import calibrate_reranker, normalize_score
from modules.rag.retriever.schema import RetrievedChunk

logger = logging.getLogger(__name__)
encoding = tiktoken.get_encoding("cl100k_base")


class DocumentReranker:
    def __init__(
        self,
        min_score: float = settings.RERANKER_MIN_SCORE,
        relative_ratio: float = settings.RERANKER_RELATIVE_RATIO,
    ):
        self.min_score = min_score
        self.relative_ratio = relative_ratio

    async def rerank(
        self,
        query: str,
        documents: list[RetrievedChunk],
        max_k: int = 8,
        token_budget: int = 3000,
    ) -> list[RetrievedChunk]:
        cleaned_query = query.strip()
        if not cleaned_query or not documents:
            return []

        valid_chunks: list[RetrievedChunk] = []
        doc_texts: list[str] = []
        for doc in documents:
            body = (doc.content or "").strip()
            if not body:
                continue
            # Prepend section path so the reranker sees context (e.g., sheet/heading + body)
            text = f"{doc.path}\n{body}" if doc.path else body
            valid_chunks.append(doc)
            doc_texts.append(text)

        if not valid_chunks:
            return []

        logger.info("Document candidates to rerank: %d.", len(valid_chunks))
        try:
            reranked = await self._call_reranker(
                query=cleaned_query,
                doc_texts=doc_texts,
                valid_chunks=valid_chunks,
            )
            return self.return_top_k(
                documents=reranked,
                max_k=max_k,
                token_budget=token_budget,
                apply_score_threshold=True,
            )
        except Exception as exc:
            logger.error(
                "Reranking of documents failed. Falling back to RRF documents. Error: %s: %s",
                type(exc).__name__,
                exc,
            )
            return self.return_top_k(
                documents=valid_chunks,
                max_k=max_k,
                token_budget=token_budget,
                apply_score_threshold=False,
            )


    def return_top_k(
        self,
        documents: list[RetrievedChunk],
        max_k: int = 8,
        token_budget: int = 3000,
        apply_score_threshold: bool = True,
    ) -> list[RetrievedChunk]:
        """Return only the chunks that pass score thresholds (when enabled), max_k, and token_budget."""
        if not documents:
            return []

        min_relative_score = documents[0].score * self.relative_ratio
        top_documents: list[RetrievedChunk] = []
        content_token = 0

        for doc in documents:
            if apply_score_threshold and (
                doc.score < self.min_score or doc.score < min_relative_score
            ):
                break

            content_token += len(encoding.encode(doc.content, disallowed_special=()))
            if content_token > token_budget and top_documents:
                break

            top_documents.append(doc)
            if len(top_documents) >= max_k:
                break

        logger.info("Document size after cutting against threshold: %d", len(top_documents))
        return top_documents


    @retry(
        retry=retry_if_exception_type(RerankerTransientError),
        stop=stop_after_attempt(4),
        wait=wait_exponential(multiplier=1, min=2, max=10),
        reraise=True,
    )
    async def _call_reranker(
        self,
        query: str,
        doc_texts: list[str],
        valid_chunks: list[RetrievedChunk],
    ) -> list[RetrievedChunk]:
        anchors = await calibrate_reranker()
        response = await reranker_client(
            query=query,
            documents=doc_texts,
            top_k=len(doc_texts),
        )
        reranked: list[RetrievedChunk] = []
        for item in response.results or []:
            idx = item["index"]
            if 0 <= idx < len(valid_chunks):
                raw_score = float(item["relevance_score"])
                reranked.append(
                    valid_chunks[idx].model_copy(
                        update={"score": normalize_score(raw_score, anchors)}
                    )
                )

        reranked.sort(key=lambda c: c.score, reverse=True)
        return reranked
    