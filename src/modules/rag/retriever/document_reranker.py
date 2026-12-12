import logging

from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from clients.reranker_client import (
    RerankerTransientError,
    is_reranker_active,
    reranker_client,
)
from core.settings import settings
from modules.rag.retriever.calibration import calibrate_reranker, normalize_score
from modules.rag.retriever.schema import RetrievedChunk
from utils.tokenizer import count_tokens

logger = logging.getLogger(__name__)


class DocumentReranker:
    def __init__(
        self,
        min_score: float | None = None,
        relative_ratio: float | None = None,
    ):
        self.min_score = (
            min_score if min_score is not None else settings.RERANKER_MIN_SCORE
        )
        self.relative_ratio = (
            relative_ratio
            if relative_ratio is not None
            else settings.RERANKER_RELATIVE_RATIO
        )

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

        if not is_reranker_active():
            logger.info("Reranker disabled by configuration; preserving RRF order.")
            return self.return_top_k(
                documents=valid_chunks,
                max_k=max_k,
                token_budget=token_budget,
                apply_score_threshold=False,
            )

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

            content_token += count_tokens(doc.content)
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
