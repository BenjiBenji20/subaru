import logging
import time

from openai import (
    APIConnectionError,
    APITimeoutError,
    AsyncOpenAI,
    InternalServerError,
    RateLimitError,
)
from openai.types.chat import ChatCompletion
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_random_exponential,
)

from clients.openai_client import get_llm_client
from core.settings import settings
from modules.rag.router.schema import SnapshotRequest, SnapshotResponse

logger = logging.getLogger(__name__)

_BASE_INSTRUCTION = (
    "Respond concisely to simple queries (general knowledge, "
    "rephrasing, basic math, advice, etc.). Reply politely to greetings. "
    "When conversation history or summaries exist, use them to "
    "personalize follow-ups; otherwise, respond naturally without "
    "assuming prior context."
)
_FALLBACK_REPLY = "Hello! How can I help you today?"


class SnapshotRouter:
    """For fast super short conversation only such as greetings, rephrasing, basic
    questions and tasks, obvious, and simple math.
    """

    def __init__(
        self,
        model_name: str | None = None,
        temperature: float = 0.3,
        max_tokens: int = 200,
        timeout: float = 15.0,
        client: AsyncOpenAI | None = None,
    ):
        self.client = client if client is not None else get_llm_client()
        self.model_name = (
            model_name if model_name is not None else settings.MAIN_LLM_MODEL_NAME
        )
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout = timeout


    @retry(
        retry=retry_if_exception_type(
            (
                APIConnectionError,
                APITimeoutError,
                RateLimitError,
                InternalServerError,
            )
        ),
        wait=wait_random_exponential(min=1, max=20),
        stop=stop_after_attempt(4),
        reraise=True,
    )
    async def _chat(
        self,
        query: str,
        instruction: str,
        temperature: float = 0.3,
    ) -> ChatCompletion:
        return await self.client.chat.completions.create(
            model=self.model_name,
            temperature=temperature,
            max_tokens=self.max_tokens,
            timeout=self.timeout,
            messages=[
                {"role": "system", "content": instruction},
                {"role": "user", "content": query},
            ],
        )

    async def snapshot(self, request: SnapshotRequest) -> SnapshotResponse:
        """Answer short conversational queries quickly using optional thread summary context."""
        start = time.perf_counter()

        if not request.query:
            return SnapshotResponse(
                model_name=self.model_name,
                model_answer=_FALLBACK_REPLY,
                latency_ms=(time.perf_counter() - start) * 1000,
            )

        logger.info("Routed in snapshot. Answering real quick.")
        history = self._build_history(
            prev_turn_summaries=request.prev_turn_summaries,
            conversation_summary=request.conversation_summary,
        )
        instruction = (
            f"{_BASE_INSTRUCTION}\n\nHistory:\n{history}"
            if history
            else _BASE_INSTRUCTION
        )

        try:
            response = await self._chat(
                query=request.query,
                instruction=instruction,
                temperature=self.temperature,
            )
            answer = (response.choices[0].message.content or "").strip() or _FALLBACK_REPLY
        except Exception as exc:
            logger.error(
                "Snapshot response failed (%s: %s). Returning fallback reply.",
                type(exc).__name__,
                exc,
            )
            answer = _FALLBACK_REPLY

        return SnapshotResponse(
            model_name=self.model_name,
            model_answer=answer,
            latency_ms=(time.perf_counter() - start) * 1000,
        )

    @staticmethod
    def _build_history(
        prev_turn_summaries: list[str] | None,
        conversation_summary: str | None,
    ) -> str | None:
        """Build compact history block from conversation summary and/or recent turn summaries."""
        parts: list[str] = []

        convo = conversation_summary.strip() if conversation_summary else ""
        if convo:
            parts.append(f"Conversation summary: {convo}")

        cleaned_turns = [t.strip() for t in (prev_turn_summaries or []) if t and t.strip()]
        if len(cleaned_turns) == 1:
            parts.append(f"Last turn: {cleaned_turns[0]}")
        elif len(cleaned_turns) >= 2:
            parts.append(f"Previous turn: {cleaned_turns[0]}")
            parts.append(f"Last turn: {cleaned_turns[1]}")

        return "\n".join(parts) if parts else None
