import json
from pathlib import Path
import re
import time
from typing import Any

from loguru import logger
from openai import (
    APIConnectionError,
    APITimeoutError,
    AsyncOpenAI,
    BadRequestError,
    InternalServerError,
    RateLimitError,
)
from pydantic import BaseModel, ConfigDict, Field
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_random_exponential,
)

from clients.openai_client import get_llm_client
from core.settings import settings
from modules.router.personal_chat.schema import (
    RouterStreamEvent,
    RoutingDecision,
    RoutingRequest,
)
from shares.route_enums import PipelineRoute

_PROJECT_ROOT = next(
    (
        parent
        for parent in Path(__file__).resolve().parents
        if (parent / "public" / "greetings.txt").exists()
        or (parent / "pyproject.toml").exists()
    ),
    Path(__file__).resolve().parents[4],
)
_PUNCT_STRIP_RE = re.compile(r"^[\s!?.:;,'\"-]+|[\s!?.:;,'\"-]+$")
_WHITESPACE_RE = re.compile(r"\s+")
_JSON_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)

_ROUTER_SYSTEM_INSTRUCTION = (
    "Classify the user's office chat query into the lightest capable route.\n"
    "Routes:\n"
    "- snapshot: greetings, pleasantries, rephrasing, basic math, or general knowledge needing no files/tools.\n"
    "- single_step: direct question about internal docs, policies, tables, images, or prior thread details.\n"
    "- multi_step: comparing/synthesizing multiple documents, revisions, or iterative multi-tool investigation.\n"
    "- agentic: multi-deliverable workflows, drafting/editing workspace documents, or external side-effecting actions/HIL.\n"
    "When unsure between snapshot and single_step, choose single_step. "
    "Consider recent context hints so short follow-ups stay in the right tier."
)


class _RoutingLLMResponse(BaseModel):
    """Strict OpenAI json_schema wire model for QueryRouter classification."""

    model_config = ConfigDict(extra="forbid")

    route: PipelineRoute = Field(description="Selected pipeline tier.")
    confidence: float = Field(description="Confidence in [0.0, 1.0].")
    reason: str = Field(description="Short 1-sentence reason for this route.")
    needs_clarification: bool = Field(
        description="True only if the request is too underspecified to execute without asking."
    )


def get_greetings_path() -> Path:
    """Resolve the greetings wordlist path (GREETINGS_FILE_PATH override or repo/public/greetings.txt)."""
    if settings.GREETINGS_FILE_PATH:
        return Path(settings.GREETINGS_FILE_PATH)
    return _PROJECT_ROOT / "public" / "greetings.txt"


def load_greetings(path: Path) -> set[str]:
    if not path.exists():
        logger.warning("Greetings file not found at %s; fast-path disabled.", path)
        return set()
    with open(path, encoding="utf-8") as f:
        return {line.strip().lower() for line in f if line.strip()}


GREETINGS_SET: set[str] = load_greetings(get_greetings_path())


class QueryRouter:
    """Personal Chat query classifier using deterministic fast-paths + MAIN_LLM_MODEL_NAME."""

    def __init__(
        self,
        model_name: str | None = None,
        temperature: float = 0.0,
        max_tokens: int = 150,
        timeout: float = 10.0,
        min_snapshot_confidence: float = 0.70,
        client: AsyncOpenAI | None = None,
    ):
        self.model_name = model_name or settings.MAIN_LLM_MODEL_NAME
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout = timeout
        self.min_snapshot_confidence = max(0.0, min(1.0, float(min_snapshot_confidence)))
        self.client = client if client is not None else get_llm_client()

    def _normalize_text(self, text: str) -> str:
        stripped = _PUNCT_STRIP_RE.sub("", text.strip().lower())
        return _WHITESPACE_RE.sub(" ", stripped)

    @staticmethod
    def _build_user_payload(request: RoutingRequest) -> str:
        payload: dict[str, Any] = {"query": request.query}
        if request.focus_topic_title:
            payload["focus_topic_title"] = request.focus_topic_title
        if request.recent_turn_hints:
            payload["recent_turn_hints"] = request.recent_turn_hints
        if request.has_pinned_documents:
            payload["has_pinned_documents"] = True
        return json.dumps(payload, ensure_ascii=False)

    @retry(
        retry=retry_if_exception_type(
            (
                APIConnectionError,
                APITimeoutError,
                RateLimitError,
                InternalServerError,
            )
        ),
        wait=wait_random_exponential(min=0.5, max=6),
        stop=stop_after_attempt(3),
        reraise=True,
    )
    async def _classify_llm(self, request: RoutingRequest) -> _RoutingLLMResponse:
        messages = [
            {"role": "system", "content": _ROUTER_SYSTEM_INSTRUCTION},
            {"role": "user", "content": self._build_user_payload(request)},
        ]

        try:
            parsed_completion = await self.client.chat.completions.parse(
                model=self.model_name,
                temperature=self.temperature,
                max_tokens=self.max_tokens,
                timeout=self.timeout,
                messages=messages,
                response_format=_RoutingLLMResponse,
            )
            parsed = parsed_completion.choices[0].message.parsed
            if parsed is not None:
                return parsed
            raw_content = parsed_completion.choices[0].message.content or ""
            return self._parse_raw_json(raw_content)
        except BadRequestError as exc:
            logger.info(
                "Router provider rejected strict json_schema (%s); falling back to json_object.",
                exc,
            )
            fallback_instruction = (
                f"{_ROUTER_SYSTEM_INSTRUCTION}\n"
                'Return ONLY JSON with keys: "route", "confidence", "reason", "needs_clarification".'
            )
            completion = await self.client.chat.completions.create(
                model=self.model_name,
                temperature=self.temperature,
                max_tokens=self.max_tokens,
                timeout=self.timeout,
                messages=[
                    {"role": "system", "content": fallback_instruction},
                    {"role": "user", "content": self._build_user_payload(request)},
                ],
                response_format={"type": "json_object"},
            )
            raw_content = completion.choices[0].message.content or ""
            return self._parse_raw_json(raw_content)

    @staticmethod
    def _parse_raw_json(raw_content: str) -> _RoutingLLMResponse:
        cleaned = _JSON_FENCE_RE.sub("", (raw_content or "").strip()).strip()
        if not cleaned:
            raise ValueError("Empty JSON content from router LLM.")
        data = json.loads(cleaned)
        return _RoutingLLMResponse.model_validate(data)

    async def classify(self, request: RoutingRequest | str) -> RoutingDecision:
        """Select the lightest capable PipelineRoute with HIL lock, greeting fast-path, and safe fallback."""
        start = time.perf_counter()
        req = (
            request
            if isinstance(request, RoutingRequest)
            else RoutingRequest(query=request)
        )

        # 1. Active HIL lock ALWAYS takes precedence over greetings ("ok", "proceed", etc.)
        if req.has_pending_hil:
            return RoutingDecision(
                route=PipelineRoute.AGENTIC,
                confidence=1.0,
                reason="active_hil_resume",
                needs_clarification=False,
                fallback_used=False,
                latency_ms=(time.perf_counter() - start) * 1000,
            )

        # 2. 0 ms deterministic greeting / empty fast-path on idle threads
        normalized = self._normalize_text(req.query)
        if not normalized or normalized in GREETINGS_SET:
            return RoutingDecision(
                route=PipelineRoute.SNAPSHOT,
                confidence=1.0,
                reason="greeting_or_empty_fast_path",
                needs_clarification=False,
                fallback_used=False,
                latency_ms=(time.perf_counter() - start) * 1000,
            )

        # 3. Main LLM structured classification + asymmetric safety gate
        try:
            llm_out = await self._classify_llm(req)
            confidence = max(0.0, min(1.0, float(llm_out.confidence)))
            route = llm_out.route
            reason = (llm_out.reason or "").strip() or f"classified:{route.value}"
            fallback_used = False

            if (
                route == PipelineRoute.SNAPSHOT
                and confidence < self.min_snapshot_confidence
            ):
                route = PipelineRoute.SINGLE_STEP
                fallback_used = True
                reason = (
                    f"low_confidence_snapshot_escalated ({confidence:.2f}): {reason}"
                )

            return RoutingDecision(
                route=route,
                confidence=confidence,
                reason=reason,
                needs_clarification=bool(llm_out.needs_clarification),
                fallback_used=fallback_used,
                latency_ms=(time.perf_counter() - start) * 1000,
            )
        except Exception as exc:
            logger.warning(
                "QueryRouter classification failed (%s: %s); falling back to single_step.",
                type(exc).__name__,
                exc,
            )
            return RoutingDecision(
                route=PipelineRoute.SINGLE_STEP,
                confidence=0.0,
                reason=f"router_error_fallback:{type(exc).__name__}",
                needs_clarification=False,
                fallback_used=True,
                latency_ms=(time.perf_counter() - start) * 1000,
            )

    @staticmethod
    def to_stream_event(decision: RoutingDecision) -> RouterStreamEvent:
        """Convert a RoutingDecision into the initial SSE `route_selected` event."""
        return RouterStreamEvent(
            event="route_selected",
            route=decision.route,
            data=decision.model_dump(mode="json"),
        )


__all__ = [
    "GREETINGS_SET",
    "QueryRouter",
    "get_greetings_path",
    "load_greetings",
]
