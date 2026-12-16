import re

from modules.mcp_server.exceptions import GuardrailError
from modules.mcp_server.schema import ToolRequestScope
from modules.mcp_server.resources.turn_memory.schema import ValidatedTurnLookup

_INVALID_KEY_CHARS_RE = re.compile(r"[\s*?\[\]:\x00-\x1f\x7f]")


class MemoryGuardrail:
    """Stateless validator enforcing thread isolation and turn lookup batch caps."""

    def __init__(self, max_turns: int = 3, max_id_length: int = 128):
        if max_turns < 1:
            raise ValueError("max_turns must be >= 1.")
        if max_id_length < 1:
            raise ValueError("max_id_length must be >= 1.")
        self.max_turns = max_turns
        self.max_id_length = max_id_length

    def validate(
        self,
        turn_ids: list[str],
        thread_id: str | None = None,
        scope: ToolRequestScope | None = None,
    ) -> ValidatedTurnLookup:
        """Enforce strict thread_id scoping and validate turn_id batch limits."""
        requested_thread = thread_id.strip() if isinstance(thread_id, str) and thread_id.strip() else None

        if scope is not None:
            scoped_thread = scope.thread_id.strip() if scope.thread_id and scope.thread_id.strip() else None
            if not scoped_thread:
                raise GuardrailError("No active thread_id is available for turn inspection.")
            if requested_thread and requested_thread != scoped_thread:
                raise GuardrailError("Cross-thread turn inspection is not permitted.")
            effective_thread = scoped_thread
        else:
            effective_thread = requested_thread

        if not effective_thread:
            raise GuardrailError("thread_id is required to inspect previous turns.")
        self._validate_identifier(effective_thread, label="thread_id")

        if not turn_ids:
            raise GuardrailError("turn_ids must contain at least one turn ID.")

        cleaned_ids: list[str] = []
        for raw_id in turn_ids:
            tid = (raw_id or "").strip() if isinstance(raw_id, str) else ""
            if not tid:
                raise GuardrailError("turn_ids must not contain empty values.")
            self._validate_identifier(tid, label="turn_id")
            if tid not in cleaned_ids:
                cleaned_ids.append(tid)

        if len(cleaned_ids) > self.max_turns:
            raise GuardrailError(
                f"At most {self.max_turns} turns may be inspected per call (got {len(cleaned_ids)})."
            )

        return ValidatedTurnLookup(thread_id=effective_thread, turn_ids=cleaned_ids)

    def _validate_identifier(self, value: str, label: str) -> None:
        if len(value) > self.max_id_length:
            raise GuardrailError(
                f"{label} exceeds maximum allowed length of {self.max_id_length} characters."
            )
        if _INVALID_KEY_CHARS_RE.search(value):
            raise GuardrailError(f"{label} contains forbidden characters.")
