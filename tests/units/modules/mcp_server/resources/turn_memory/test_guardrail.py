from uuid import uuid4

import pytest

from modules.mcp_server.exceptions import GuardrailError
from modules.mcp_server.schema import ToolRequestScope
from modules.mcp_server.resources.turn_memory import MemoryGuardrail


@pytest.fixture
def guardrail() -> MemoryGuardrail:
    return MemoryGuardrail(max_turns=3, max_id_length=64)


class TestMemoryGuardrail:
    def test_enforces_scope_thread_id_and_deduplicates_turns(
        self, guardrail: MemoryGuardrail
    ) -> None:
        user_id = uuid4()
        scope = ToolRequestScope(user_id=user_id, thread_id="thread-abc")
        result = guardrail.validate(
            turn_ids=["turn-1", "turn-2", "turn-1"],
            scope=scope,
        )
        assert result.thread_id == "thread-abc"
        assert result.turn_ids == ["turn-1", "turn-2"]

    def test_blocks_cross_thread_spoofing(self, guardrail: MemoryGuardrail) -> None:
        user_id = uuid4()
        scope = ToolRequestScope(user_id=user_id, thread_id="thread-owner")
        with pytest.raises(GuardrailError, match="Cross-thread"):
            guardrail.validate(
                turn_ids=["turn-1"],
                thread_id="thread-victim",
                scope=scope,
            )

    def test_rejects_when_scope_has_no_thread_id(self, guardrail: MemoryGuardrail) -> None:
        user_id = uuid4()
        scope = ToolRequestScope(user_id=user_id, thread_id=None)
        with pytest.raises(GuardrailError, match="No active thread_id"):
            guardrail.validate(turn_ids=["turn-1"], scope=scope)

    def test_allows_explicit_thread_id_when_no_scope(
        self, guardrail: MemoryGuardrail
    ) -> None:
        result = guardrail.validate(turn_ids=["t1"], thread_id="ext-thread-1", scope=None)
        assert result.thread_id == "ext-thread-1"
        assert result.turn_ids == ["t1"]

    def test_rejects_missing_thread_id_without_scope(
        self, guardrail: MemoryGuardrail
    ) -> None:
        with pytest.raises(GuardrailError, match="thread_id is required"):
            guardrail.validate(turn_ids=["t1"], thread_id=None, scope=None)

    def test_rejects_empty_or_too_many_turns(self, guardrail: MemoryGuardrail) -> None:
        user_id = uuid4()
        scope = ToolRequestScope(user_id=user_id, thread_id="thread-1")
        with pytest.raises(GuardrailError, match="at least one"):
            guardrail.validate(turn_ids=[], scope=scope)

        with pytest.raises(GuardrailError, match="At most 3"):
            guardrail.validate(turn_ids=["t1", "t2", "t3", "t4"], scope=scope)

    @pytest.mark.parametrize("bad_id", ["", "   ", "turn:1", "turn*", "turn 1", "a" * 65])
    def test_rejects_invalid_turn_ids(
        self,
        guardrail: MemoryGuardrail,
        bad_id: str,
    ) -> None:
        user_id = uuid4()
        scope = ToolRequestScope(user_id=user_id, thread_id="thread-1")
        with pytest.raises(GuardrailError):
            guardrail.validate(turn_ids=[bad_id], scope=scope)
