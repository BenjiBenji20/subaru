from uuid import uuid4

import pytest

from modules.mcp_server.resources.document_retrieval import RetrievalGuardrail
from modules.mcp_server.exceptions import GuardrailError
from modules.mcp_server.schema import ToolRequestScope


@pytest.fixture
def guardrail() -> RetrievalGuardrail:
    return RetrievalGuardrail(max_query_length=100, max_top_k=6)


class TestRetrievalGuardrailSearch:
    def test_validates_clamps_and_applies_scope(self, guardrail: RetrievalGuardrail) -> None:
        doc_id = uuid4()
        seen_id = uuid4()
        user_id = uuid4()
        scope = ToolRequestScope(
            user_id=user_id, document_ids=[doc_id], seen_chunk_ids={seen_id}
        )

        params = guardrail.validate_search(
            rewritten_query="  Q4 operating margin breakdown  ",
            chunk_types=["TABLE", "text", "table"],
            top_k=20,
            scope=scope,
        )

        assert params.query == "Q4 operating margin breakdown"
        assert params.chunk_types == ["table", "text"]
        assert params.top_k == 6
        assert params.document_ids == [doc_id]
        assert params.exclude_chunk_ids == {seen_id}

    def test_rejects_empty_or_oversized_query(self, guardrail: RetrievalGuardrail) -> None:
        with pytest.raises(GuardrailError, match="empty"):
            guardrail.validate_search(rewritten_query="   ")

        with pytest.raises(GuardrailError, match="maximum allowed length"):
            guardrail.validate_search(rewritten_query="a" * 101)

    def test_rejects_non_positive_top_k(self, guardrail: RetrievalGuardrail) -> None:
        with pytest.raises(GuardrailError, match="top_k"):
            guardrail.validate_search(rewritten_query="valid", top_k=0)

    def test_rejects_unknown_chunk_type(self, guardrail: RetrievalGuardrail) -> None:
        with pytest.raises(GuardrailError, match="Unsupported chunk_type"):
            guardrail.validate_search(rewritten_query="valid", chunk_types=["audio"])


class TestRetrievalGuardrailExpand:
    def test_parses_uuid_string_and_enforces_scope(self, guardrail: RetrievalGuardrail) -> None:
        chunk_id = uuid4()
        doc_id = uuid4()
        user_id = uuid4()
        scope = ToolRequestScope(user_id=user_id, document_ids=[doc_id])

        params = guardrail.validate_neighbor_expansion(
            chunk_id=str(chunk_id),
            include_prev=True,
            include_next=False,
            include_parent=True,
            scope=scope,
        )

        assert params.chunk_id == chunk_id
        assert params.include_prev is True
        assert params.include_next is False
        assert params.include_parent is True
        assert params.document_ids == [doc_id]

    def test_rejects_invalid_uuid(self, guardrail: RetrievalGuardrail) -> None:
        with pytest.raises(GuardrailError, match="Invalid chunk_id"):
            guardrail.validate_neighbor_expansion(chunk_id="not-a-uuid")

    def test_rejects_when_all_directions_false(self, guardrail: RetrievalGuardrail) -> None:
        with pytest.raises(GuardrailError, match="At least one"):
            guardrail.validate_neighbor_expansion(
                chunk_id=uuid4(),
                include_prev=False,
                include_next=False,
                include_parent=False,
            )
