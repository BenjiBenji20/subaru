from uuid import UUID

from modules.mcp_server.resources.document_retrieval.schema import (
    ValidatedExpandParams,
    ValidatedSearchParams,
)
from modules.mcp_server.exceptions import GuardrailError
from modules.mcp_server.schema import ToolRequestScope

ALLOWED_CHUNK_TYPES: frozenset[str] = frozenset({"text", "table", "image", "code"})


class RetrievalGuardrail:
    """Stateless validator enforcing retrieval caps, chunk type allowlists, and document scope."""

    def __init__(self, max_query_length: int = 500, max_top_k: int = 6):
        if max_query_length < 1:
            raise ValueError("max_query_length must be >= 1.")
        if max_top_k < 1:
            raise ValueError("max_top_k must be >= 1.")
        self.max_query_length = max_query_length
        self.max_top_k = max_top_k

    def validate_search(
        self,
        rewritten_query: str,
        chunk_types: list[str] | None = None,
        top_k: int = 5,
        scope: ToolRequestScope | None = None,
    ) -> ValidatedSearchParams:
        """Validate and clamp semantic re-retrieval arguments."""
        cleaned_query = (rewritten_query or "").strip()
        if not cleaned_query:
            raise GuardrailError("rewritten_query must not be empty.")
        if len(cleaned_query) > self.max_query_length:
            raise GuardrailError(
                f"rewritten_query exceeds maximum allowed length of {self.max_query_length} characters."
            )

        if top_k < 1:
            raise GuardrailError("top_k must be >= 1.")
        clamped_top_k = min(top_k, self.max_top_k)

        normalized_types: list[str] | None = None
        if chunk_types is not None:
            cleaned_types: list[str] = []
            for raw_type in chunk_types:
                ct = (raw_type or "").strip().lower()
                if ct not in ALLOWED_CHUNK_TYPES:
                    raise GuardrailError(
                        f"Unsupported chunk_type '{raw_type}'. Allowed: {sorted(ALLOWED_CHUNK_TYPES)}."
                    )
                if ct not in cleaned_types:
                    cleaned_types.append(ct)
            normalized_types = cleaned_types or None

        return ValidatedSearchParams(
            query=cleaned_query,
            chunk_types=normalized_types,
            top_k=clamped_top_k,
            document_ids=list(scope.document_ids) if scope and scope.document_ids else None,
            exclude_chunk_ids=set(scope.seen_chunk_ids) if scope else set(),
        )

    def validate_neighbor_expansion(
        self,
        chunk_id: UUID | str,
        include_prev: bool = True,
        include_next: bool = True,
        include_parent: bool = False,
        scope: ToolRequestScope | None = None,
    ) -> ValidatedExpandParams:
        """Validate structural neighbor expansion inputs and scope."""
        try:
            parsed_id = chunk_id if isinstance(chunk_id, UUID) else UUID(str(chunk_id).strip())
        except (ValueError, AttributeError) as exc:
            raise GuardrailError(f"Invalid chunk_id UUID: '{chunk_id}'.") from exc

        if not (include_prev or include_next or include_parent):
            raise GuardrailError(
                "At least one of include_prev, include_next, or include_parent must be True."
            )

        return ValidatedExpandParams(
            chunk_id=parsed_id,
            include_prev=include_prev,
            include_next=include_next,
            include_parent=include_parent,
            document_ids=list(scope.document_ids) if scope and scope.document_ids else None,
        )
