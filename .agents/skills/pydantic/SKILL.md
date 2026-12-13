---
name: pydantic-v2-data-modeling
description: >-
  Pydantic v2 schema modeling standards including Decimal enforcement for financial amounts, field alias mappings, strict field/model validators, and request/response DTO boundaries.
---

# Pydantic v2 Data Modeling Standards

---

## 1. Core Schema Base (`src/base/schema.py`)

Client-facing API schemas inherit from `BaseSchema` (`alias_generator=to_camel`, `populate_by_name=True`, `from_attributes=True`) so JSON serializes in `camelCase` while accepting `snake_case` and ORM entities (`ResponseSchema.model_validate(orm_obj)`).

```python
from base.schema import BaseSchema

class PendingUserResponse(BaseSchema):
    id: UUID
    user_code: str
    username: str
```

*(Internal RAG/chunking/router DTOs may inherit from `pydantic.BaseModel` when `camelCase` aliasing is not needed; always include `Field(..., description=...)`.)*

---

## 2. Numeric Precision (`Decimal` for Monetary Values)

> [!IMPORTANT]
> Never use `float` for monetary amounts, taxes, or exchange rates—always use `Decimal` (`Field(..., ge=0, decimal_places=...)`) to avoid IEEE-754 rounding errors.

---

## 3. Pydantic v2 Validators & Defaults

- Use `@field_validator(..., mode="before" | "after")` with `@classmethod` for input trimming, casing, clamping, or regex validation.
- Use `@model_validator(mode="after")` for cross-field invariants.
- Never use mutable defaults (`[]`, `{}`) — always use `Field(default_factory=list)` / `Field(default_factory=dict)`.
- Never perform DB, Redis, or external I/O inside validators.

---

## 4. Request & Response DTO Boundaries

1. **Strict Separation:** Split input (`*Request`) and output (`*Response`) schemas; never return raw ORM models.
2. **Envelope Consistency:** Attach `response_details: SchemaResponseDetails` (`utils.schema_response`) on system action responses.
3. **No Secret Leakage:** Exclude `password_hash`, raw secret keys, and internal flags from all response schemas.
