# Schema Layer
> Reference: `src/modules/system/authentication/auth_schema.py`

## Responsibility
Define Pydantic v2 request/response DTOs, field constraints, and input validation contracts.

## Rules & Conventions
- Inherit all DTOs from `BaseSchema` (`from base.schema import BaseSchema`).
- Split schemas by direction and action (`<Action>Request`, `<Action>Response`, nested payload models); extend shared request bases via inheritance when fields overlap.
- Include `response_details: SchemaResponseDetails` (`from utils.schema_response import SchemaResponseDetails`) on action responses for uniform status/description/count envelopes.
- Annotate constrained fields with `Field(..., description=..., min_length/max_length)` and typed primitives (`UUID`, `EmailStr`, `datetime`).
- Sanitize and enforce format rules with `@field_validator` (e.g., `.strip()`, regex checks for username/password).
- Never expose sensitive fields (`password_hash`, internal secrets) in response schemas.

## Strict Boundaries (Do NOT)
- **No** database, Redis, or external I/O calls inside validators.
- **No** stateful business rules (e.g., checking DB uniqueness or account status belongs in `SERVICE.md`).
- **No** mutable defaults (`[]`, `{}`) — use `Field(default_factory=...)`.
