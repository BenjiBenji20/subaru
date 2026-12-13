# Model Layer
> Reference: `src/modules/system/authentication/auth_model.py`

## Responsibility
Define SQLAlchemy 2.0 ORM entities, PostgreSQL schemas, native enums, relationships, indexes, and column constraints.

## Rules & Conventions
- Inherit from `Base` and `TimestampMixin` (`from base.postgres_base import Base, TimestampMixin, uuid_pk`); declare PK as `id: Mapped[uuid_pk]`.
- Always set `__tablename__` and explicit `__table_args__ = {"schema": "<schema>"}` (e.g., `auth`, `rbac`, `ingestion`).
- Use `Mapped[...]` + `mapped_column(...)`, timezone-aware `DateTime(timezone=True)`, and `server_default=text(...)` for DB sequences.
- Model enums as `class <Name>(str, PyEnum)` paired with `Enum(<Name>, native_enum=True)`.
- Define `relationship(...)` with `back_populates`, explicit `cascade="all, delete-orphan"`, and `lazy="selectin"` for async-safe eager collections; guard cross-module type refs with `if TYPE_CHECKING:`.
- Export public models and enums via `__all__`.

## Strict Boundaries (Do NOT)
- **No** business logic, query execution, or `AsyncSession` calls inside model classes.
- **No** Pydantic input validation or sanitization (belongs in `SCHEMA.md`).
- **No** returning raw ORM instances from API routes; always serialize via `BaseSchema`.
