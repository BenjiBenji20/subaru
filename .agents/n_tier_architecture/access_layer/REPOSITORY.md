# Repository Layer
> Reference: `src/modules/system/authentication/auth_repository.py`

## Responsibility
Encapsulate async SQLAlchemy 2.0 queries and persistence operations for a domain entity.

## Rules & Conventions
- Inherit from `BaseRepository[<Model>]` (`from base.repository import BaseRepository`).
- Inject `db: AsyncSession = Depends(get_async_db)` in `__init__` and call `super().__init__(db, <Model>)`.
- Write explicit async queries (`select()`, `exists()`, `func.*`, `.limit(1)`) and return ORM instances, `list[<Model>]`, scalars/booleans, or `None`.
- Stage custom mutations with `self.db.add(...)` + `await self.db.flush()` so the service controls transaction commits.
- Wrap DB failures in `try/except`, log via `loguru.logger.error(...)`, and raise `InternalServerException(message=..., error_code=...)`.

## Strict Boundaries (Do NOT)
- **No** business logic, Redis caching, or multi-service orchestration (belongs in `SERVICE.md`).
- **No** `commit()` inside custom repository methods (leave transaction ownership to `SERVICE.md` or `BaseRepository.create(..., commit=True)`).
- **No** HTTP status codes, cookies, or request/response schema construction (belongs in `ROUTER.md` / `SCHEMA.md`).
