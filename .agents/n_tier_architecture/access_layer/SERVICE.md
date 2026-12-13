# Service Layer
> Reference: `src/modules/system/authentication/auth_service.py`

## Responsibility
Execute domain business logic, orchestrate repositories + Redis cache, and own DB transaction boundaries.

## Rules & Conventions
- Inject repositories, `async_cache: aioredis.Redis = Depends(get_async_cache)`, and helper utilities via FastAPI `Depends()` in `__init__`.
- Own transaction commits (`await self._repo.create(..., commit=True)` or `await self._repo.db.commit()`).
- Offload CPU-bound operations (e.g., `pwdlib` hashing/verification) with `await asyncio.to_thread(...)`.
- Isolate background DB syncs (`asyncio.create_task(...)`) using a fresh `postgres_session()` factory — never reuse the request-scoped session.
- Raise typed `AppException` errors (`BadRequestException`, `UnauthorizedException`, `ForbiddenException`, `NotFoundException`, `ConflictException`, `InternalServerException`); re-raise `AppException`, map `IntegrityError` to `ConflictException`, and log with `loguru.logger`.
- Return `BaseSchema` responses (`model_validate(...)` + `SchemaResponseDetails`).

## Strict Boundaries (Do NOT)
- **No** FastAPI route decorators, cookies, headers, or `Request`/`Response` objects (belongs in `ROUTER.md`).
- **No** raw/ad-hoc SQL queries outside repositories (except isolated background `postgres_session()` updates).
- **No** leaking raw ORM models or unhandled DB exceptions to routers.
