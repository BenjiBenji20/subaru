# Router Layer
> Reference: `src/modules/system/authentication/auth_router.py`

## Responsibility
Expose FastAPI HTTP endpoints, enforce route guards/rate limits, map HTTP transport data (headers/cookies), and delegate to services.

## Rules & Conventions
- Define an `APIRouter(tags=[...])` using `/api/public/<domain>/...` for unauthenticated routes and `/api/private/<domain>/...` for protected routes.
- Always declare `summary`, explicit `status_code=status.HTTP_*`, `response_model=<BaseSchema>`, and route `dependencies=[...]` (`rate_limit_by_ip` / `rate_limit_by_user`, `require_user_profile_and_get_id`, `require_role(RoleName.*)`).
- Inject the domain service via `service: <Domain>Service = Depends()`.
- Keep handlers thin: extract transport metadata (`X-Forwarded-For`, `User-Agent`, `request.cookies`), call the `async` service, and set HTTP-only cookies on `Response` (`httponly=True`, env-aware `secure`, `samesite`, `max_age`, `path`).
- Log endpoint access with `loguru.logger` and use `async def` for async service calls.

## Strict Boundaries (Do NOT)
- **No** business logic, token cryptography, or domain state transitions (belongs in `SERVICE.md`).
- **No** direct repository, `AsyncSession`, Redis, or `commit()`/`rollback()` calls.
- **No** returning raw ORM entities or untyped `dict` payloads.
