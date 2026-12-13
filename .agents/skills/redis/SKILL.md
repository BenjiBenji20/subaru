---
name: redis-caching-and-state-rules
description: >-
  Redis caching architecture, key namespacing, TTL expiration enforcement, atomic pipelines, and cache invalidation strategies using the stateless async Redis client.
---

# Redis Caching & State Management Rules

---

## 1. Client Lifecycle & Dependency Injection

The async singleton Redis client lives in `src/clients/redis_client.py` (initialized in `src/main.py` lifespan when `settings.ENABLE_REDIS=True`):
- **Lifecycle:** `init_redis_client()`, `close_redis_connection()` (calls `await client.aclose()`), and `redis_client() -> AsyncRedis | None`.
- **Multi-Env & TLS Config:** Uses `settings.active_redis_url`, `settings.get_secret(settings.REDIS_KEY)`, optional `settings.REDIS_SSL_CERT_REQS` for `rediss://`, `ConnectionPool.from_url(max_connections=20, decode_responses=True, socket_timeout=5.0, socket_connect_timeout=5.0)`, and verifies connectivity with `await ping()`.
- **FastAPI Dependency:** Inject via `Depends(get_async_cache)` from `database.cache_session` (`src/database/cache_session.py`).
- **Central Utility:** Use or extend `MaintainCacheKeyUtils` (`src/utils/maintain_cache_key.py`) for consistent key naming and state helpers.

```python
from fastapi import Depends
import redis.asyncio as aioredis
from database.cache_session import get_async_cache

class MyService:
    def __init__(self, cache: aioredis.Redis = Depends(get_async_cache)):
        self._cache = cache
```

---

## 2. Key Namespacing Standards

Use hierarchical colon-separated keys: `<domain>:<subdomain>:<identifier>`.

| Purpose | Pattern | Example |
| :--- | :--- | :--- |
| **User Session** | `user:sessions:{user_id}` | `user:sessions:018f...` |
| **Profile State** | `user:profile_completed:{user_id}` | `user:profile_completed:018f...` |
| **Failed Login Counter** | `failed_login_count:{ip}:{username}` | `failed_login_count:192.168.1.1:admin` |
| **Lockout Block Key** | `failed_login_block:{ip}:{username}` | `failed_login_block:192.168.1.1:admin` |
| **Rate Limiter** | `rate_limit:{ip}:{minute_epoch}` | `rate_limit:10.0.0.1:2849102` |

---

## 3. Mandatory TTL Expiration Enforcement

> [!IMPORTANT]
> **No Unbounded Keys:** Every key created via `set`, `setex`, or counters MUST specify an explicit TTL (`ex` or `expire`) to prevent memory leaks and stale state.

```python
await self._cache.set(name=key, value=payload_json, ex=settings.REFRESH_JWT_EXPIRY_SEC)

attempts = await self._cache.incr(count_key)
if attempts == 1:
    await self._cache.expire(count_key, 900)
```

---

## 4. Atomic Pipelines & Safe Invalidation

- **Atomic Multi-Key Writes:** Use `async with self._cache.pipeline(transaction=True) as pipe:` (or `asyncio.gather`) when updating related keys/sets together.
- **Direct Invalidation:** Delete or refresh affected cache keys immediately after DB mutations.
- **Non-Blocking Pattern Scans:** Never call `keys()` in production; iterate with `async for key in cache.scan_iter(pattern): await cache.delete(key)`.
- **Graceful Degradation:** Catch Redis transport/timeout errors and fall back cleanly to PostgreSQL where appropriate.
