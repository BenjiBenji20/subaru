# Access Layer (N-Tier Architecture)

## Overview
Five-layer request/data architecture modeled after `src/modules/system/authentication/`:
`Router (HTTP) -> Service (Business + Tx + Cache) -> Repository (SQLAlchemy) -> Model (ORM)`, with `Schema (Pydantic v2)` defining contracts across boundaries.

## Navigational Index

| Layer | Document | Reference Pattern (`authentication/`) | Load When |
| --- | --- | --- | --- |
| **Model** | [MODEL.md](./MODEL.md) | `auth_model.py` | Creating/editing ORM tables, schemas, enums, or relationships |
| **Repository** | [REPOSITORY.md](./REPOSITORY.md) | `auth_repository.py` | Writing async SQLAlchemy queries or `BaseRepository` methods |
| **Schema** | [SCHEMA.md](./SCHEMA.md) | `auth_schema.py` | Defining `BaseSchema` DTOs, validators, or `SchemaResponseDetails` |
| **Service** | [SERVICE.md](./SERVICE.md) | `auth_service.py` | Implementing business rules, Redis cache, commits, or `AppException` |
| **Router** | [ROUTER.md](./ROUTER.md) | `auth_router.py` | Exposing `/api/public` or `/api/private` endpoints, guards, or cookies |
