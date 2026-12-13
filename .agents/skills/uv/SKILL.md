---
name: python-uv-project-conventions
description: >-
  Python uv package manager conventions, dependency management, lockfile synchronization, virtual environment execution, and modular source import path rules.
---

# Python `uv` & Project Conventions

---

## 1. Dependency & Lockfile Management

Managed via `uv` + `pyproject.toml` (build backend: `hatchling`, Python `>=3.11`):

```bash
uv add "package_name>=1.0.0"          # Runtime dependency ([project.dependencies])
uv add --dev "pytest-mock>=3.14.0"    # Dev dependency ([dependency-groups.dev])
uv remove "package_name"              # Remove dependency
uv sync                               # Sync venv to uv.lock
uv lock                               # Re-lock after manual pyproject.toml edits
```

Never edit `uv.lock` manually. Verify lock consistency in CI with `uv lock --check --offline`.

---

## 2. Running Commands (`uv run`)

```bash
uv run uvicorn src.main:app --reload --host 0.0.0.0 --port 8000
uv run pytest
uv run alembic revision --autogenerate -m "<message>"
```

---

## 3. Modular Source Imports (`src/` Root)

`pyproject.toml` sets `pythonpath = ["src"]` for pytest and lists top-level packages under `[tool.hatch.build.targets.wheel]` (`src/base`, `src/clients`, `src/core`, `src/database`, `src/dependencies`, `src/exceptions`, `src/middlewares`, `src/modules`, `src/shares`, `src/utils`, plus `src/main.py` via `force-include`).

Always use absolute imports rooted at `src/`:

```python
# Correct
from core.settings import settings
from base.postgres_base import Base, uuid_pk
from clients.postgres_client import init_postgres_client
from modules.system.authentication.auth_model import User
from exceptions.app_exception import NotFoundException

# Avoid relative upward imports
from ...core.settings import settings
```
