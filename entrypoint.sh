#!/bin/sh
set -e

RUN_MIGRATIONS_ON_START="${RUN_MIGRATIONS_ON_START:-true}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8000}"
WORKERS="${WORKERS:-1}"

if [ "$RUN_MIGRATIONS_ON_START" = "true" ] || [ "$RUN_MIGRATIONS_ON_START" = "1" ]; then
    echo "Running Alembic database migrations..."
    alembic upgrade head
else
    echo "Skipping Alembic migrations (RUN_MIGRATIONS_ON_START=$RUN_MIGRATIONS_ON_START)."
fi

echo "Starting FastAPI server with Uvicorn on ${HOST}:${PORT} (workers=${WORKERS})..."
exec uvicorn main:app --host "$HOST" --port "$PORT" --workers "$WORKERS"
