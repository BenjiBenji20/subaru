#!/bin/sh
set -e

echo "Running Alembic database migrations..."
alembic upgrade head

echo "Starting FastAPI server with Uvicorn..."
exec uvicorn main:app --host 0.0.0.0 --port 8000
