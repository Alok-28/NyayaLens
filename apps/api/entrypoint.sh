#!/bin/bash
set -e

# Alembic is configured to run from apps/api/db (script_location = migrations).
# The API works without PostgreSQL, so a failed migration is logged, not fatal.
if [ -z "$DATABASE_URL" ]; then
    echo "DATABASE_URL not set: skipping migrations. The API will keep cases in memory."
else
    echo "Running database migrations..."
    if (cd /app/apps/api/db && alembic upgrade head); then
        echo "Migrations applied."
    else
        echo "Migrations skipped: database not reachable. The API will keep cases in memory."
    fi
fi

echo "Starting server..."
exec "$@"
