#!/bin/sh
# Run in a synced developer checkout. The built assets are also used by pytest.
set -eu
cd "$(dirname "$0")/.."
npm --prefix frontend run typecheck
npm --prefix frontend run test:unit
npm --prefix frontend run build
uv run ruff check .
uv run ruff format --check .
uv run mypy src/evalscope
uv run pytest "$@"
