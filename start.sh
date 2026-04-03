#!/bin/bash
# AbBind-GNN v3 — Quick start script
# Usage: ./start.sh [mock|real]
#   mock  (default) — instant startup, no model download, uses random embeddings
#   real            — downloads ESM-2 650M on first run (~1.3GB, ~5 min)

set -e
cd "$(dirname "$0")"

MODE="${1:-mock}"

if [ "$MODE" = "real" ]; then
  echo "Starting with real ESM-2 embeddings (first run downloads 1.3GB model)..."
  export USE_MOCK_ESM=false
else
  echo "Starting with mock embeddings (instant, no download)..."
  export USE_MOCK_ESM=true
fi

export USE_SYNTHETIC=true
export USE_ESMFOLD=false

echo ""
echo "  Dashboard → http://localhost:8000"
echo "  API Docs  → http://localhost:8000/docs"
echo "  Health    → http://localhost:8000/health"
echo ""

.venv/bin/python -m uvicorn abbind_gnn.api.app:app \
  --host 0.0.0.0 \
  --port 8000 \
  --reload
