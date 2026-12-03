#!/bin/sh
set -eu
cd "$(dirname "$0")/.."

if [ -f "pathology-rag/.venv/bin/python" ]; then
    PYTHON="pathology-rag/.venv/bin/python"
elif [ -f ".venv/bin/python" ]; then
    PYTHON=".venv/bin/python"
elif command -v python3 >/dev/null 2>&1; then
    PYTHON="python3"
else
    PYTHON="python"
fi

export PYTHONPATH="$PWD/pathology-rag/src${PYTHONPATH:+:$PYTHONPATH}"
"$PYTHON" -m pathrag.mcp_calculators.network_server &
server_pid=$!
trap 'kill "$server_pid" 2>/dev/null || true' EXIT
trap 'exit 130' INT TERM
"$PYTHON" -m streamlit run streamlit_app.py
