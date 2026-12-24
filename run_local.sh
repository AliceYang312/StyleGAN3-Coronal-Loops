#!/usr/bin/env bash
# Use the activated environment, or PYTHON=/absolute/path/to/python.
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
exec "${PYTHON:-python}" "$SCRIPT_DIR/local_pipeline.py" "$@"
