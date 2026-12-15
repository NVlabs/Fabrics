#!/usr/bin/env bash
set -euo pipefail

if [[ "${1:-}" == "--isaacsim" ]]; then
    shift
    python -m pytest -q tests/test_physics_tracking_isaacsim.py "$@"
else
    python -m pytest -q tests/ "$@"
fi
