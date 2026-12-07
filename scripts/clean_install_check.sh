#!/bin/bash
# Build the wheel, install it into a fresh venv and drive the installed CLI against tiny random Qwen3 / Gemma-2 servers.
# Run from the checkout root inside an environment that has pytest (pip install -e ".[dev]").
set -euo pipefail
INTERPCTL_CLEAN_INSTALL=1 exec python -m pytest -v -p no:cacheprovider tests/test_clean_install.py "$@"
