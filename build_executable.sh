#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

echo "Cleaning previous build artifacts..."
rm -rf build dist llm-probe.spec

echo "Building executable with PyInstaller..."
pyinstaller \
    --onefile \
    --name llm-probe \
    --add-data "llm_probe/probes:llm_probe/probes" \
    --add-data "llm_probe/templates:llm_probe/templates" \
    --noconsole \
    llm_probe/cli.py

echo "Build complete: dist/llm-probe"
