#!/bin/bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SOURCE="$(cd "$(dirname "$0")" && pwd)/app.py"
TARGET="$ROOT/app.py"
if [[ ! -f "$TARGET" ]]; then echo "ERROR: $TARGET not found. Run this installer from inside ~/ZEUS/zeus-day3-agent."; exit 1; fi
if [[ ! -f "$SOURCE" ]]; then echo "ERROR: Upgrade app.py is missing."; exit 1; fi
STAMP="$(date +%Y%m%d-%H%M%S)"
cp "$TARGET" "$ROOT/app.py.backup-day3-$STAMP"
cp "$SOURCE" "$TARGET"
echo "ZEUS Day 3 backend v0.9.0 installed."
echo "Backup: app.py.backup-day3-$STAMP"
echo "Your zeus_memory.db was not replaced."
echo "Restart FastAPI to initialize the agent tables."
