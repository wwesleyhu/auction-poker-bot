#!/usr/bin/env bash
# Assemble an official-engine bot directory for one apbot registry name.
#   ./scripts/build_mit_bot.sh eq+threshold+opp     ->  build/mit_bots/eq+threshold+opp/
# The directory holds the official python skeleton (copied from external/, not committed), our
# player.py shim, and a commands.json that runs it with this project's .venv Python. PYTHONPATH is set
# explicitly because Python 3.13 skips .pth files with the macOS hidden flag, which can break the
# editable install (see README, Troubleshooting).
set -euo pipefail
cd "$(dirname "$0")/.."
NAME="${1:?usage: build_mit_bot.sh <registry bot name>}"
SKEL=external/engine-2024/python_skeleton/skeleton
[ -d "$SKEL" ] || { echo "missing $SKEL: run scripts/fetch_references.sh first"; exit 1; }
[ -x .venv/bin/python ] || { echo "missing .venv: run 'uv sync' first"; exit 1; }

OUT="build/mit_bots/$NAME"
rm -rf "$OUT" && mkdir -p "$OUT"
cp -R "$SKEL" "$OUT/skeleton"
cp bots/mit_player.py "$OUT/player.py"
echo "$NAME" > "$OUT/bot_name.txt"
cat > "$OUT/commands.json" <<JSON
{"build": [], "run": ["env", "PYTHONPATH=$PWD/src", "$PWD/.venv/bin/python", "player.py"]}
JSON
PYTHONPATH=src .venv/bin/python -c "from apbot.registry import make; make('$NAME')"
echo "built $OUT"
