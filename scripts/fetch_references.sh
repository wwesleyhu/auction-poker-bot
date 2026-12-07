#!/usr/bin/env bash
# Clone the reference engines/bots from the setup guide into external/ (gitignored).
# These are for reading and benchmarking against, not for copying into src/.
set -uo pipefail
cd "$(dirname "$0")/.."
mkdir -p external && cd external

clone() {  # clone <url> <dir> [commit]: pin the repos the results depend on
  if [ -d "$2" ]; then echo "skip  $2 (already present)"; return; fi
  if [ -n "${3:-}" ]; then
    if git clone "$1" "$2" >/dev/null 2>&1 && git -C "$2" checkout -q "$3"; then echo "ok    $2 @ $3"; else echo "FAIL  $1"; fi
  elif git clone --depth 1 "$1" "$2" >/dev/null 2>&1; then echo "ok    $2"; else echo "FAIL  $1"; fi
}

clone https://github.com/mitpokerbots/engine-2026   engine-2026            # newer engine layout (reference only)
clone https://github.com/mitpokerbots/engine-2024   engine-2024   3473fac  # THE game: 2024 Auction Hold'em engine (rules source, RULES.md)
clone https://github.com/gtowizard-ai/mitpoker-2024 mitpoker-2024 9b7a1dd  # strong Auction Hold'em benchmark bot
clone https://github.com/mitpokerbots/pbots_calc    pbots_calc             # C ranged-equity calculator
