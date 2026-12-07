"""One-command reproduction: regenerates everything in results/ referenced by the README.
(Official-engine matches vs. GTO Wizard are separate: see README, they need the C++ build.)"""

from __future__ import annotations

import runpy
import sys
from pathlib import Path

HERE = Path(__file__).parent
# Order matters: tuning writes the parameters every later step uses. Steps run one at a time because
# each one already uses every core. The preflop table is shipped in src/apbot/data and isn't rebuilt
# here (about 20 minutes on 10 cores); run build_preflop_table.py to regenerate it.
STEPS = [
    "equity_reference.py", "bench_equity.py", "tune.py", "ablation.py", "run_tournament.py",
    "plot_auction.py", "leak_test.py", "lambda_over_time.py", "record_regression.py",
]

if __name__ == "__main__":
    sys.path.insert(0, str(HERE))
    for step in STEPS:
        print(f"\n=== {step} ===", flush=True)
        sys.argv = [step]
        runpy.run_path(str(HERE / step), run_name="__main__")
