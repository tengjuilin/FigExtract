"""Project directory layout — the single place generated-data paths are defined.

    data/figures/      generated figures + truth (data/figures/<task>/, styled: data/figures/_styles/<style>/<task>/)
    data/run_logs/     Inspect eval logs (data/run_logs/<root>/<model>@<effort>/)
    data/run_results/  exported parquet (data/run_results/<root>/<model>@<effort>/)
"""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = ROOT / "configs"
DATA_DIR = ROOT / "data"
FIGURES_DIR = DATA_DIR / "figures"
LOGS_DIR = DATA_DIR / "run_logs"
RESULTS_DIR = DATA_DIR / "run_results"
