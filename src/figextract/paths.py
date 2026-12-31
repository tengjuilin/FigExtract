"""Project directory layout — the single place generated-data paths are defined.

    data/figures_synthetic/    generated figures + truth (data/figures_synthetic/<task>/, styled: data/figures_synthetic/_styles/<style>/<task>/)
    data/figures_real/         real figures with source data (data/figures_real/<doi folder>/), see data/figures_real/CLAUDE.md
    data/run_human_synthetic/  human extraction of synthetic figures (raw/, processed/)
    data/run_logs/             Inspect eval logs (data/run_logs/<root>/<model>@<effort>/)
    data/run_results/          exported parquet (data/run_results/<root>/<model>@<effort>/)
"""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = ROOT / "configs"
DATA_DIR = ROOT / "data"
FIGURES_DIR = DATA_DIR / "figures_synthetic"
REAL_DIR = DATA_DIR / "figures_real"
HUMAN_SYNTHETIC_DIR = DATA_DIR / "run_human_synthetic"
LOGS_DIR = DATA_DIR / "run_logs"
RESULTS_DIR = DATA_DIR / "run_results"
