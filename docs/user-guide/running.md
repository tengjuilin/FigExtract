# Running the benchmark

The benchmark runs in five steps. Every command is run from the repository root.

```bash
# 1. Generate figures and ground truth into data/figures_synthetic/
uv run python -m figextract.generate --all --contact-sheet

# 2. (Optional) run the tests, including an end-to-end run with a mock model ($0)
uv run pytest

# 3. Estimate cost without calling any API; add --yes to run for real
uv run python -m figextract.run --phase full
uv run python -m figextract.run --phase full --yes

# 4. Export logs to parquet (one folder per model setting, <model>@<effort>)
uv run python -m figextract.export data/run_logs/full --out data/run_results/full --per-model

# 5. Choose figures (N) and epochs (E) from the variance components
uv run python -m figextract.power
```

## Options

- **Models** are listed in `configs/models.yaml`; override with `--models openrouter/<provider>/<model> ...`.
- **Concurrency**: all (model × task) pairs run in one Inspect call; each model gets its own pool of `--max-connections` (default 10).
- **Spend cap**: the $20 cap in `configs/models.yaml` applies only to ad-hoc dev runs, not to `--phase full`, which is uncapped, so check the dry-run estimate first. `uv run python -m figextract.budget status` shows spend.
- **Ad-hoc runs**: `uv run python -m figextract.run --tasks <task_name> --n-figures 5 --yes`. Task names look like `boxplot_vertical_error_complex_log`.
- **Ablations**: figure-appearance styles (`--style dpi_75`, `palette_gray`, `sorted_asc`, ...) must be generated first with `generate --style <name>`, then run with `run --style <name>`.
- **Re-scoring** after parser or scorer changes is free and never needs a model re-run: `uv run python -m figextract.rescore data/run_logs/<dir>`.
- **Browse transcripts**: `uv run inspect view --log-dir data/run_logs`.

## Command reference

| Command | Purpose | Calls models? |
| --- | --- | --- |
| `python -m figextract.generate --all [--contact-sheet] [--style S]` | render figures and truth into `data/figures_synthetic/` | no |
| `python -m figextract.run --phase full` / `--tasks T ...` | estimate cost; with `--yes`, run | only with `--yes` |
| `python -m figextract.export data/run_logs/<dir> --out data/run_results/<dir> --per-model` | logs → parquet | no |
| `python -m figextract.rescore data/run_logs/<dir>` | re-score existing logs | no |
| `python -m figextract.power` | recommend figures (N) and epochs (E) | no |
| `python -m figextract.budget status` | show dev spend against the cap | no |
| `inspect view --log-dir data/run_logs` | browse transcripts | no |

Prefix each command with `uv run`. Run any command with `--help` for all options.
