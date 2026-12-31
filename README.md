# figextract

A benchmark of how accurately vision-capable LLMs extract numerical values (mean, SD, median, Q1, Q3, pie-chart %) from synthetic scientific figures. Built on [Inspect](https://inspect.aisi.org.uk/), with models called through [OpenRouter](https://openrouter.ai/).

## How it works

1. **Figures**: seeded synthetic data are rendered with matplotlib/seaborn, so figures and ground truth are fully deterministic. The task set is a 129-task full factorial: plot kind (bar, mean, line, point, box, violin) × orientation × error bars × raw points × grouping structure (one-factor: 10 groups / two-factor: hue groups) × axis (linear / log), plus a pie chart.
2. **Prompt**: one unified template (`v1_unified`) with explicit statistic definitions and an exact CSV output header. The parser reads the model's CSV reply.
3. **Scoring**: per value, % relative error (error / truth) and % screen error (error / axis span; log axes use log10 decades). Success is |% screen error| < 1 %. Success is then summarized as accuracy (screen accuracy), precision, recall and F1.
4. **Benchmark design**: 25 figures × 1 epoch per task at `minimal` reasoning effort and high image detail (3,225 calls per model).
5. **Analysis**: results are exported to parquet and analyzed in the notebooks under `notebooks/`.

A separate benchmark on figures from published papers, with ground truth from their source data, is described in [`docs/user-guide/real-figures.md`](docs/user-guide/real-figures.md).

## Setup

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
cp .env.example .env   # then set OPENROUTER_API_KEY in .env (gitignored; never commit it)
```

To use the notebooks, register the Jupyter kernel:

```bash
uv run python -m ipykernel install --user --name figextract --display-name "figextract (uv)"
```

## Running the benchmark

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

- **Models** are listed in `configs/models.yaml`; override with `--models openrouter/<provider>/<model> ...`.
- **Concurrency**: all (model × task) pairs run in one Inspect call; each model gets its own pool of `--max-connections` (default 10).
- **Spend cap**: the $20 cap in `configs/models.yaml` applies only to ad-hoc dev runs, not to `--phase full`, which is uncapped, so check the dry-run estimate first. `uv run python -m figextract.budget status` shows spend.
- **Ad-hoc runs**: `uv run python -m figextract.run --tasks <task_name> --n-figures 5 --yes`. Task names look like `boxplot_vertical_error_complex_log`.
- **Ablations**: figure-appearance styles (`--style dpi_75`, `palette_gray`, `sorted_asc`, ...) must be generated first with `generate --style <name>`, then run with `run --style <name>`.
- **Re-scoring** after parser or scorer changes is free and never needs a model re-run: `uv run python -m figextract.rescore data/run_logs/<dir>`.
- **Browse transcripts**: `uv run inspect view --log-dir data/run_logs`.

## Analysis

```bash
# Execute the meta-analysis notebooks headless and export HTML to html/ (optionally pass notebook numbers)
uv run python notebooks/meta_analysis/run.py [01 07 ...]
```

`notebooks/data-analysis.ipynb` analyzes a single task (set `TASK`). `notebooks/meta_analysis/` holds the cross-task notebooks: error boxplots and distributions, task and factor effects, decimals, time/cost/tokens, model metadata, success classification, human extraction and comparison, reasoning effort, extreme mistakes, summary statistics, the real-figure benchmark, and multi-panel paper figures.

## Layout

| Path | Contents |
| --- | --- |
| `src/figextract/` | task registry, data generation, plotting, prompts, parsing, scoring, runner, export, power analysis, real-figure benchmark |
| `configs/` | models, pricing, model metadata |
| `notebooks/` | single-task and meta-analysis notebooks |
| `docs/` | Sphinx documentation (`uv run --group docs sphinx-build -b html docs docs/_build/html`), incl. `releases/dev-history.md` |
| `data/` (`figures_synthetic/`, `figures_real/`, `run_human_synthetic/`, `run_logs/`, `run_results/`) | generated, gitignored |

Design decisions and conventions are recorded in `CLAUDE.md`.
