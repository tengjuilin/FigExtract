# FigExtract

**FigExtract** is a benchmark of how accurately vision-capable LLMs extract numerical values (mean, SD, median, Q1, Q3, pie-chart %) from synthetic scientific figures. It is built on [Inspect](https://inspect.aisi.org.uk/), with models called through [OpenRouter](https://openrouter.ai/).

- **129 tasks**: a full factorial of plot kind (bar, mean, line, point, box, violin) × orientation × error bars × raw points × grouping structure (one-factor / two-factor) × linear/log axis, plus a pie chart.
- **Deterministic ground truth**: figures are rendered from seeded data, so every figure and its true values can be regenerated exactly.
- **Screen-scale scoring**: each value is scored as error relative to the axis span; a value counts as a success when it is within 1 % of the axis.
- **Cost-aware runner**: every run prints a cost estimate first and only calls models with `--yes`.

## Quick start

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/tengjuilin/FigExtract.git
cd FigExtract
uv sync
cp .env.example .env   # set OPENROUTER_API_KEY in .env
```

Generate the figures and ground truth, then check the pipeline at no cost:

```bash
uv run python -m figextract.generate --all --contact-sheet
uv run pytest
```

Estimate the cost of the full benchmark, run it, and export the results:

```bash
uv run python -m figextract.run --phase full          # estimate only
uv run python -m figextract.run --phase full --yes    # run
uv run python -m figextract.export data/run_logs/full --out data/run_results/full --per-model
```

New to FigExtract? Start with the tutorial {doc}`tutorials/first-run`.

## Documentation

<div class="vp-cards">
<div class="vp-card">

**[User Guide](user-guide/index.md)**

How FigExtract works, installation, running the benchmark, analysis, and design decisions.

</div>
<div class="vp-card">

**[Tutorials](tutorials/index.md)**

Step-by-step walkthroughs: a first small run, adding a model, and a figure-style ablation.

</div>
<div class="vp-card">

**[Examples](examples/index.md)**

Example figures for each plot kind, a prompt and model answer with its scores, and pandas recipes.

</div>
<div class="vp-card">

**[API Reference](api/index.md)**

Module-by-module reference generated from the docstrings in `src/figextract/`.

</div>
<div class="vp-card">

**[Releases](releases/index.md)**

Release notes and the development history that shaped the current design.

</div>
</div>

## For coding agents

The documentation sources are plain Markdown in `docs/` of the repository; every page also links to its source. Rules that matter when changing code or running the benchmark:

- Use `uv` (`uv sync`, `uv run ...`). Never print or commit `OPENROUTER_API_KEY`.
- Run `figextract.run` without `--yes` first; it only estimates cost.
- Re-scoring after parser or scorer changes is free: `uv run python -m figextract.rescore data/run_logs/<dir>`. Never re-run models for that.
- `data/` (`figures_synthetic/`, `figures_real/`, `run_human_synthetic/`, `run_logs/`, `run_results/`) is generated and gitignored.
- Design decisions are recorded in `CLAUDE.md` at the repository root and summarized in {doc}`user-guide/design`.

```{toctree}
:hidden:
:maxdepth: 2

User Guide <user-guide/index>
Tutorials <tutorials/index>
Examples <examples/index>
API Reference <api/index>
Releases <releases/index>
```
