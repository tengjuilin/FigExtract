# figextract: agent memory

Benchmark of LLM extraction of numerical values (mean, SD, median, Q1, Q3, pie %) from synthetic
and real scientific figures, built on Inspect (https://inspect.aisi.org.uk/), models via OpenRouter.
Official project name: **FigExtract**. Setup: `README.md`.

Read the matching file before working in an area:
- `src/figextract/CLAUDE.md`: module map, benchmark and pipeline design decisions
- `notebooks/meta_analysis/CLAUDE.md`: notebook contents, conventions, manuscript figure numbering
- `docs/user-guide/real-figures.md`: real-figure benchmark rules (the reference)
- `data/figures_real/CLAUDE.md` (gitignored): per-paper extraction notes, add-a-paper workflow
- `docs/releases/dev-history.md`: dev phases, budget ledger, findings, removed conventions

## Ground rules
- Python 3.12 only; `uv` for packages (`uv sync`, `uv run ...`).
- **Never commit or print the API key.** `OPENROUTER_API_KEY` lives in `.env` (gitignored).
- **Dry-run first** (`run` without `--yes`) to see the cost estimate. The $20 cap
  (`configs/models.yaml`) and per-sample `cost_limit` cover ad-hoc runs only (counted from
  `data/run_logs/`); `--phase full` is **uncapped**.
- **Never re-run models after parser/scorer changes**; re-scoring is free (`figextract.rescore`).
- `data/` is generated and gitignored: `figures_synthetic/` (figures + truth, deterministic from
  seeds), `run_logs/` (eval logs), `run_results/` (parquet). Paths are defined once in `paths.py`.
- `archive/` (gitignored) holds the original per-task notebooks; read-only reference.
- Notebooks stay output-free in git.
- Delegate mechanical/porting work to Sonnet subagents; keep design/scoring decisions here.

## Commands
```bash
uv run python -m figextract.generate --all --contact-sheet
uv run pytest                                      # incl. mockllm end-to-end ($0)
uv run python -m figextract.run --phase full       # estimate; add --yes to run
uv run python -m figextract.budget status          # dev spend against the cap
uv run python -m figextract.rescore data/run_logs/<dir>
# export: likewise data/run_logs/reasoning -> data/run_results/reasoning
uv run python -m figextract.export data/run_logs/full --out data/run_results/full --per-model
uv run python -m figextract.power                  # N/E recommendation

# Real figures: dry run on the benchmark set; add --yes, and --max-usd X if needed
uv run python -m figextract.real_run --models M
# Finish a run cut short (OpenRouter 402)
uv run python -m figextract.real_run --models M --only-missing --max-connections 2 --yes
uv run python -m figextract.real_export            # data/run_logs/real -> data/run_results/real

uv run python notebooks/meta_analysis/run.py [01 07 ...]           # notebooks -> html/
uv run inspect view --log-dir data/run_logs
uv run --group docs sphinx-build -b html docs docs/_build/html     # docs (gitignored output)
```

## Decisions not to change without asking
- **Truth** is what the figure draws: sample mean, SD (ddof=1), linear quartiles. On log axes it is
  the ARITHMETIC mean ± SD.
- **Success** = |% screen error| < 1 % alone, never relative error. Accuracy under this criterion is
  **screen accuracy**; under |% relative error| < 1 % it is **relative accuracy**.
- **Benchmark** = 129 tasks × 25 figures × 1 epoch, reasoning `minimal`, image detail `high`, prompt
  `v1_unified` (the only prompt). Run-to-run variability is not measurable at 1 epoch.
- **Result roots**: `full` = benchmark, all `@minimal`; `reasoning` = effort sweeps, kept out of
  `full` so the main notebooks show one row per model.
- **Real figures**: order matching and the **5 % rule**; missing values count as misses; truth `SD`
  = drawn error-bar arm whatever the bar is (analyse by `Error Bar Type`, never convert).

## Key findings (details in `docs/releases/dev-history.md`)
Log axes and raw points are harder; violin/box are the hardest kinds; reasoning above `minimal` gave no
accuracy gain; figures buy more precision than epochs.

## Environment
- `uv venv` alone creates an EMPTY venv; always run `uv sync` afterwards (or just `uv run ...`).
- Notebooks use the Jupyter kernel `figextract`. After recreating the venv, re-register it:
  `uv sync && uv run python -m ipykernel install --user --name figextract --display-name "figextract (uv)"`
- If `import figextract` fails in the kernel, macOS may have hidden the editable `.pth`
  (`ls -lO .venv/lib/python3.12/site-packages/*.pth`); fix with
  `uv sync --reinstall-package figextract`.

## Documentation
Sphinx + pydata-sphinx-theme in `docs/` (MyST markdown). One folder per section: `user-guide/`,
`tutorials/`, `examples/`, `api/` (autodoc), `releases/`. Navbar right side is icons only (search,
theme switcher, GitHub). Keep narrative pages in sync with the design decisions in these files.
