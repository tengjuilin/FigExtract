# figextract — agent memory & design decisions

Benchmark of LLM extraction of numerical values (mean, SD, median, Q1, Q3, pie %) from synthetic scientific figures, built on Inspect (https://inspect.aisi.org.uk/) with models via OpenRouter. See `README.md` for setup and how to run.

## Ground rules
- Python only; `uv` for packages (`uv sync`, `uv run ...`). Python 3.12.
- **Never commit or print the API key.** `OPENROUTER_API_KEY` lives in `.env` (gitignored).
- **Spend cap ($20, `configs/models.yaml`) is dev-only**: it and the per-sample `cost_limit` apply to ad-hoc runs (counted from logs under `logs/`), NOT to `--phase full`, which is uncapped. Still dry-run first (`run` without `--yes`) to see the estimate; `python -m figextract.budget status`.
- `archive/` (gitignored) holds the original per-task notebooks — read-only reference.
- `data/`, `logs/`, `results/` are generated and gitignored. Figures are deterministic from seeds.
- Re-scoring after parser/scorer changes is free: `python -m figextract.rescore logs/<dir>`. Never re-run models for that.
- Delegate mechanical/porting work to Sonnet subagents; keep design/scoring decisions here.

## Layout
`src/figextract/`: `specs.py` (TaskSpec registry, 129-task factorial) · `data_gen.py` (seeded data + truth) · `plotting.py` (renderers) · `style.py` (figure-style ablations) · `generate.py` (CLI, contact sheet) · `prompts.py` · `parsing.py` · `scoring.py` (scorer, metrics, epoch reducer) · `classify.py` (success → accuracy/precision/recall/F1) · `tasks.py` (Inspect `@task figextract`) · `budget.py` (pricing, ledger) · `run.py` (runner, phase `full` or ad-hoc `--tasks`) · `rescore.py` · `export.py` (logs → parquet) · `power.py` (variance components → N/E). `configs/`: `models.yaml` (models, cap), `pricing.yaml` (generated), `model_meta.yaml`.

`notebooks/`: `data-analysis.ipynb` (set `TASK`) and `meta_analysis/` (cross-task, split by topic for render speed, numbered 01–09; `04a` = rounding, precision and tick snapping with screen-resolution nulls, supersedes the raw-decimals view of `04`; `09_reasoning` = effort sweep, reads `[results/full, results/reasoning]`, analyses every model with >1 effort (paired vs its lowest effort); `figures` = multi-panel paper figures, PDFs in `pdf/`, gitignored). Each meta notebook sets `RESULTS`/`PROMPT`/`EXPERIMENTS`, calls `mc.load(...)` from the shared `meta_common.py`, then explicitly imports the helpers and data-dependent names it uses — after `load`, which sets them — so IDEs resolve every name. `run.py` executes them headless and exports `html/<name>.html` (gitignored; the .ipynb stay output-free).

## Environment setup
`uv venv` alone creates an EMPTY venv — always run `uv sync` afterwards (or just `uv run ...`, which syncs). Notebooks use the Jupyter kernel `figextract` ("figextract (uv)", pinned in notebook metadata), which runs `.venv/bin/python3`; (re)register it after recreating the venv with `uv sync && uv run python -m ipykernel install --user --name figextract --display-name "figextract (uv)"`. If `import figextract` fails in the kernel, macOS may have hidden the editable `.pth` (`ls -lO .venv/lib/python3.12/site-packages/*.pth`); fix with `uv sync --reinstall-package figextract`.

## Workflow
```bash
uv run python -m figextract.generate --all --contact-sheet
uv run pytest                                                  # incl. mockllm end-to-end ($0)
uv run python -m figextract.run --phase full                   # estimate; add --yes to run
uv run python -m figextract.export logs/full --out results/full --per-model   # likewise logs/reasoning -> results/reasoning
uv run python -m figextract.power                              # N/E recommendation
uv run python notebooks/meta_analysis/run.py [01 07 ...]       # meta-analysis notebooks -> html/
uv run inspect view --log-dir logs
```

## Design decisions
- **Result layout**: one folder per model setting, `logs/<root>/<model>@<effort>/` and `results/<root>/<model>@<effort>/`, `<model>` = API name with `:` for `/`, `<effort>` = reasoning effort (`model_dir`: `openrouter/google/gemini-3.8-flash`, `minimal` → `google:gemini-3.8-flash@minimal`). Roots: `full` = the benchmark (all `@minimal`); `reasoning` = reasoning-effort sensitivity runs (`run --phase full --reasoning high --log-dir reasoning`), kept out of `full` so main notebooks show one row per model. `run --phase full` files only its own logs (concurrent runs into one root are safe); otherwise `export --organize logs/<dir> --into logs/<root>`. Notebooks and `power` read all folders via `load_results` (`RESULTS` defaults to `results/full`; a list of roots is concatenated, e.g. `[results/full, results/reasoning]`); re-export one setting by pointing `export` at its log folder.
- **Tasks** = full factorial (129 = 128 + pie), named `{kind}plot_{orientation}[_error][_point][_complex][_log]`: kind {bar, mean, line, point, box, violin} × orientation {vertical, horizontal} × error bars × raw points (swarm) × design {simple = 10 groups, complex = 3×3 hue (5×3 for pointplot)} × axis {linear, log}. Excluded: mean/box/violin without error (bars/whiskers/quartiles are intrinsic), pointplot with raw points (convention). Counts: bar 32, line 32, mean/point/box/violin 16 each. Only canonical names are accepted (`ARCHIVE_CODED` marks tasks with archive generation code). Simple design with neither error nor points uses one value per group; anything showing replicates uses 20 replicates. Export carries the factor columns (`Plot Kind, Orientation, Error Bars, Raw Points, Design, Axis`). Lineplots are drawn manually (ax.errorbar, dodged to match swarmplot).
- **Log axes** (1e-2..1e2, 4 decades): truth is the ARITHMETIC mean ± SD (user decision). The renderer sets the log scale AFTER the aggregate plot — seaborn aggregates in log space (geometric mean) if the axis is already log, e.g. `log_scale=True`. Swarm is drawn after the scale. Replicate data are lognormal per group (median loguniform 0.2–20, log-SD U(0.2,0.5)) so all points are on-axis and Mean − SD > 0 (tested). Violins on log: `cut=0, density_norm="width"`. Prompt SD definition is log-specific (bars look asymmetric).
- **Seeds**: simple designs `seed=img_idx`; replicate/complex `img_idx*100+6` (archive). Figures 0–19 match archive data; same seed across plot types → paired comparisons across chart types.
- **Truth**: sample stats (mean, SD ddof=1, linear quartiles) = what seaborn/matplotlib draws.
- **Metrics** per value: % error = err/truth; % screen error = err/axis span (linear 0–100; pie 100 pp; **log axes in log10 decades**: (log10 pred − log10 truth) / decades of the axis, e.g. pred 1e4, true 2e4, axis 1e3..1e5 → −0.301/2; applied to the SD value itself for SD). Missing groups → `coverage`; parse failure → `parsed`=0 and NaN errors (nan-aware metrics/reducer).
- **Prompt**: `v1_unified`, the only prompt — one template, explicit stat definitions ("SD = half-length of the error bar, not the endpoint"), exact CSV header.
- **Parser** anchors on the last line that looks like the expected header (models sometimes reason in comma-laden prose before the CSV). Endpoint columns used only if explicitly named.
- **Benchmark design**: N=25 figures × E=1 epoch per task, reasoning `minimal` (3,225 calls/model). E=1 means run-to-run variability is NOT measurable in the main benchmark; it is to be quantified by a top-model sensitivity study (3 epochs). Other sensitivity analyses (prompt, reasoning curve, figure appearance, resolution) are likewise for top models only.
- **Time to result**: exported per sample in `samples.parquet` — `latency_s` (sum of model-call working time = API round-trip; primary time metric), `working_time_s`, `total_time_s` (wall clock incl. queueing under `max_connections`; NOT comparable across runs), `output_tps`, `retries`, `cache_hit` (exclude hits). Latency depends on OpenRouter provider routing/load and time of day — for a fair timing comparison run models interleaved in the same session with a fixed `--max-connections`.
- **Concurrency**: `run.py` submits every (model × task × prompt) as ONE `inspect_eval` call (`build_tasks`, `task_with(model=…)`): models run in parallel, each with its own pool of `--max-connections` (default 10, per model), and `--max-tasks` defaults to all tasks. Reasoning effort sits on the model's GenerateConfig, so logs record it in `model_generate_config`. Budget is guarded pre-flight and by per-sample `cost_limit`.
- **Cost estimate** (`budget.estimate_cost`): per-task mean tokens (incl. cache read/write) from logs of the same model × effort × style × image detail, at current prices; relaxes detail, then style, then effort (output rescaled by `EFFORT_SCALE`). Exact for re-runs; ~0.75–1.9× for an unmeasured effort; a model with no logs falls back to a-priori constants and can be off >5× (output tokens at `minimal` vary ~100× across models) — pilot it first.
- **Reasoning**: OpenRouter rejects `reasoning_effort=none` for some models ("Reasoning is mandatory"); `minimal` is the lowest setting that works for all configured models.
- **Max tokens = 2^16** (`DEFAULT_MAX_TOKENS` in tasks.py): reasoning models can burn thousands of tokens before the CSV; billing is per token used.
- **Image detail = high** (`image_detail` task arg / `--image-detail`, default for all models): GPT's `auto` billed ~half the image tokens of other models. Logged as `Image Detail` in the export.
- **Figure-style ablations** (`style.py`, `FigureStyle`): dpi, fig_scale/figsize, marker_scale/marker, palette, sort_groups (asc/desc), n_groups, n_hue. `baseline` = benchmark figures. Presets in `STYLES` (dpi_*, size_*, marker_*, palette_*, sorted_*, groups_*, hue_2); styled data in `data/_styles/<style>/<task>/` (same seeds → paired with baseline). Use `generate --style X`, `run --style X --image-detail ...`; export has `Style`/`Image Detail` columns. Sorting relabels groups so means are monotone along A, B, C...
- **Success classification** (`classify.py`, meta-analysis notebook 07): success = |% screen error| < 1 % alone (`classify.DEFAULT`, user decision; |% error| is not used because truth < axis span makes |% error| > |% screen error|, which rewards large true values and over-penalises log axes). Per truth value: TP = reported & success, FP = reported & not, FN = missing (incl. unparsed/errored samples, counted from `samples`). No TN → Accuracy = TP/(TP+FP+FN). Recall ≈ 1 (coverage ~100 %), so accuracy ≈ precision. Sensitivity grid: thresholds {0.1, 0.25, 0.5, 1, 2, 5} % for screen alone, % error alone, and screen × % error with AND / OR.

## Documentation
Official project name: **FigExtract**. Docs are Sphinx + pydata-sphinx-theme in `docs/` (MyST markdown; deps in the `docs` group). Top-level sections, one folder each: `user-guide/` (overview, installation, running, analysis, design), `tutorials/` (first-run, add-a-model, style-ablation), `examples/` (figure gallery in `_static/examples/`, prompt/answer/score walk-through, pandas recipes), `api/` (autodoc), `releases/` (release notes, `dev-history.md`). Navbar right side is icons only: search, theme switcher, GitHub (`html_theme_options` in `conf.py`). Build: `uv run --group docs sphinx-build -b html docs docs/_build/html` (output gitignored). Keep narrative pages in sync with this file's design decisions.

## History
Dev phases P0–P4 (budget ledger, findings, variance pilot, removed conventions) are in `docs/releases/dev-history.md`. Key carry-overs: log axes and raw points are harder; violin/box are the hardest kinds; reasoning above `minimal` gave no accuracy gain; figures buy more precision than epochs.

## Open items
- Define `y_barplot_horizontal_error_point_complex_rot` (archive meta-analysis lists it; no code; TODO in `specs.py`).
- Human baseline import (archive has "human" results) — export format accepts Model="human".
