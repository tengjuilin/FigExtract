# src/figextract: modules and design decisions

User-facing summary: `docs/user-guide/design.md`; keep it in sync. Tests: `src/tests/`.
Configs: `configs/models.yaml` (models, cap), `pricing.yaml` (generated), `model_meta.yaml`.

## Modules
| Module | Role |
| --- | --- |
| `paths.py` | ROOT, `data/figures_synthetic`, `data/run_logs`, `data/run_results` |
| `specs.py` | TaskSpec registry, 129-task factorial |
| `data_gen.py` | seeded data + truth |
| `plotting.py` | renderers; `draw` returns fig/ax, `render` saves |
| `style.py` | figure-style ablations |
| `generate.py` | CLI, contact sheet |
| `prompts.py`, `parsing.py` | prompt, answer parser |
| `scoring.py` | scorer, metrics, epoch reducer |
| `classify.py` | success → accuracy/precision/recall/F1 |
| `tasks.py` | Inspect `@task figextract` |
| `budget.py` | pricing, ledger, cost estimate |
| `run.py` | runner, phase `full` or ad-hoc `--tasks` |
| `rescore.py`, `export.py` | re-score logs; logs → parquet |
| `power.py` | variance components → N/E |

Real-figure benchmark, kept separate from the synthetic runner (rules:
`docs/user-guide/real-figures.md`, user decisions 2026-12-15):
- `real_import.py`, `real_tasks.py`, `real_run.py` (benchmark set only; `--all-figures` for all)
- `real_select.py`: benchmark set. Per Experiment, ≤ 30 figures → all; > 30 → first figure (natural
  PNG-stem order) of each colour-style group = same paper × Experiment × `Error Bar Type`,
  colour-histogram cosine ≥ 0.95.
- `real_export.py`: `add_rule5` = 5 % rule: drop SD arms < 5 % of the axis, values < 5 % above the
  axis bottom, truth = 0. Analyses use `values_matched` filtered on `Selected` & `Rule5 Keep`.
- `real_human_panel.py`: 40 figures in `data/figures_real/human`, extracted by one rater; processed
  and scored against the models in `data/run_human_real`.

## Tasks and data
- **Names**: `{kind}plot_{orientation}[_error][_point][_complex][_log]`; only canonical names are
  accepted (`ARCHIVE_CODED` marks tasks with archive generation code). Factors: kind {bar, mean, line,
  point, box, violin} × orientation × error bars × raw points (swarm) × grouping structure × axis.
  Counts: bar 32, line 32, mean/point/box/violin 16 each, + pie = 129.
- **Excluded**: mean/box/violin without error (intrinsic), pointplot with raw points (convention).
- **Grouping structure**: one-factor = 10 groups, two-factor = 3×3 hue (5×3 for pointplot); `simple` /
  `complex` in the code, `Design` column and task names.
- **Replicates**: one-factor with neither error nor points has one value per group; anything showing
  replicates uses 20.
- **Seeds**: simple designs `seed=img_idx`; replicate/complex `img_idx*100+6` (archive). Figures 0–19
  match archive data; same seed across plot types → paired comparisons across chart types.
- **Lineplots** are drawn manually (`ax.errorbar`, dodged to match swarmplot).
- **Log axes** (1e-2..1e2, 4 decades): set the log scale AFTER the aggregate plot; seaborn aggregates in
  log space (geometric mean) if the axis is already log, e.g. `log_scale=True`. Swarm is drawn after
  the scale. Replicates are lognormal per group (median loguniform 0.2–20, log-SD U(0.2,0.5)) so all
  points are on-axis and Mean − SD > 0 (tested). Violins: `cut=0, density_norm="width"`. The prompt's
  SD definition is log-specific (bars look asymmetric).
- **Styles** (`FigureStyle`): dpi, fig_scale/figsize, marker_scale/marker, palette, sort_groups
  (asc/desc; relabels groups so means are monotone along A, B, C...), n_groups, n_hue. `baseline` =
  benchmark figures. Presets in `STYLES` (dpi_*, size_*, marker_*, palette_*, sorted_*, groups_*,
  hue_2). Data in `data/figures_synthetic/_styles/<style>/<task>/`, same seeds → paired with baseline.
  Use `generate --style X`, then `run --style X --image-detail ...`.

## Prompt, parsing, scoring
- **Prompt** `v1_unified`: one template, explicit stat definitions ("SD = half-length of the error bar,
  not the endpoint"), exact CSV header.
- **Parser** anchors on the last line that looks like the expected header (models sometimes reason in
  comma-laden prose before the CSV). Endpoint columns used only if explicitly named.
- **|% relative error|** = err/truth (column `Percent Error`). **|% screen error|** = err/axis span
  (linear 0–100; pie 100 pp; log axes: (log10 pred − log10 truth) / decades of the axis, e.g. pred 1e4,
  true 2e4, axis 1e3..1e5 → −0.301/2; applied to the SD value itself for SD).
- Missing groups → `coverage`; parse failure → `parsed`=0 and NaN errors (nan-aware metrics/reducer).
- **Success** (`classify.DEFAULT`): |% screen error| < 1 % alone. Relative error is not used because
  truth < axis span makes it larger than screen error, which rewards large true values and
  over-penalises log axes. TP = reported & success, FP = reported & not, FN = missing (incl.
  unparsed/errored samples, counted from `samples`); no TN → accuracy = TP/(TP+FP+FN). Recall ≈ 1, so
  accuracy ≈ precision. Sensitivity grid: {0.1, 0.25, 0.5, 1, 2, 5} % for screen alone, relative
  alone, and screen × relative with AND / OR.

## Running models
- **Benchmark**: N=25 × E=1 per task (3,225 calls/model). Run-to-run variability is to be quantified by a
  top-model sensitivity study (3 epochs); other sensitivity analyses (prompt, reasoning curve, figure
  appearance, resolution) are likewise for top models only.
- **Concurrency**: every (model × task × prompt) goes in ONE `inspect_eval` call (`build_tasks`,
  `task_with(model=…)`); models run in parallel, each with its own pool of `--max-connections` (default
  10), and `--max-tasks` defaults to all tasks. Reasoning effort sits on the model's GenerateConfig, so
  logs record it in `model_generate_config`. Budget is guarded pre-flight and by per-sample `cost_limit`.
- **Reasoning**: OpenRouter rejects `reasoning_effort=none` for some models ("Reasoning is mandatory");
  `minimal` is the lowest setting that works for all configured models.
- **Max tokens = 2^16** (`DEFAULT_MAX_TOKENS`): reasoning models can burn thousands of tokens before the
  CSV; billing is per token used.
- **Image detail = high** (`--image-detail`): GPT's `auto` billed ~half the image tokens of other models.
- **Cost estimate** (`budget.estimate_cost`): per-task mean tokens (incl. cache read/write) from logs of
  the same model × effort × style × image detail, at current prices; relaxes detail, then style, then
  effort (output rescaled by `EFFORT_SCALE`). Exact for re-runs; ~0.75–1.9× for an unmeasured effort. A
  model with no logs uses a-priori constants and can be off >5× (output tokens at `minimal` vary ~100×
  across models): pilot it first.

## Results
- **Layout**: `data/run_logs/<root>/<model>@<effort>/` and `data/run_results/<root>/<model>@<effort>/`.
  `<model>` = API name with `:` for `/` and OpenRouter's `:free` suffix dropped (also in the export's
  `Model`; pricing stays keyed by the API id, e.g. `openrouter/meta/muse-ember-1.1:free`). `model_dir`:
  `openrouter/google/gemini-3.8-flash`, `minimal` → `google:gemini-3.8-flash@minimal`.
- **Reasoning sweeps**: `run --phase full --reasoning high --log-dir reasoning`.
- `run --phase full` files only its own logs (concurrent runs into one root are safe); otherwise
  `export --organize data/run_logs/<dir> --into data/run_logs/<root>`. Re-export one setting by pointing
  `export` at its log folder.
- `load_results` reads all folders of a root; a list of roots is concatenated.
- **Export columns**: `Plot Kind, Orientation, Error Bars, Raw Points, Design, Axis, Style, Image Detail`.
- **Time** (`samples.parquet`): `latency_s` (sum of model-call working time = API round-trip) is the
  primary metric. Also `working_time_s`, `total_time_s` (wall clock incl. queueing under
  `max_connections`; NOT comparable across runs), `output_tps`, `retries`, `cache_hit` (exclude hits).
  Latency depends on provider routing/load and time of day; for a fair comparison run models
  interleaved in the same session with a fixed `--max-connections`.
