# figextract — agent memory & design decisions

Benchmark of LLM extraction of numerical values (mean, SD, median, Q1, Q3, pie %) from synthetic
scientific figures, built on Inspect (https://inspect.aisi.org.uk/) with models via OpenRouter.

## Ground rules
- Python only; `uv` for packages (`uv sync`, `uv run ...`). Python 3.12.
- **Never commit or print the API key.** `OPENROUTER_API_KEY` lives in `.env` (gitignored); `.env.example` is the template.
- **Spend cap: $20 total for dev/tuning** (not the real benchmark). Always dry-run first
  (`python -m figextract.run ...` without `--yes`), check `python -m figextract.budget status`.
  The user should also set a $20 credit limit on the OpenRouter key (only hard guarantee).
- `archive/` (gitignored) holds the original per-task notebooks — read-only reference.
- `data/`, `logs/`, `results/` are generated and gitignored. Figures are deterministic from seeds.
- Re-scoring after parser/scorer changes is free: `python -m figextract.rescore logs/<phase>`. Never re-run models for that.
- Delegate mechanical/porting work to Sonnet subagents; keep design/scoring decisions here.

## Layout
`src/figextract/`: `specs.py` (TaskSpec registry, 129-task factorial + archive aliases) · `data_gen.py` (seeded data + truth) ·
`plotting.py` (renderers) · `generate.py` (CLI, contact sheet) · `prompts.py` · `parsing.py` ·
`scoring.py` (scorer, metrics, epoch reducer) · `tasks.py` (Inspect `@task figextract`) ·
`budget.py` (pricing, ledger) · `run.py` (budget-guarded runner, phases p0–p3) · `rescore.py` ·
`export.py` (logs → parquet) · `power.py` (variance components → N/E). `notebooks/`: `data-analysis.ipynb`
(set `TASK`), `meta-analysis.ipynb`. `configs/models.yaml` (dev models, cap), `configs/pricing.yaml` (generated).

## Environment setup
`uv venv` alone creates an EMPTY venv — always run `uv sync` afterwards (or just `uv run ...`, which syncs).
Notebooks use the Jupyter kernel `figextract` ("figextract (uv)", pinned in notebook metadata), which runs
`.venv/bin/python3`. (Re)register it after recreating the venv:
`uv sync && uv run python -m ipykernel install --user --name figextract --display-name "figextract (uv)"`.
If `import figextract` fails in the kernel, macOS may have hidden the editable `.pth`
(`ls -lO .venv/lib/python3.12/site-packages/*.pth`); fix with `uv sync --reinstall-package figextract`.

## Workflow
```bash
uv run python -m figextract.generate --all --contact-sheet     # figures + truth (data/)
uv run pytest                                                  # incl. mockllm end-to-end ($0)
uv run python -m figextract.run --phase p0                     # estimate; add --yes to run
uv run python -m figextract.export logs/p0                     # -> results/*.parquet
uv run python -m figextract.power                              # N/E recommendation
uv run inspect view --log-dir logs                             # browse transcripts
```

## Design decisions
- **Tasks** = full factorial (129 = 128 + pie), named `{kind}plot_{orientation}[_error][_point][_complex][_log]`:
  kind {bar, mean, line, point, box, violin} × orientation {vertical, horizontal} × error bars × raw points
  (swarm) × design {simple = 10 groups, complex = 3×3 hue (5×3 for pointplot)} × axis {linear, log}.
  Excluded: mean/box/violin without error (bars/whiskers/quartiles are intrinsic), pointplot with raw points
  (convention). Counts: bar 32, line 32, mean/point/box/violin 16 each. Archive IDs (`01_…`, `101_…`) resolve
  via `ARCHIVE_ALIASES` (`get_spec`, `task_dir`, export → canonical name); old logs keep working. Archive
  37/38 map to `pointplot_*_error_complex` (they never drew points). Simple design with neither error nor
  points uses one value per group (archive 01/21/101); anything showing replicates uses 20 replicates.
  Export carries the factor columns (`Plot Kind, Orientation, Error Bars, Raw Points, Design, Axis`).
  Lineplots are drawn manually (ax.errorbar, dodged to match swarmplot). `y_…_rot` is TODO (undefined).
- **Log axes** (1e-2..1e2, 4 decades): truth is the ARITHMETIC mean ± SD (user decision). The renderer sets the
  log scale AFTER the aggregate plot — seaborn aggregates in log space (geometric mean) if the axis is already
  log, e.g. `log_scale=True`. Swarm is drawn after the scale. Replicate data are lognormal per group (median
  loguniform 0.2–20, log-SD U(0.2,0.5)) so all points are on-axis and Mean − SD > 0 (tested, 30 figs).
  Violins on log: `cut=0, density_norm="width"`. Prompt SD definition is log-specific (bars look asymmetric).
  SD screen error on log = log10 error of the upper bar end (true Mean + SD) / 4 decades; % error stays on SD.
- **Seeds**: simple designs `seed=img_idx`; replicate/complex `img_idx*100+6` (archive). Figures 0–19 match
  archive data; same seed across plot types → paired comparisons across chart types.
- **Truth**: sample stats (mean, SD ddof=1, linear quartiles) = what seaborn/matplotlib draws.
- **Metrics** per value: % error = err/truth; % screen error = err/axis span (linear 0–100; pie 100 pp;
  **log axes in log10 decades** — the archive used 100 for log, which was wrong). Missing groups → `coverage`;
  parse failure → `parsed`=0 and NaN errors (nan-aware metrics/reducer).
- **Prompt**: `v1_unified` (default) — one template, explicit stat definitions ("SD = half-length of the
  error bar, not the endpoint"), exact CSV header. `v0_archive` kept for continuity. P1 showed no accuracy
  difference (Δ mean ln screen err ≤ 0.05), so v1 is kept for its consistent schema.
- **Parser** anchors on the last line that looks like the expected header (models — esp. Sonnet with
  v1 — sometimes reason in comma-laden prose before the CSV). Endpoint columns used only if explicitly named.
- **Benchmark design (current)**: N=25 figures × E=1 epoch per task, reasoning `minimal` (3,225 calls/model).
  Supersedes the earlier N=30×E=2 choice from the P2 power analysis below (kept as history). E=1 means run-to-run
  variability is NOT measurable in the main benchmark; it is quantified by the top-model sensitivity study
  (3 epochs). Sensitivity analyses (prompt, reasoning curve, epochs, figure appearance, resolution) run on top
  models only and are planned, not implemented.
- (superseded) Sample size: default N=30 figures × E=2 epochs (= archive's 60 calls/model/task). Repeat calls are
  highly correlated, so figures buy more precision than epochs; E≥2 keeps run-to-run variability measurable.
  `power.py` re-derives this from pilot data (see findings).
- **Time to result**: exported per sample in `samples.parquet` — `latency_s` (sum of model-call
  working time = API round-trip; primary time metric), `working_time_s`, `total_time_s` (wall clock incl.
  queueing under `max_connections`; NOT comparable across runs), `output_tps`, `retries`, `cache_hit`
  (exclude hits). Latency depends on OpenRouter provider routing/load and time of day — for a fair timing
  comparison run models interleaved in the same session with a fixed `--max-connections`.
- **Concurrency**: `run.py` submits every (model × task × prompt) as ONE `inspect_eval` call (`build_tasks`,
  `task_with(model=…)`): models run in parallel, each with its own pool of `--max-connections` (default 10,
  per model), and `--max-tasks` defaults to all tasks (the old sequential-per-model loop with max_tasks=4
  left most connections idle on small tasks like P4). Reasoning effort sits on the model's GenerateConfig,
  so logs still record it in `model_generate_config`. Budget is guarded pre-flight and by per-sample
  `cost_limit`; there is no longer a stop between models.
- **Reasoning**: OpenRouter rejects `reasoning_effort=none` for gpt-6.1-sol and claude-sonnet-5.5
  ("Reasoning is mandatory"); `minimal` is the lowest setting for all three dev models.
- **GPT image tokens**: gpt-6.1-sol reports ~550 input tokens/call vs ~1050–1250 for others (detail=auto
  likely downsamples) — candidate ablation `detail="high"`.

- **Max tokens = 2^16 (65536)** (`DEFAULT_MAX_TOKENS` in tasks.py): reasoning models can burn thousands of tokens
  before the CSV; billing is per token used and `cost_limit` still caps each sample.
- **Image detail = high** (`image_detail` task arg / `--image-detail`, default `high` for all models): GPT's `auto`
  billed ~half the image tokens of other models. Logged as `Image Detail` in the export (old logs: `auto`).
- **Figure-style ablations** (`style.py`, `FigureStyle`): dpi, fig_scale/figsize, marker_scale/marker, palette,
  sort_groups (asc/desc), n_groups, n_hue. `baseline` = benchmark figures (byte-identical to before). Presets in
  `STYLES` (dpi_*, size_*, marker_*, palette_*, sorted_*, groups_*, hue_2); styled data in `data/_styles/<style>/<task>/`
  (same seeds → paired with baseline). Use `generate --style X`, `run --style X --image-detail ...`; export has
  `Style`/`Image Detail` columns. Sorting relabels groups so means are monotone along A, B, C...

## Dev budget ledger (update after each phase)
| Phase | What | Est. | Actual cumulative |
|---|---|---|---|
| P0 | 28 tasks × 1 fig × 1 ep × 3 models | $0.53 | $0.33 (first gpt/sonnet attempt failed at $0: reasoning none) |
| P1 | 6 tasks × 5 figs × 2 prompts × 3 models | $0.66 | $1.11 |
| P2 | 4 tasks × 30 figs × 3 ep × 3 models | $3.96 | $5.68 |
| P3 | 2 tasks × 10 figs × medium reasoning | $1.84 | $6.17 |
| P4 | factorial smoke: 129 tasks × 1 fig × 1 ep × 3 models | $1.55 | $8.12 (+ $0.08 flash retry of 4 truncated → $8.21) |

Measured cost/call (minimal reasoning, P2): flash ≈ $0.0038, sonnet-5.5 ≈ $0.0040, gpt-6.1-sol ≈ $0.0049.
Full benchmark projection with the factorial (129 tasks × 30 × 2 = 7,740 calls/model): ≈ $29 (flash),
$31 (sonnet), $38 (gpt) — run on a separate budget. N=20,E=2 (meets ±0.25 per task) cuts this by a third;
factor main effects pool many tasks, so per-task N can be lower than for the 28-task design.

## Findings log
- P0: all 3 models parse 100% on all 28 tasks; median |screen error| ≈ 0.03–0.2 % of axis.
  Weak spots: gemini-flash on violin quartiles (Q1 1.2 %), pie (0.6 %); sonnet on pie (0.4 %), box Q1 (0.2 %).
- P1: prompt v0_archive vs v1_unified — no accuracy difference; v1 parse failures for Sonnet were
  parser issues (prose before CSV), fixed and rescored → 100 % parse for all.
- P2 (variance pilot, results/p2/power_*.csv): for ln |% screen error|, figure-level variance is tiny
  (s2_fig ≈ 0–0.15), group-within-figure dominates (≈0.35–1.1), epoch variance is non-trivial
  (sonnet/gpt ≈ 0.13–0.64, flash ≈ 0.42–1.38 — flash is much less run-to-run consistent).
  90th-pct CI half-width on task mean: N=20,E=2 → 0.21; N=30,E=2 → 0.17; N=20,E=3 → 0.20; N=40,E=2 → 0.15.
  **Decision: keep N=30, E=2** (beats the archive's 20×3 at equal cost; paired MDE ≈ 0.34 ln ≈ 30–40 %
  relative). N=20,E=2 is the cheapest design meeting ±0.25. For detecting smaller effects (e.g. vertical vs
  horizontal, Δ≈0.2–0.3 ln) use N≥40 on the tasks being compared rather than more epochs.
  Model ranking (mean ln screen err, lower = better): gpt-6.1-sol ≈ −3.2 < sonnet-5.5 ≈ −2.8 < flash ≈ −2.2.
- P3: reasoning_effort=medium gives no accuracy gain over minimal (Δ within ±0.25 ln) at 1–3× cost;
  Sonnet reports 0 reasoning tokens even at medium via OpenRouter; flash used ~3.2k reasoning tokens
  and one answer truncated at max_tokens=4096 → runner now uses 16384 for efforts above minimal.

- P4 (factorial smoke, 129 tasks, results/p4/): 100 % parse for all 3 models; only gaps were 4 gemini-flash
  log box/violin answers truncated at max_tokens=4096 — flash spent ~3.9k reasoning tokens at "minimal"
  (retry with 16384 used up to 8.3k, full coverage; logs/p4_flash_retry) → runner then used 16384 (now 2^16, see above).
  Mean ln |screen error| (location stats): log axes are harder for every model (Δ ≈ +0.1 gpt, +0.6 sonnet,
  +0.6 flash ln; median |Median| err on log box/violin 0.17 % vs 0.08 % linear); raw points hurt (Δ ≈ +0.4–0.5);
  violin/box hardest kinds, mean/point easiest; orientation, error bars and design have small effects.
  Single-figure smoke → treat as direction only.
- Timing (P2, minimal reasoning, max_connections=10): median latency/figure sonnet-5.5 3.3 s (p90 5.4),
  flash 3.9 s (p90 16.6 — long tail), gpt-6.1-sol 9.1 s (p90 14.6). Wall time is 2–4× latency (queueing).
  Accuracy–time: gpt most accurate but slowest; sonnet fastest with mid accuracy.

## Open items
- Define `y_barplot_horizontal_error_point_complex_rot` (archive meta-analysis lists it; no code).
- Ablate GPT image `detail="high"` (it bills ~half the image tokens of other models).
- Human baseline import (archive has "human" results) — export format accepts Model="human".
