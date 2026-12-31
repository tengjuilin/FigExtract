# Meta-analysis notebooks

Cross-task analysis, split by topic for render speed. `run.py` executes them headless and exports
`html/<name>.html` (gitignored; the .ipynb stay output-free). For one task, use
`notebooks/data-analysis.ipynb` (set `TASK`).

## Conventions
- Each notebook sets `RESULTS`/`PROMPT`/`EXPERIMENTS` and calls `mc.load(...)` from the shared
  `meta_common.py`, then explicitly imports the helpers and data-dependent names it uses (after `load`,
  which sets them) so IDEs resolve every name.
- `RESULTS` defaults to `data/run_results/full`; a list of roots is concatenated.
- Show factor names and levels through `mc.factor_name` / `mc.level_name` (`Design` simple / complex →
  "Grouping structure" One-factor / Two-factor; display only).
- **Human**: 01–04, 07 and `figures_*` then call `mc.add_human()`: the extraction from `00_human` as Model
  Settings "Human", ranked with the models; `mc.load_results` then appends it to values_long/samples.
  Excluded from cost/tokens, metadata and reasoning (05, 06, 09).
- `drop_successes` in `meta_common` gives the failure-only boxplots.

## Notebooks
Names describe 00–03 and 05–07. The others:
- **04_decimals**: `04a` = rounding, precision and tick snapping with screen-resolution nulls; supersedes
  the raw-decimals view of `04`.
- **08_human_comparison**: each model vs the human, value by value on the human's figures, never pooled over
  models. LLM win rate (smaller |% screen error|; ties ½, model-missing = LLM loss) per model, model ×
  stat and model × design-factor heatmaps (factor contrasts, axis × stat), median fold human/model
  error. Pie only in the plot-kind panel.
- **09_reasoning**: effort sweep, reads `[data/run_results/full, data/run_results/reasoning]`; every model
  with >1 effort, paired vs its lowest effort.
- **10_mistake_analysis**: extreme mistakes of the top-ranked model (`MODEL = None` → best median |% screen
  error|; failures = |% screen error| ≥ 1 %). Figures re-drawn with `plotting.draw` (same pixels as the
  benchmark PNGs), truth (green) / model (red) overlaid in data coordinates. Galleries: worst single
  values, worst figures (mean error over all values), one example per rule-based category (SD as bar
  endpoint / full bar, other stat of the group, neighbouring group, decade slip, linear reading of log
  axis, unexplained; candidate within 0.5 % screen error), with a chance baseline (same errors moved to
  image ID + 1).
- **11_statistics**: per-model summary tables (relative and screen criterion, human included, blank where not
  applicable): accuracy % for all / central / spread (SD, Q1, Q3) values, error min / Q1 / median / Q3 /
  max, total cost, median input and output tokens and median `latency_s` per figure.
- **12_real_figures**: real-figure benchmark (`data/run_results/real` values_matched, `Selected`, + human
  panel `data/run_human_real`). Figures 2–4 of `figures_*` (screen and relative) and `11`-style tables,
  each in 4 versions = scope (all 674 figures, models only: no human, user decision / human panel: models
  + human on the human's 40) × filter (all values / 5 % rule). Blank-truth rows dropped, truth = 0 left
  out of relative metrics, missing = miss. Figures shown inline only, no PDF export.

## Paper figures
`figures_screen_error` / `figures_relative_error` = multi-panel figures under each metric (accuracy
criteria: `ACC_CRITERIA`). PDFs go to `pdf/` (gitignored), named by manuscript figure number + metric suffix.
Figure 1 is reserved for an overview.

| Content | Relative | Screen |
| --- | --- | --- |
| Error / accuracy per model | 2 | S1 |
| Parity | 3 | none |
| Cost | 4 | S4 |
| Reasoning | 5 | S5 |
| Design factors | 6 | S8 |
| Accuracy vs error | S2 | S3 |
| Plot type | S6 | S7 |
| Annotated decimals, selected models | none | S10 |
| Annotated decimals, all models (from `04_decimals`) | none | S11–S14 |

Factor contrasts, relative vs screen (`_rel_vs_screen`): S9.
