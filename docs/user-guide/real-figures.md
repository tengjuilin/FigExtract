# Real-figure benchmark

FigExtract also benchmarks models on **real figures** from published papers, with ground truth computed from each paper's source data. This page is the reference for its rules: which figures enter, how values are scored, and how to run it. These rules are user decisions (2026-12-15); change them only on purpose.

The real-figure benchmark is separate from the synthetic one: its own modules (`real_import`, `real_tasks`, `real_select`, `real_run`, `real_export`, `real_human_panel`), log root `data/run_logs/real/` and result root `data/run_results/real/`. Prompt (`v1_unified`), parser and per-value metrics are the synthetic benchmark's.

## Data

The data are gitignored and live under `data/figures_real/<doi folder>/`. Per paper: `article.pdf` and source data (inputs, never edited), and `output/` with the extraction deliverables (`<doi>-stats.xlsx`, `<doi>-plots.zip`) and the imported files:

| File | Content |
| --- | --- |
| `figures.csv` | one row per figure: `File`, `Experiment` (canonical task name), factor columns, `Axis Min` / `Axis Max`, `Error Bar Type` / `Level` / `Symmetric`, `DOI`, `Panel`, `Notes`, ... |
| `skipped.csv` | panels not extracted, with the reason |
| `figures/<stem>.png` | one plot per PNG, 450 DPI |
| `truth/<stem>.csv` | ground truth, columns = the Experiment's `TaskSpec.columns` |

A figure is identified by its PNG stem (`Figure`), which contains the DOI and panel. Per-paper extraction notes, and the workflow to add a paper, are in `data/figures_real/CLAUDE.md`.

### Truth conventions

- Arithmetic mean, sample SD (n − 1) and linear-interpolation quartiles, computed from source data, never read off the image (exceptions stated in `Notes`).
- Error bars: the prompt asks for SD, so the truth `SD` is the drawn upper end of the error bar minus `Mean`, whatever the bar is. `Error Bar Type` (SD, SEM, CI, ...) records what it really is. Analyse by type; never convert to SD.
- |% screen error| uses each figure's own `Axis Min` / `Axis Max` (log10 decades on log axes).
- Dropping a figure (user decision): remove it from the workbook and ZIP, log it in `skipped` with the reason, keep the originals in `output/delivered/`, then re-import with `--force`.

## Benchmark set: which figures are run

`figextract.real_select` chooses the set, per `Experiment`:

1. **At most 30 figures**: use all of them.
2. **More than 30 figures**: group the figures into colour-style groups and use only the **first figure of each group**.

Style groups:

- Two figures can be in one group only if they come from the **same paper**, the **same Experiment** and the **same `Error Bar Type`**.
- Within that, they are in one group when the cosine similarity of their colour histograms is **≥ 0.95** (strict). Groups are the connected components of this graph.
- Colour histogram: the PNG shrunk to at most 400 px, chromatic pixels only (max − min channel > 40 and max channel > 40, so white, grey and black are ignored), 6 bins per RGB channel (216 bins), normalised. Figures with no chromatic pixel count as one palette.
- "First" is the first in natural order of the PNG stem: `fig2` before `fig10`, main figures before Extended Data.

Rationale: papers reuse one plot style across many panels, so the large Experiments are dominated by near-identical figures. Keeping one per style makes the figures closer to independent; the small Experiments keep everything because they have few figures to spare.

The set is recomputed on every `real_run` and `real_export`, so it follows new imports: a new paper can push an Experiment over 30 or change which figure is first in a group. `python -m figextract.real_select` writes `data/figures_real/selection.csv` (style group, `Selected`, `Reason` per figure) and prints the counts.

## Scoring rules for analyses

Every headline number and breakdown of the real benchmark uses these rules.

**Order matching is the primary score.** `values_matched.parquet` pairs answer rows with truth rows by label where label matching finds every group, else by position when the row counts agree (`Match` = `label` | `order` | `label (partial)`). Strict label matching (`values_long.parquet`) is kept for reference only. Reason: some truth labels are composed by the extractor (e.g. `-/+` condition matrices under the axis) and are not printed in the figure.

**The 5 % rule.** Leave out:

1. SD values whose drawn upper arm is shorter than 5 % of the value axis;
2. values less than 5 % of the axis above its bottom (for SD values, their Mean);
3. truth = 0 (relative error is undefined; normally already caught by 1 or 2).

Failures (no answer paired with a truth value) stay in and count as misses (`Failure` = True). Lengths and positions are fractions of the drawn axis, in log10 decades on log axes. The rule is `real_export.add_rule5`, which sets `Rule5 Keep`. Apply the same function to synthetic values when comparing (axis 0–100, or 1e-2–1e2 on log axes; `key` with `Image ID`). Unfiltered numbers may be shown alongside, labelled as such.

**Only the benchmark set.** Filter on `Selected` (from `real_select`); older logs or `--all-figures` runs also hold figures outside the set.

In pandas, the headline values are:

```python
v = pd.read_parquet("data/run_results/real/<model>@<effort>/values_matched.parquet")
v = v[v["Selected"] & v["Rule5 Keep"]]
screen_acc = (v["Percent Screen Error"].abs() < 1).mean()   # NaN (missing) counts as a miss
relative_acc = (v["Percent Error"].abs() < 1).mean()
```

`summary.txt` in each result folder opens with a **BENCHMARK SET** section computed this way.

## Running

```bash
uv run python -m figextract.real_select                                    # show and save the benchmark set
uv run python -m figextract.real_run --models openrouter/<vendor>/<model>  # dry run: figures and cost estimate
uv run python -m figextract.real_run --models openrouter/<vendor>/<model> --yes
uv run python -m figextract.real_export                                    # data/run_logs/real -> data/run_results/real
```

- Always dry-run first. The estimate uses the model's real-figure logs if it has any, else its synthetic logs × 2 (off by 0.5–1.3× in practice).
- `--max-usd` (default 10) refuses a run whose estimate is higher; raise it on purpose for an expensive model.
- `--reasoning` (default `minimal`), `--image-detail` (default `high`) and `--max-connections` (default 10) work as in the synthetic runner. `--cost-limit` caps each figure's cost (default $1.00, higher than the `configs/models.yaml` per-sample limit, which cut off long answers).
- `--limit N` runs the first N figures per Experiment (pilot); `--experiments` restricts to some Experiments; `--all-figures` runs every imported figure instead of the benchmark set.
- **Interrupted runs.** OpenRouter can refuse requests with error 402 `in_flight_budget_exhausted` when the credit held for in-flight requests exceeds the balance (29 tasks × many connections × large `max_tokens`). Finish the run with
  `real_run --models M --only-missing --max-connections 2 --yes`: it skips figures this model setting already answered without error, so it also finishes cost-limited runs. The export keeps the newest answer per figure, so the new answers replace the failed ones.

Logs go to `data/run_logs/real/<model>@<effort>/` and results to `data/run_results/real/<model>@<effort>/`: `values_matched.parquet` (primary), `values_long.parquet` (strict, reference), `samples.parquet` (one row per figure: parsed, tokens, cost, latency, answer) and `summary.txt`. All three parquet files carry `Selected`; `values_matched` carries `Rule5 Keep` and `Failure`. A figure with no score or no parsed answer counts every truth value as a miss (`Match` = `none`).

## Human panel

One human rater extracted 40 benchmark figures with a plot digitizer, for a paired comparison with the models.

```bash
uv run python -m figextract.real_human_panel   # panel.csv, templates/ and figures/ in data/figures_real/human/
```

- Candidates are benchmark-set figures with at most 60 truth values and at least 4 kept by the 5 % rule.
- Figures are drawn at random (fixed seed) from seven plot-family strata, spread over papers, and never selected on model error.
- Re-running the command replaces `templates/` and `figures/`.
- The extraction is processed and scored like the models' answers in `data/run_human_real/`.
- Compare the human and the models only on the panel figures: the panel excludes long time courses, so it is not a sample of the whole benchmark set.

The notebook `12_real_figures` reports all figures (models only) and the human panel (models and human), each with all values and under the 5 % rule.
