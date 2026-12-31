# Analysis

```bash
# Execute the meta-analysis notebooks headless and export HTML to html/ (optionally pass notebook numbers)
uv run python notebooks/meta_analysis/run.py [01 07 ...]
```

`notebooks/data-analysis.ipynb` analyzes a single task (set `TASK`). `notebooks/meta_analysis/` holds the cross-task notebooks: error boxplots and distributions, task and factor effects, decimals, time/cost/tokens, model metadata, success classification, human extraction and comparison, reasoning effort, extreme mistakes, summary statistics, the real-figure benchmark, and multi-panel paper figures.

The real-figure benchmark has its own export and tables; see {doc}`real-figures`.

## Exported tables

`figextract.export` writes one folder per model setting, `data/run_results/<root>/<model>@<effort>/`, for example `data/run_results/full/anthropic:claude-sonnet-5.5@minimal/`:

| File | One row per | Key columns |
| --- | --- | --- |
| `samples.parquet` | model call (figure) | factor columns, `parsed`, `coverage`, tokens, `cost`, `latency_s`, `answer` |
| `values_long.parquet` | extracted value | `Stat`, `Ground Truth`, `Annotated`, `Percent Error`, `Percent Screen Error` |
| `merge_res_df.parquet`, `final_res_df.parquet` | value, wide layout | per-stat columns, as used by the notebooks |

Factor columns shared by all tables: `Experiment` (task name), `Plot Kind`, `Orientation`, `Error Bars`, `Raw Points`, `Design` (grouping structure: `simple` = one-factor, `complex` = two-factor), `Axis`, `Model`, `Reasoning`, `Prompt`, `Style`, `Image Detail`, `Image ID`. See {doc}`../examples/index` for pandas recipes.

`latency_s` (the API round trip) is the time metric to compare; `total_time_s` includes queueing and is not comparable across runs. Exclude rows with `cache_hit` when comparing time or cost.
