# Releases

## 0.1.0 (unreleased)

First version of the benchmark.

- 129-task full factorial (bar, mean, line, point, box, violin × orientation × error bars × raw points × grouping structure (one-factor / two-factor) × linear/log axis, plus pie).
- One prompt, `v1_unified`, with explicit statistic definitions and an exact CSV header.
- Scoring by % relative error and % screen error; success classification at |% screen error| < 1 %.
- Benchmark design: 25 figures × 1 epoch per task at `minimal` reasoning effort and high image detail (3,225 calls per model).
- Runner with per-setting cost estimates, per-model concurrency, and one result folder per model setting (`<model>@<effort>`).
- Figure-style ablations (dpi, size, markers, palette, sorting, group counts).
- Export to parquet, power analysis, and meta-analysis notebooks.
- Real-figure benchmark on figures from published papers, with a benchmark-set rule, the 5 % rule and a 40-figure human panel.

## Development history

The tuning phases P0–P4 that led to the current design, with their budget ledger and findings, are recorded in {doc}`dev-history`.

```{toctree}
:hidden:

dev-history
```
