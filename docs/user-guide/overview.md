# Overview

FigExtract measures how accurately an LLM reads numbers off a scientific figure. Each step of the pipeline:

1. **Figures**: seeded synthetic data are rendered with matplotlib/seaborn, so figures and ground truth are fully deterministic. The task set is a 129-task full factorial: plot kind (bar, mean, line, point, box, violin) × orientation × error bars × raw points × grouping structure (one-factor: 10 groups / two-factor: hue groups) × axis (linear / log), plus a pie chart.
2. **Prompt**: one unified template (`v1_unified`) with explicit statistic definitions and an exact CSV output header. The parser reads the model's CSV reply.
3. **Scoring**: per value, % relative error (error / truth) and % screen error (error / axis span; log axes use log10 decades). Success is |% screen error| < 1 %, summarized as accuracy (screen accuracy), precision, recall and F1.
4. **Benchmark design**: 25 figures × 1 epoch per task at `minimal` reasoning effort and high image detail (3,225 calls per model).
5. **Analysis**: results are exported to parquet and analyzed in the notebooks under `notebooks/`.

A separate {doc}`real-figures` benchmark runs the same prompt, parser and metrics on figures from published papers.

## Repository layout

| Path | Contents |
| --- | --- |
| `src/figextract/` | task registry, data generation, plotting, prompts, parsing, scoring, runner, export, power analysis, real-figure benchmark |
| `configs/` | models, pricing, model metadata |
| `notebooks/` | single-task and meta-analysis notebooks |
| `docs/` | this documentation |
| `data/` (`figures_synthetic/`, `figures_real/`, `run_human_synthetic/`, `run_logs/`, `run_results/`) | generated, gitignored |
