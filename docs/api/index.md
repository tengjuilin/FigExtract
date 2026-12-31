# API Reference

Generated from the docstrings in `src/figextract/`. Modules in pipeline order:

| Stage | Module | Contents |
| --- | --- | --- |
| Layout | {mod}`figextract.paths` | project directories (`data/figures_synthetic/`, `data/run_logs/`, `data/run_results/`) |
| Tasks | {mod}`figextract.specs` | `TaskSpec` and the 129-task registry |
| Figures | {mod}`figextract.data_gen` | seeded data and ground truth |
| | {mod}`figextract.plotting` | figure renderers |
| | {mod}`figextract.style` | figure-style ablation presets |
| | {mod}`figextract.generate` | CLI: render figures and truth into `data/figures_synthetic/` |
| Prompting | {mod}`figextract.prompts` | prompt templates |
| | {mod}`figextract.tasks` | the Inspect `@task figextract` |
| Scoring | {mod}`figextract.parsing` | model answer → DataFrame |
| | {mod}`figextract.scoring` | per-value errors, metrics, epoch reducer |
| | {mod}`figextract.classify` | success → accuracy, precision, recall, F1 |
| Running | {mod}`figextract.budget` | pricing, spend ledger, cost estimates |
| | {mod}`figextract.run` | CLI: benchmark runner |
| | {mod}`figextract.rescore` | CLI: re-score logs without model calls |
| Results | {mod}`figextract.export` | CLI: logs → parquet |
| | {mod}`figextract.power` | CLI: figures (N) and epochs (E) from variance components |
| Real figures | {mod}`figextract.real_import` | CLI: workbook and plots → figures and truth |
|  | {mod}`figextract.real_tasks` | the Inspect task and order matching |
|  | {mod}`figextract.real_select` | CLI: which figures are in the benchmark set |
|  | {mod}`figextract.real_run` | CLI: real-figure runner |
|  | {mod}`figextract.real_export` | CLI: logs → parquet, 5 % rule |
|  | {mod}`figextract.real_human_panel` | CLI: figures for the human extraction |

```{toctree}
:hidden:

paths
specs
data_gen
plotting
style
generate
prompts
tasks
parsing
scoring
classify
budget
run
rescore
export
power
real_import
real_tasks
real_select
real_run
real_export
real_human_panel
```
