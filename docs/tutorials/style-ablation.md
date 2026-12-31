# Figure-style ablation

Test whether a change in figure appearance changes accuracy. Styled figures use the same seeds as the benchmark figures, so each styled figure is paired with its baseline figure.

## 1. Pick a style

| Preset | Changes |
| --- | --- |
| `dpi_50`, `dpi_75`, `dpi_300` | resolution |
| `size_0.5x`, `size_1.5x`, `size_2x` | figure size |
| `marker_small`, `marker_large`, `marker_square`, `marker_triangle`, `marker_cross` | raw-point markers |
| `palette_colorblind`, `palette_dark`, `palette_gray`, `palette_pastel` | colors |
| `sorted_asc`, `sorted_desc` | groups relabeled so means are monotone along A, B, C, … |
| `groups_5`, `groups_15`, `groups_20`, `hue_2` | number of groups or hue levels |

`baseline` is the benchmark figure. Presets are defined in `STYLES` in {mod}`figextract.style`.

## 2. Generate the styled figures

```bash
uv run python -m figextract.generate --all --style dpi_75
```

Styled data go to `data/figures_synthetic/_styles/dpi_75/<task>/`.

## 3. Run the same tasks with and without the style

Keep everything else (model, tasks, figures, image detail) the same. Use a separate log folder so the runs stay apart from the benchmark:

```bash
uv run python -m figextract.run --tasks boxplot_vertical_error violinplot_vertical_error --style dpi_75 --models openrouter/google/gemini-3.8-flash --log-dir style_dpi_75
```

Check the estimate, then add `--yes`. If the baseline for these tasks is not in `data/run_logs/full/`, run it the same way without `--style`.

## 4. Compare

```bash
uv run python -m figextract.export data/run_logs/style_dpi_75 --out data/run_results/style_dpi_75 --per-model
```

```python
import pandas as pd

key = ["Experiment", "Image ID", "Group X", "Group Hue", "Stat"]
m = "google:gemini-3.8-flash@minimal"
base = pd.read_parquet(f"data/run_results/full/{m}/values_long.parquet")
styled = pd.read_parquet(f"data/run_results/style_dpi_75/{m}/values_long.parquet")
paired = base.merge(styled, on=key, suffixes=("_base", "_styled"))
col = "log Percent Absolute Screen Error"
(paired[f"{col}_styled"] - paired[f"{col}_base"]).groupby(paired["Experiment"]).mean()
```

A positive difference means the style made errors larger. The `Style` column records which style each row came from.
