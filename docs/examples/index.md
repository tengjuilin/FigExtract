# Examples

## Figures

One figure (index 0) of a few tasks. Task names read `{kind}plot_{orientation}[_error][_point][_complex][_log]`; see {doc}`../user-guide/design` for the full factorial.

| Task | Figure | Values asked for |
| --- | --- | --- |
| `barplot_vertical_error` | ![](../_static/examples/barplot_vertical_error.png) | Mean, SD |
| `meanplot_vertical_error_point` | ![](../_static/examples/meanplot_vertical_error_point.png) | Mean, SD |
| `lineplot_vertical_error_complex` | ![](../_static/examples/lineplot_vertical_error_complex.png) | Mean, SD per group × hue |
| `pointplot_horizontal_error_log` | ![](../_static/examples/pointplot_horizontal_error_log.png) | Mean, SD on a log axis |
| `boxplot_vertical_error` | ![](../_static/examples/boxplot_vertical_error.png) | Median, Q1, Q3 |
| `violinplot_vertical_error_point_log` | ![](../_static/examples/violinplot_vertical_error_point_log.png) | Median, Q1, Q3 on a log axis |
| `pie` | ![](../_static/examples/pie.png) | percentage per slice |

Generate any task's figures with `uv run python -m figextract.generate <task>`; they appear in `data/figures_synthetic/<task>/figures/`.

## Prompt, answer and scores

The prompt for `boxplot_vertical_error` (from {func}`figextract.prompts.build_prompt`):

```text
You are a very careful data annotator and experienced in data extraction from journal article figures. Carefully extract the following statistics for every group in the figure:
- Median: the median of the group
- Q1: the first quartile (25th percentile) of the group
- Q3: the third quartile (75th percentile) of the group

Export the values as CSV with exactly this header row:
Group,Median,Q1,Q3
Use one row per group ("Group"), with group labels exactly as shown in the figure. Numeric cells must contain plain numbers only. Report values in the data units shown on the axis (for a log axis, report the actual value, not its logarithm). The accuracy of data extraction matters. Do not output any explanation. Only output the CSV text content without any extra wrapper.
```

Claude Sonnet 5.5 (`minimal` reasoning) answered for figure 0 (first four of ten groups):

```text
Group,Median,Q1,Q3
A,76.2,70.8,83.1
B,33.3,27.2,48.5
C,74.9,61.5,79.4
D,23.1,14.9,32.3
```

Each value is scored against the truth in `data/figures_synthetic/boxplot_vertical_error/truth/0.csv`. The axis spans 0–100, so % screen error = error / 100:

| Group | Stat | Truth | Answer | % relative error | % screen error | Success (screen < 1 %) |
| --- | --- | --- | --- | --- | --- | --- |
| A | Median | 76.287 | 76.2 | −0.114 | −0.087 | yes |
| A | Q1 | 70.659 | 70.8 | 0.199 | 0.141 | yes |
| A | Q3 | 82.993 | 83.1 | 0.129 | 0.107 | yes |
| B | Median | 33.175 | 33.3 | 0.378 | 0.125 | yes |
| B | Q1 | 27.189 | 27.2 | 0.041 | 0.011 | yes |
| B | Q3 | 48.518 | 48.5 | −0.037 | −0.018 | yes |

On a log axis the screen error is measured in log10 decades: a prediction of 1e4 against a truth of 2e4 on an axis from 1e3 to 1e5 has % screen error (log10 1e4 − log10 2e4) / 2 decades = −15 %.

## Reading results with pandas

Load all model settings of the benchmark into one table:

```python
from pathlib import Path
import pandas as pd

values = pd.concat(pd.read_parquet(p) for p in Path("data/run_results/full").glob("*/values_long.parquet"))
samples = pd.concat(pd.read_parquet(p) for p in Path("data/run_results/full").glob("*/samples.parquet"))
```

Success rate (|% screen error| < 1 %) per model, over reported values:

```python
values["success"] = values["Percent Absolute Screen Error"] < 1
values.groupby("Model")["success"].mean().sort_values(ascending=False)
```

This ignores missing values; {mod}`figextract.classify` also counts them (as false negatives) for accuracy, precision, recall and F1.

Median error by plot kind and axis:

```python
values.pivot_table(index="Plot Kind", columns="Axis", values="Percent Absolute Screen Error", aggfunc="median")
```

Cost and latency per figure for each model:

```python
s = samples[~samples["cache_hit"]]
s.groupby("Model")[["cost", "latency_s", "output_tokens"]].median()
```

Rows where the answer could not be parsed:

```python
samples.loc[samples["parsed"] == 0, ["Model", "Experiment", "Image ID", "answer"]]
```
