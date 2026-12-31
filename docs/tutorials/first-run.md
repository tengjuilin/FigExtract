# Your first run

Run one model on one task with five figures, then look at the results. This calls a real model and costs about one cent.

## 1. Generate the figures

```bash
uv run python -m figextract.generate barplot_vertical_error
```

This writes 25 figures and their ground truth to `data/figures_synthetic/barplot_vertical_error/`:

| Path | Contents |
| --- | --- |
| `figures/<i>.png` | the figure shown to the model |
| `raw/<i>.csv` | the replicate data behind the figure |
| `truth/<i>.csv` | the true statistics (here `Group,Mean,SD`) |

Figures are deterministic: regenerating gives identical files. Use `--all` to generate every task, and `--contact-sheet` to also write overview images (`data/figures_synthetic/contact_sheet_*.png`).

## 2. Estimate the cost

Every run without `--yes` is a dry run that prints an estimate and calls no model:

```bash
uv run python -m figextract.run --tasks barplot_vertical_error --n-figures 5 --models openrouter/google/gemini-3.8-flash
```

```text
openrouter/google/gemini-3.8-flash            effort=minimal  calls=    5 est=$0.013  [measured]
estimate $0.013 + spent $0.000 = $0.013 (cap $20.00)
dry run; pass --yes to execute
```

`[measured]` means the estimate comes from earlier logs of the same setting; `a-priori` means there are none yet and the estimate can be off by more than 5×. Ad-hoc runs (`--tasks`) are refused when they would push the total spend in `data/run_logs/` past `budget_cap_usd` in `configs/models.yaml`.

## 3. Run

```bash
uv run python -m figextract.run --tasks barplot_vertical_error --n-figures 5 --models openrouter/google/gemini-3.8-flash --yes
```

Logs go to `data/run_logs/adhoc/`. Browse the transcripts (prompt, image, answer, scores):

```bash
uv run inspect view --log-dir data/run_logs/adhoc
```

## 4. Export and read the results

```bash
uv run python -m figextract.export data/run_logs/adhoc --out data/run_results/adhoc --per-model
```

```python
import pandas as pd

d = "data/run_results/adhoc/google:gemini-3.8-flash@minimal/"
values = pd.read_parquet(d + "values_long.parquet")
values.groupby("Stat")["Percent Absolute Screen Error"].median()
```

`Percent Screen Error` is the error as a percentage of the axis span; a value counts as a success when its absolute value is below 1. See {doc}`../examples/index` for more recipes.

## Next steps

- Run the full benchmark: {doc}`../user-guide/running`.
- Compare against other models with the meta-analysis notebooks: {doc}`../user-guide/analysis`.
