# Add a model

Add an OpenRouter model to the benchmark. Output-token use at `minimal` reasoning varies about 100× across models, so pilot a new model before the full run.

## 1. Pilot it on every task

Pass the model ID on the command line. Models not in `configs/models.yaml` run at `minimal` reasoning effort, and their prices are fetched from OpenRouter automatically.

```bash
uv run python -m figextract.run --tasks all --n-figures 1 --models openrouter/<provider>/<model>
```

The first estimate is `a-priori` and prints a warning. If it looks acceptable, add `--yes`. The pilot makes 129 calls (one figure per task).

## 2. Check the pilot

```bash
uv run python -m figextract.export data/run_logs/adhoc --out data/run_results/adhoc --per-model --model <model>
```

In `samples.parquet`, check that `parsed` is 1 and `coverage` is 1 for nearly every row, and look at `output_tokens`. If answers are not parsed, inspect them with `uv run inspect view --log-dir data/run_logs/adhoc` before going further: the fix may be in the parser, and re-scoring is free (`uv run python -m figextract.rescore data/run_logs/adhoc`).

If OpenRouter rejects the reasoning setting, try another effort with `--reasoning low`.

## 3. Run the full benchmark

Now the estimate is `[measured]` from the pilot:

```bash
uv run python -m figextract.run --phase full --models openrouter/<provider>/<model>
uv run python -m figextract.run --phase full --models openrouter/<provider>/<model> --yes
uv run python -m figextract.export data/run_logs/full/<provider>:<model>@minimal --out data/run_results/full --per-model
```

`--phase full` is not limited by the spend cap, so read the estimate before adding `--yes`. To make the model part of the default set, add it to `configs/models.yaml`:

```yaml
models:
  - id: openrouter/<provider>/<model>
    reasoning_effort: minimal
```

The meta-analysis notebooks pick up every folder under `data/run_results/full/`. For plots that use model metadata (open weights, release date), refresh `configs/model_meta.yaml` from OpenRouter:

```bash
uv run python -m figextract.budget meta
```
