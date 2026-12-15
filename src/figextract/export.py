"""Export Inspect logs to tidy tables for the analysis notebooks.

Usage::

    uv run python -m figextract.export data/run_logs/full --out data/run_results/full --per-model  # benchmark layout
    uv run python -m figextract.export data/run_logs/adhoc --out data/run_results/adhoc              # one combined export
    uv run python -m figextract.export --organize data/run_logs/<dir> [--into data/run_logs/full]     # file logs per model setting

Benchmark layout (one folder per model setting = API name with ':' for '/' + '@' + reasoning effort, `model_dir`)::

  data/run_logs/full/<model>@<effort>/*.eval       e.g. data/run_logs/full/google:gemini-3.8-flash@minimal/
  data/run_results/full/<model>@<effort>/*.parquet read back (all folders concatenated) with load_results

Sensitivity studies use the same layout under their own root, e.g. data/run_logs/reasoning/, data/run_results/reasoning/.

Writes (per output folder)::

  values_long.parquet  one row per (model setting, task, image, epoch, group, stat)
  merge_res_df.parquet wide per (…, group) with archive column names (<Stat> Annotated, …)
  final_res_df.parquet merge_res_df averaged over epochs (archive `final_res_df`)
  samples.parquet      one row per (…, image, epoch): parsed, coverage, tokens, cost, timing, raw answer

Tokens: input_tokens = full prompt incl. provider-cached tokens (= input_tokens_uncached +
input_tokens_cache_read + input_tokens_cache_write); cost is as billed (cached tokens are cheaper).

Timing (seconds, per sample)::

  latency_s       sum of model-call working time = API round-trip incl. generation (primary time metric)
  working_time_s  sample working time (excludes waiting for a connection slot / rate-limit backoff)
  total_time_s    wall clock incl. queueing under concurrency (depends on max_connections; not comparable)
  output_tps      output tokens / latency_s

Cache hits (cache_hit=True) have no real latency and should be excluded from timing analysis.
"""

from __future__ import annotations

import argparse
import functools
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from inspect_ai.event import ModelEvent
from inspect_ai.log import list_eval_logs, read_eval_log

from .paths import LOGS_DIR, RESULTS_DIR
from .specs import get_spec

GROUP_COLS = ["Group X", "Group Hue"]


def _timing(sample, output_tokens) -> dict:
    calls = [e for e in sample.events or [] if isinstance(e, ModelEvent)]
    latency = sum(e.working_time or 0.0 for e in calls) if calls else None
    return {
        "latency_s": latency,
        "working_time_s": sample.working_time,
        "total_time_s": sample.total_time,
        "n_model_calls": len(calls),
        "retries": sum(e.retries or 0 for e in calls),
        "cache_hit": any(e.cache == "read" for e in calls),
        "output_tps": (output_tokens / latency) if latency and output_tokens else None,
    }


def _tokens(usage) -> dict:
    """Cache-aware token counts. Inspect's `input_tokens` excludes prompt tokens the provider cached
    (OpenAI via OpenRouter reports ~3 uncached + ~1027 `input_tokens_cache_write` per figure), so
    `input_tokens` here is the full prompt size = uncached + cache read + cache write (comparable across
    models); `cost` stays as billed."""
    if usage is None:
        return dict.fromkeys(["input_tokens", "input_tokens_uncached", "input_tokens_cache_read",
                              "input_tokens_cache_write", "output_tokens", "reasoning_tokens", "cost"])
    read, write = usage.input_tokens_cache_read or 0, usage.input_tokens_cache_write or 0
    return {
        "input_tokens": usage.input_tokens + read + write,
        "input_tokens_uncached": usage.input_tokens,
        "input_tokens_cache_read": read,
        "input_tokens_cache_write": write,
        "output_tokens": usage.output_tokens,  # includes reasoning_tokens
        "reasoning_tokens": usage.reasoning_tokens,
        "cost": usage.total_cost,
    }


@functools.cache
def _pricing() -> dict:
    from .budget import load_pricing

    return load_pricing()


def _cost(model: str, usage) -> float | None:
    """Logged cost, else priced from tokens with configs/pricing.yaml (runs whose model was not priced at run time)."""
    if usage is None:
        return None
    p = _pricing().get(model)
    if usage.total_cost is not None and not (p and p.get("reprice")):  # reprice: logged cost is promotional
        return usage.total_cost
    if p is None:
        return None
    if p.get("reprice"):
        from .budget import _token_cost

        return _token_cost(p, usage.input_tokens, usage.output_tokens,
                           usage.input_tokens_cache_read or 0, usage.input_tokens_cache_write or 0)
    cached = usage.input_tokens_cache_read or 0
    return ((usage.input_tokens - cached) * p["input"] + cached * p.get("input_cache_read", p["input"])
            + usage.output_tokens * p["output"]) / 1e6


def _log_rows(path) -> tuple[list[dict], list[dict]]:
    log = read_eval_log(path)
    if log.status != "success" and not log.samples:
        return [], []
    model = model_name(log.eval.model)
    cfg = log.eval.model_generate_config
    effort = _log_effort(log.eval)
    targs = log.eval.task_args or {}
    task, prompt = targs.get("task"), targs.get("prompt", "v1_unified")
    spec = get_spec(task)
    base = {
        "Experiment": task,
        **factors(spec),
        "Model": model,
        "Reasoning": effort,
        "Model Settings": f"{model} ({effort})",
        "Prompt": prompt,
        "Style": targs.get("style", "baseline"),
        "Image Detail": targs.get("image_detail", "auto"),  # logs predating the setting used the default
        "Log": Path(str(path)).name,
        "max_connections": cfg.max_connections if cfg else None,
    }
    values, samples = [], []
    for s in log.samples or []:
        sc = (s.scores or {}).get("figextract_scorer")
        usage = next(iter((s.model_usage or {}).values()), None)
        meta = {**base, "Image ID": s.metadata.get("img_idx"), "Iteration ID": s.epoch - 1}
        samples.append(
            {
                **meta,
                "parsed": sc.value.get("parsed") if sc else 0.0,
                "coverage": sc.value.get("coverage") if sc else 0.0,
                "error": str(s.error.message) if s.error else None,
                **_tokens(usage),
                "reasoning_tokens": usage.reasoning_tokens if usage else None,
                "cost": _cost(log.eval.model, usage),
                **_timing(s, usage.output_tokens if usage else None),
                "answer": s.output.completion if s.output else None,
                "explanation": sc.explanation if sc else None,
            }
        )
        for v in (sc.metadata or {}).get("values", []) if sc else []:
            if not isinstance(v, dict):  # malformed scorer metadata (e.g. a bare key string)
                continue
            row = {**meta, **v}
            if "Group" in row:  # simple designs: single grouping column
                row["Group X"] = row.pop("Group")
                row["Group Hue"] = ""
            values.append(row)
    return values, samples


def add_derived(long: pd.DataFrame) -> pd.DataFrame:
    """Archive-style derived error columns on the long table."""
    d = long
    d["Absolute Error"] = d["Error"].abs()
    d["Percent Absolute Error"] = d["Percent Error"].abs()
    d["Percent Absolute Screen Error"] = d["Percent Screen Error"].abs()
    with np.errstate(divide="ignore"):
        d["log Percent Absolute Error"] = np.log(d["Percent Absolute Error"])
        d["log Percent Absolute Screen Error"] = np.log(d["Percent Absolute Screen Error"])
    for c in ("Ground Truth", "Annotated"):  # floor of the ROUNDED value: 2.99999 -> 0.0, not 1.0
        r = d[c].round(4)
        d[f"{c} Decimals"] = r - np.floor(r)
    return d


FACTOR_COLS = ["Plot Kind", "Orientation", "Error Bars", "Raw Points", "Design", "Axis"]


def factors(spec) -> dict:
    """Factorial design factors of a task (for main-effect / interaction analysis)."""
    return {
        "Plot Kind": spec.plot_kind,
        "Orientation": spec.orientation,
        "Error Bars": spec.error,
        "Raw Points": spec.points,
        "Design": "complex" if spec.design == "complex" else "simple",
        "Axis": spec.yscale,
    }


def to_wide(long: pd.DataFrame) -> pd.DataFrame:
    """One row per group; columns '<Stat> <metric>' as in archive merge_res_df."""
    idx = ["Experiment", *FACTOR_COLS, "Model", "Reasoning", "Model Settings", "Prompt", "Style", "Image Detail", "Image ID", "Iteration ID", *GROUP_COLS]
    metrics = [c for c in long.columns if c not in idx + ["Stat", "Log", "max_connections"]]
    w = long.assign(**{"Group Hue": long["Group Hue"].fillna("")}).set_index(idx + ["Stat"])[metrics]
    w = w[~w.index.duplicated()].unstack("Stat")
    w.columns = [f"{stat} {m}" for m, stat in w.columns]
    return w.dropna(axis=1, how="all").reset_index()


def dedupe_samples(samples: pd.DataFrame, values: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """One sample per (task, model, prompt, figure, epoch) when several logs cover it.

    Interrupted runs leave an original log plus a ``-recovered`` one. Keep the sample that parsed with
    the best coverage, preferring the recovered log on ties; drop the values of the discarded samples.
    """
    key = ["Experiment", "Model", "Reasoning", "Prompt", "Style", "Image Detail", "Image ID", "Iteration ID"]
    ranked = samples.assign(
        _ok=(samples["parsed"] == 1) & samples["error"].isna(),
        _rec=samples["Log"].str.contains("recovered"),
    ).sort_values(["_ok", "coverage", "_rec"], ascending=False)
    best = ranked.drop_duplicates(key)
    n_dropped = len(samples) - len(best)
    if n_dropped:
        print(f"deduplicated {n_dropped} samples covered by several logs")
    values = values.merge(best[[*key, "Log"]], on=[*key, "Log"])
    return best.drop(columns=["_ok", "_rec"]).sort_index(), values


def model_name(model: str) -> str:
    """Export `Model`: API name without the openrouter/ prefix and OpenRouter's ':free' variant suffix
    (openrouter/meta/muse-ember-1.1:free -> meta/muse-ember-1.1; pricing stays keyed by the API id)."""
    return model.removeprefix("openrouter/").removesuffix(":free")


def model_dir(model: str, effort: str) -> str:
    """Per-model-setting folder name: `model_name` with ':' for '/', then '@' + reasoning effort
    (openrouter/google/gemini-3.8-flash, minimal -> google:gemini-3.8-flash@minimal)."""
    return model_name(model).replace("/", ":") + f"@{effort}"


def _log_effort(eval_spec) -> str:
    cfg = eval_spec.model_generate_config
    return (cfg.reasoning_effort if cfg else None) or "default"


def organize_logs(src: Path, dest: Path | None = None, paths: list[str] | None = None) -> dict[str, int]:
    """Move the .eval logs directly inside `src` (or only `paths`) into `dest/<model_dir>/` (dest defaults to src)."""
    dest = Path(dest or src)
    moved: dict[str, int] = {}
    for p in sorted(Path(x) for x in paths) if paths else sorted(Path(src).glob("*.eval")):
        h = read_eval_log(str(p), header_only=True).eval
        name = model_dir(h.model, _log_effort(h))
        (dest / name).mkdir(parents=True, exist_ok=True)
        shutil.move(str(p), dest / name / p.name)
        moved[name] = moved.get(name, 0) + 1
    for name, n in moved.items():
        print(f"moved {n} logs -> {dest / name}")
    return moved


def load_results(results: Path | list[Path], name: str) -> pd.DataFrame:
    """Read `name`.parquet from a results folder (or several, e.g. [data/run_results/full, data/run_results/reasoning]):
    the per-model-setting subfolders concatenated, else the folder itself."""
    files = []
    for r in [results] if isinstance(results, (str, Path)) else results:
        r = Path(r)
        files += sorted(r.glob(f"*/{name}.parquet")) or [r / f"{name}.parquet"]
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)


def _collect(log_paths: list[str], include_mock: bool, models: list[str] | None) -> tuple[list[dict], list[dict]]:
    infos = []
    for p in log_paths:
        infos += list_eval_logs(p, recursive=True)
    values, samples = [], []
    for info in infos:
        if "/mock" in info.name and not include_mock:
            continue
        v, s = _log_rows(info)
        if models:
            v = [r for r in v if any(m in r["Model"] for m in models)]
            s = [r for r in s if any(m in r["Model"] for m in models)]
        values += v
        samples += s
    return values, samples


def export(
    log_paths: list[str],
    out: Path,
    include_mock: bool = False,
    models: list[str] | None = None,
    per_model: bool = False,
) -> dict[str, pd.DataFrame]:
    """Export logs to `out/` (or `out/<model_dir>/` per model with per_model; returns the last model's tables)."""
    values, samples = _collect(log_paths, include_mock, models)
    if not per_model:
        return _write(values, samples, Path(out))
    tables = {}
    def key(r):
        return model_dir(r["Model"], r["Reasoning"])

    for name in sorted({key(r) for r in samples}):
        print(f"== {name}")
        tables = _write(
            [r for r in values if key(r) == name],
            [r for r in samples if key(r) == name],
            Path(out) / name,
        )
    return tables


def _write(values: list[dict], samples: list[dict], out: Path) -> dict[str, pd.DataFrame]:
    out.mkdir(parents=True, exist_ok=True)
    samples_df, values_df = dedupe_samples(pd.DataFrame(samples), pd.DataFrame(values))
    long = add_derived(values_df)
    merge = to_wide(long)
    keys = ["Experiment", *FACTOR_COLS, "Model", "Reasoning", "Model Settings", "Prompt", "Style", "Image Detail", "Image ID", *GROUP_COLS]
    final = merge.drop(columns="Iteration ID").groupby(keys, dropna=False).mean(numeric_only=True).reset_index()
    tables = {"values_long": long, "merge_res_df": merge, "final_res_df": final, "samples": samples_df}
    for name, df in tables.items():
        df.to_parquet(out / f"{name}.parquet", index=False)
        print(f"{name:14s} {df.shape} -> {out / (name + '.parquet')}")
    return tables


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("logs", nargs="*", default=[str(LOGS_DIR)])
    ap.add_argument("--out", default=str(RESULTS_DIR))
    ap.add_argument("--per-model", action="store_true", help="write out/<model>/ per model (benchmark layout)")
    ap.add_argument("--include-mock", action="store_true")
    ap.add_argument("--model", action="append", help="keep only models whose name contains this (repeatable)")
    ap.add_argument("--organize", action="store_true", help="move logs into <dir>/<model>@<effort>/ instead of exporting")
    ap.add_argument("--into", help="with --organize: destination root (default: the log dir itself)")
    args = ap.parse_args()
    if args.organize:
        for p in args.logs:
            organize_logs(Path(p), Path(args.into) if args.into else None)
        return
    export(args.logs, Path(args.out), args.include_mock, args.model, args.per_model)


if __name__ == "__main__":
    main()
