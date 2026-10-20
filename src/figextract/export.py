"""Export Inspect logs to tidy tables for the analysis notebooks.

    uv run python -m figextract.export [logs/p0 logs/p2 ...] [--out results]

Writes:
  results/values_long.parquet  one row per (model setting, task, image, epoch, group, stat)
  results/merge_res_df.parquet wide per (…, group) with archive column names (<Stat> Annotated, …)
  results/final_res_df.parquet merge_res_df averaged over epochs (archive `final_res_df`)
  results/samples.parquet      one row per (…, image, epoch): parsed, coverage, tokens, cost, timing, raw answer

Timing (seconds, per sample):
  latency_s       sum of model-call working time = API round-trip incl. generation (primary time metric)
  working_time_s  sample working time (excludes waiting for a connection slot / rate-limit backoff)
  total_time_s    wall clock incl. queueing under concurrency (depends on max_connections; not comparable)
  output_tps      output tokens / latency_s
Cache hits (cache_hit=True) have no real latency and should be excluded from timing analysis.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from inspect_ai.event import ModelEvent
from inspect_ai.log import list_eval_logs, read_eval_log

from .specs import get_spec

ROOT = Path(__file__).resolve().parents[2]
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


def _log_rows(path) -> tuple[list[dict], list[dict]]:
    log = read_eval_log(path)
    if log.status != "success" and not log.samples:
        return [], []
    model = log.eval.model.removeprefix("openrouter/")
    cfg = log.eval.model_generate_config
    effort = (cfg.reasoning_effort if cfg else None) or "default"
    targs = log.eval.task_args or {}
    task, prompt = targs.get("task"), targs.get("prompt", "v1_unified")
    spec = get_spec(task)
    task = spec.name  # archive IDs in old logs -> factorial name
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
                "input_tokens": usage.input_tokens if usage else None,
                "output_tokens": usage.output_tokens if usage else None,
                "reasoning_tokens": usage.reasoning_tokens if usage else None,
                "cost": usage.total_cost if usage else None,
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
    d["Ground Truth Decimals"] = d["Ground Truth"].round(4) - np.floor(d["Ground Truth"])
    d["Annotated Decimals"] = d["Annotated"].round(4) - np.floor(d["Annotated"])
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


def export(
    log_paths: list[str], out: Path, include_mock: bool = False, models: list[str] | None = None
) -> dict[str, pd.DataFrame]:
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
    ap.add_argument("logs", nargs="*", default=[str(ROOT / "logs")])
    ap.add_argument("--out", default=str(ROOT / "results"))
    ap.add_argument("--include-mock", action="store_true")
    ap.add_argument("--model", action="append", help="keep only models whose name contains this (repeatable)")
    args = ap.parse_args()
    export(args.logs, Path(args.out), args.include_mock, args.model)


if __name__ == "__main__":
    main()
