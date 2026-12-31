"""Export real-figure benchmark logs (figextract.real_run) to parquet, plus a short summary.

Usage::

    uv run python -m figextract.real_export                                  # data/run_logs/real -> data/run_results/real
    uv run python -m figextract.real_export data/run_logs/real_mock --out data/run_results/real_mock

Writes per model setting (data/run_results/<root>/<model>@<effort>/)::

  values_long.parquet  strict label matching (reference): one row per (figure, group, stat): truth, annotated, errors + figure metadata
  values_matched.parquet  PRIMARY: as values_long, lenient matching (`Match`: label | order | label (partial)): rows
                       paired by position where label matching misses groups and the row counts agree;
                       `Rule5 Keep` flags the values kept by the 5 % rule (`add_rule5`), used in future analyses
  `Selected` (all three files) = the figure is in the benchmark set (figextract.real_select): analyse
                       `Selected` figures unless a comparison needs all
  samples.parquet      one row per figure: parsed, coverage, `match`, tokens, cost, timing, raw answer
  summary.txt          lenient, lenient under the 5 % rule, and strict headline numbers and breakdowns

Same columns as figextract.export where they exist; the figure key is `Figure` (PNG stem) instead of
`Image ID`, and `DOI`, `Panel`, `Error Bar Type`, `Axis Min` / `Axis Max` etc. come from figures.csv.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from inspect_ai.log import list_eval_logs, read_eval_log

from .export import (
    _cost,
    _log_effort,
    _timing,
    _tokens,
    add_derived,
    model_dir,
    model_name,
)
from .parsing import parse_completion
from .paths import LOGS_DIR, RESULTS_DIR
from .real_tasks import META_COLS, figure_spec, order_value_errors, real_value_errors

SUCCESS_SCREEN = 1.0  # |% screen error| < 1 % = success (classify.DEFAULT)
SUCCESS_REL = 1.0  # |% relative error| < 1 % = relative success
RULE_PCT = 5.0  # the 5 % rule (user decision 2026-12-15), see add_rule5


def add_rule5(v: pd.DataFrame, key: list[str] | None = None, axis_min=None, axis_max=None,
              pct: float = RULE_PCT) -> pd.DataFrame:
    """Flag the values kept by the 5 % rule (user decision): `Rule5 Keep` is False for

      - truth = 0 (% relative error undefined; normally also caught by the next two rules);
      - short arms: SD values whose drawn upper arm is < `pct` % of the value axis;
      - near bottom: values less than `pct` % of the axis above its bottom (SD values: their Mean).

    Failures (no answer paired with the truth value) are KEPT and count as misses (`Failure` = True).
    Lengths and positions are fractions of the drawn axis (log10 decades on log axes). Adds
    `Axis Position %`, `Arm Length %`, `Failure`, `Rule5 Keep`. Axis ends default to the per-row
    `Axis Min` / `Axis Max` (real figures); pass constants for synthetic figures (0-100, or 1e-2..1e2 log)
    with `key` = the figure/group columns (default: Figure, Group X, Group Hue)."""
    v = v.copy()
    key = key or ["Figure", "Group X", "Group Hue"]
    lo = np.asarray(v["Axis Min"] if axis_min is None else axis_min, dtype=float)
    hi = np.asarray(v["Axis Max"] if axis_max is None else axis_max, dtype=float)
    log = (v["Axis"] == "log").to_numpy()
    mean = v[v["Stat"] == "Mean"].drop_duplicates(key).set_index(key)["Ground Truth"].rename("_mean")
    v = v.join(mean, on=key)
    t, m = v["Ground Truth"].to_numpy(float), v["_mean"].to_numpy(float)
    sd = (v["Stat"] == "SD").to_numpy()
    with np.errstate(divide="ignore", invalid="ignore"):
        span = np.where(log, np.log10(hi) - np.log10(lo), hi - lo)
        p = np.where(sd, m, t)
        v["Axis Position %"] = np.where(log, (np.log10(p) - np.log10(lo)) / span, (p - lo) / span) * 100
        v["Arm Length %"] = np.where(sd, np.where(log, (np.log10(m + t) - np.log10(m)) / span, t / span) * 100, np.nan)
    v["Failure"] = v["Annotated"].isna()
    v["Rule5 Keep"] = (v["Ground Truth"] != 0) & ~(sd & (v["Arm Length %"] < pct)) & ~(v["Axis Position %"] < pct)
    return v.drop(columns="_mean")


def _group_rows(meta: dict, errs: list[dict], match: str | None = None) -> list[dict]:
    out = []
    for v in errs:
        row = {**meta, **v}
        if "Group" in row:
            row["Group X"], row["Group Hue"] = row.pop("Group"), ""
        if match:
            row["Match"] = match
        out.append(row)
    return out


def _matched(s, sc, label_values: list[dict]) -> tuple[list[dict], str]:
    """Values under lenient matching: label matching if it found every truth group, else positional
    (`order_value_errors`) if the answer has as many rows as the truth, else label matching (partial)."""
    m = s.metadata
    truth = pd.DataFrame(m["truth"])
    n_groups = len(truth)
    found = {tuple(v.get(c) for c in ("Group", "Group X", "Group Hue")) for v in label_values
             if pd.notna(v.get("Annotated"))}
    if len(found) == n_groups:
        return label_values, "label"
    spec = figure_spec(m["experiment"], m.get("Axis Min"), m.get("Axis Max"))
    parsed = parse_completion(s.output.completion if s.output else "", spec)
    errs = order_value_errors(parsed.df, truth, spec) if parsed.ok else None
    if errs is None:
        return label_values, "label (partial)"
    return errs.to_dict(orient="records"), "order"


def _unanswered(m: dict) -> list[dict]:
    """Truth values of a figure without an answer, with NaN predictions."""
    spec = figure_spec(m["experiment"], m.get("Axis Min"), m.get("Axis Max"))
    empty = pd.DataFrame(columns=[*spec.group_columns, *spec.stats])
    return real_value_errors(empty, pd.DataFrame(m["truth"]), spec).to_dict(orient="records")


def _rows(path) -> tuple[list[dict], list[dict], list[dict]]:
    log = read_eval_log(path)
    model, effort = model_name(log.eval.model), _log_effort(log.eval)
    targs = log.eval.task_args or {}
    base = {"Experiment": targs.get("experiment"), "Model": model, "Reasoning": effort,
            "Model Settings": f"{model} ({effort})", "Prompt": "v1_unified",
            "Image Detail": targs.get("image_detail"), "Log": Path(str(path)).name}
    values, samples, matched = [], [], []
    for s in log.samples or []:
        sc = (s.scores or {}).get("figextract_real_scorer")
        usage = next(iter((s.model_usage or {}).values()), None)
        meta = {**base, "Figure": s.metadata.get("figure"), **{c: s.metadata.get(c) for c in META_COLS}}
        samples.append({
            **meta,
            "parsed": sc.value.get("parsed") if sc else 0.0,
            "coverage": sc.value.get("coverage") if sc else 0.0,
            "error": str(s.error.message) if s.error else None,
            **_tokens(usage),
            "cost": _cost(log.eval.model, usage),
            **_timing(s, usage.output_tokens if usage else None),
            "answer": s.output.completion if s.output else None,
            "explanation": sc.explanation if sc else None,
        })
        label_values = [v for v in (sc.metadata or {}).get("values", []) if isinstance(v, dict)] if sc else []
        values += _group_rows(meta, label_values)
        if sc and label_values:
            mv, how = _matched(s, sc, label_values)
            samples[-1]["match"] = how
            matched += _group_rows(meta, mv, how)
        else:  # no score or no parsed answer (e.g. per-sample cost limit hit): every truth value is a miss, not left out
            missed = _unanswered(s.metadata)
            samples[-1]["match"] = "none"
            values += _group_rows(meta, missed)
            matched += _group_rows(meta, missed, "none")
    return values, samples, matched


def _add_selected(df: pd.DataFrame, selected: set[str]) -> pd.DataFrame:
    """`Selected` = the figure is in the benchmark set (figextract.real_select); runs with --all-figures or
    older logs also hold figures outside it."""
    return df.assign(Selected=df["Figure"].isin(selected))


def summary(values: pd.DataFrame, samples: pd.DataFrame) -> str:
    v = values.assign(screen=values["Percent Screen Error"].abs(), rel=values["Percent Error"].abs())
    # missing / unparsed values count as failures (classify: Accuracy = TP / (TP + FP + FN))
    v["success"] = v["screen"] < SUCCESS_SCREEN
    v["rel_success"] = v["rel"] < SUCCESS_REL
    lines = [(f"figures {len(samples)}, parsed {samples['parsed'].mean():.1%}, coverage {values['Annotated'].notna().mean():.1%} of values, "
             f"cost ${samples['cost'].sum():.3f}, median latency {samples['latency_s'].median():.1f} s"),
             (f"values {len(v)}: median |% screen error| {v['screen'].median():.2f}, "
             f"median |% relative error| {v['rel'].median():.2f}, screen accuracy (<1 %) {v['success'].mean():.1%}, "
             f"relative accuracy (<1 %) {v['rel_success'].mean():.1%}")]

    def table(by):
        t = v.groupby(by, dropna=False).agg(n=("screen", "size"), median_screen=("screen", "median"),
                                             median_rel=("rel", "median"), screen_acc=("success", "mean"),
                                             rel_acc=("rel_success", "mean"))
        return t.round(3).to_string()

    for by in (["Stat"], ["Experiment"], ["Error Bar Type", "Stat"], ["Axis"], ["DOI"]):
        lines += ["", table(by)]
    return "\n".join(lines)


def export(log_paths: list[str], out: Path) -> None:
    infos = [i for p in log_paths for i in list_eval_logs(p, recursive=True)]
    values, samples, matched = [], [], []
    for i in infos:
        v, s, mt = _rows(i)
        values += v
        samples += s
        matched += mt
    if not samples:
        raise SystemExit(f"no samples in {log_paths}")
    sdf = pd.DataFrame(samples)
    from .real_select import selected_figures  # benchmark set for the figures imported now
    selected = set(selected_figures().query("Selected")["Figure"])
    empty = ["Experiment", "Model", "Reasoning", "Figure", "Log", "Stat", "Ground Truth", "Annotated", "Error",
             "Percent Error", "Percent Screen Error", "Group X", "Group Hue", *META_COLS]
    vdf = pd.DataFrame(values, columns=None if values else empty)
    mdf = pd.DataFrame(matched, columns=None if matched else [*empty, "Match"])
    for df in (sdf, vdf, mdf):  # booleans with blanks (e.g. Error Bar Symmetric) -> nullable boolean
        for c in ("Error Bars", "Raw Points", "Error Bar Symmetric"):
            df[c] = df[c].map(lambda x: pd.NA if x is None or pd.isna(x) else bool(x)).astype("boolean")
    for name in sorted({model_dir(m, e) for m, e in zip(sdf["Model"], sdf["Reasoning"])}):
        s = sdf[[model_dir(m, e) == name for m, e in zip(sdf["Model"], sdf["Reasoning"])]]
        v = add_derived(vdf.loc[[model_dir(m, e) == name for m, e in zip(vdf["Model"], vdf["Reasoning"])]].copy())
        mv = add_derived(mdf.loc[[model_dir(m, e) == name for m, e in zip(mdf["Model"], mdf["Reasoning"])]].copy())
        mv = add_rule5(mv)
        v, mv, s = (_add_selected(x, selected) for x in (v, mv, s))
        # several logs may cover one figure (re-runs): keep the last log's sample
        s = s.sort_values("Log").drop_duplicates(["Figure"], keep="last")
        v = v.merge(s[["Figure", "Log"]], on=["Figure", "Log"])
        mv = mv.merge(s[["Figure", "Log"]], on=["Figure", "Log"])
        d = Path(out) / name
        d.mkdir(parents=True, exist_ok=True)
        v.to_parquet(d / "values_long.parquet", index=False)
        mv.to_parquet(d / "values_matched.parquet", index=False)
        s.to_parquet(d / "samples.parquet", index=False)
        bs, bm = s[s["Selected"]], mv[mv["Selected"] & mv["Rule5 Keep"]]
        bench = (f"BENCHMARK SET (figextract.real_select figures, order matching, 5 % rule: {len(bs)} of {len(s)} figures, "
                 f"{len(bm)} values)\n" + (summary(bm, bs) if len(bm) else "no values") + "\n\n")
        text = (bench + f"PRIMARY (all figures in the logs): order matching where labels fail (figures by match: {s['match'].value_counts().to_dict()})\n"
                + summary(mv, s)
                + f"\n\n5 % RULE (order matching; failures kept as misses; without truth = 0, SD arms < {RULE_PCT:g} % of axis, values < "
                + f"{RULE_PCT:g} % above the axis bottom: {int(mv['Rule5 Keep'].sum())} of {len(mv)} values kept)\n"
                + summary(mv[mv["Rule5 Keep"]], s)
                + "\n\nREFERENCE: strict label matching\n" + summary(v, s))
        (d / "summary.txt").write_text(text + "\n")
        print(f"== {name} -> {d}\n{text}\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("logs", nargs="*", default=[str(LOGS_DIR / "real")])
    ap.add_argument("--out", default=str(RESULTS_DIR / "real"))
    args = ap.parse_args()
    export(args.logs, Path(args.out))


if __name__ == "__main__":
    main()
