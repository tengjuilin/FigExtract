"""Scoring: per-value errors against ground truth.

For each matched (group, stat):
  error              = pred - truth
  percent error      = error / truth * 100
  percent screen err = error / axis_span * 100          (linear axes; pie span = 100 pp)
                     = (log10 pred - log10 truth) / decades * 100   (log axes)
Missing/extra groups are not imputed; they show up in `coverage`.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from inspect_ai.scorer import (
    Metric,
    SampleScore,
    Score,
    ScoreReducer,
    Target,
    metric,
    score_reducer,
    scorer,
)
from inspect_ai.solver import TaskState

from .parsing import normalize_label, parse_completion
from .specs import TaskSpec, get_spec


def value_errors(pred: pd.DataFrame, truth: pd.DataFrame, spec: TaskSpec) -> pd.DataFrame:
    """Long table: one row per (group, stat) in truth, with pred NaN when missing."""
    truth = truth.copy()
    for c in spec.group_columns:
        truth[c] = truth[c].map(normalize_label)
    merged = truth.merge(pred, on=spec.group_columns, how="left", suffixes=(" Ground Truth", " Annotated"))
    rows = []
    for _, r in merged.iterrows():
        for st in spec.stats:
            t, p = float(r[f"{st} Ground Truth"]), float(r[f"{st} Annotated"])
            err = p - t
            if spec.yscale == "log":
                # an SD is a length, not a position: score where the upper bar end lands
                # (true Mean + SD), so mean errors are not double-counted
                shift = float(r["Mean Ground Truth"]) if st == "SD" else 0.0
                pos_p, pos_t = p + shift, t + shift
                screen = (
                    (math.log10(pos_p) - math.log10(pos_t)) / spec.axis_span * 100 if pos_p > 0 else np.nan
                )
            else:
                screen = err / spec.axis_span * 100
            rows.append(
                {
                    **{c: r[c] for c in spec.group_columns},
                    "Stat": st,
                    "Ground Truth": t,
                    "Annotated": p,
                    "Error": err,
                    "Percent Error": err / t * 100,
                    "Percent Screen Error": screen,
                }
            )
    return pd.DataFrame(rows)


def summarize(errors: pd.DataFrame, spec: TaskSpec, parsed: bool) -> dict[str, float]:
    """Per-figure score dict. Keys: coverage, parsed, <Stat>_abs_screen, <Stat>_abs_pct."""
    out: dict[str, float] = {"parsed": float(parsed)}
    if errors is None or errors.empty:
        out["coverage"] = 0.0
        for st in spec.stats:
            out[f"{st}_abs_screen"] = np.nan
            out[f"{st}_abs_pct"] = np.nan
        return out
    out["coverage"] = float(errors["Annotated"].notna().mean())
    for st in spec.stats:
        e = errors[errors["Stat"] == st]
        out[f"{st}_abs_screen"] = float(e["Percent Screen Error"].abs().mean())  # NaN-skipping
        out[f"{st}_abs_pct"] = float(e["Percent Error"].abs().mean())
    return out


def score_keys(spec: TaskSpec) -> list[str]:
    return ["parsed", "coverage"] + [f"{st}_{k}" for st in spec.stats for k in ("abs_screen", "abs_pct")]


@metric
def nanmean() -> Metric:
    def compute(scores: list[SampleScore]) -> float:
        v = np.array([s.score.as_float() for s in scores], dtype=float)
        return float(np.nanmean(v)) if np.isfinite(v).any() else float("nan")

    return compute


@metric
def nanmedian() -> Metric:
    def compute(scores: list[SampleScore]) -> float:
        v = np.array([s.score.as_float() for s in scores], dtype=float)
        return float(np.nanmedian(v)) if np.isfinite(v).any() else float("nan")

    return compute


@score_reducer(name="nanmean")
def nanmean_reducer() -> ScoreReducer:
    """Mean over epochs per key, ignoring NaN (failed parses)."""

    def reduce(scores: list[Score]) -> Score:
        keys = scores[0].value.keys()  # type: ignore[union-attr]
        value = {}
        for k in keys:
            v = np.array([s.value[k] for s in scores], dtype=float)  # type: ignore[index]
            value[k] = float(np.nanmean(v)) if np.isfinite(v).any() else float("nan")
        return Score(value=value)

    return reduce


@scorer(metrics={"*": [nanmean(), nanmedian()]})
def figextract_scorer(task: str):
    spec = get_spec(task)

    async def score(state: TaskState, target: Target) -> Score:
        completion = state.output.completion
        truth = pd.DataFrame(state.metadata["truth"])
        parsed = parse_completion(completion, spec)
        if parsed.ok:
            errors = value_errors(parsed.df, truth, spec)
        else:
            errors = None
        return Score(
            value=summarize(errors, spec, parsed.ok),
            answer=completion,
            explanation=parsed.error or "; ".join(parsed.notes) or None,
            metadata={
                "values": errors.to_dict(orient="records") if errors is not None else [],
                "n_pred_rows": 0 if parsed.df is None else int(len(parsed.df)),
            },
        )

    return score
