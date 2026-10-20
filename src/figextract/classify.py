"""Success-based classification metrics (accuracy, precision, recall, F1) on extracted values.

Each ground-truth value (one row of values_long, plus values never returned because the sample
failed to parse or errored) is labelled:
  TP  reported and successful (default: |% screen error| < 1 AND |% error| < 1)
  FP  reported but not successful
  FN  not reported (missing group, parse failure, sample error)
There are no true negatives, so accuracy = TP / (TP + FP + FN) = success rate over all truth values;
precision = TP / reported, recall = TP / (TP + FN), F1 = 2PR / (P + R).
"""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd

SCREEN = "Percent Absolute Screen Error"
PCT = "Percent Absolute Error"
DEFAULT = {"screen": 1, "pct": 1, "how": "and"}  # screen: % of axis span (log axes: % of decades); pct: % of truth
DEFAULT_CRITERION = "screen<1 AND pct<1"  # its name in criteria()
SENS_THRS = (0.1, 0.25, 0.5, 1, 2, 5)
# columns identifying one model call (sample); present in both values_long and samples
# stat groups analysed separately; "all" pools every stat
STAT_GROUPS = {"central": ["Mean", "Median", "Value"], "error": ["SD"], "quartile": ["Q1", "Q3"]}
ALL = "all"
SAMPLE_KEYS = ["Model Settings", "Prompt", "Style", "Image Detail", "Experiment", "Image ID", "Iteration ID"]


def success(values: pd.DataFrame, screen: float | None = DEFAULT["screen"], pct: float | None = DEFAULT["pct"],
            how: str = DEFAULT["how"]) -> pd.Series:
    """Boolean per value row: |screen err| < screen and/or |% err| < pct (None = criterion unused). NaN -> False."""
    conds = []
    if screen is not None:
        conds.append(values[SCREEN] < screen)
    if pct is not None:
        conds.append(values[PCT] < pct)
    if not conds:
        raise ValueError("need at least one threshold")
    if how not in ("and", "or"):
        raise ValueError(f"how must be 'and' or 'or', got {how!r}")
    return np.logical_and.reduce(conds) if how == "and" else np.logical_or.reduce(conds)


def unreturned(values: pd.DataFrame, samples: pd.DataFrame) -> pd.DataFrame:
    """Truth values with no row in `values` (failed/errored samples), one row per (sample, Stat) with count `n`.

    The expected number of values per (Experiment, Style, Stat) is the max seen in any sample.
    """
    keys = [k for k in SAMPLE_KEYS if k in values.columns and k in samples.columns]
    got = values.groupby(keys + ["Stat"], dropna=False).size().rename("got").reset_index()
    exp = (got.groupby(["Experiment", "Style", "Stat"])["got"].max().rename("expected").reset_index())
    full = samples.merge(exp, on=["Experiment", "Style"], how="inner")
    full = full.merge(got, on=keys + ["Stat"], how="left")
    full["n"] = full["expected"] - full["got"].fillna(0)
    return full[full["n"] > 0].drop(columns=["expected", "got"])


def scores(tp, fp, fn) -> dict:
    tp, fp, fn = (np.asarray(x, dtype=float) for x in (tp, fp, fn))
    with np.errstate(invalid="ignore", divide="ignore"):
        p = tp / (tp + fp)
        r = tp / (tp + fn)
        return {"Accuracy": tp / (tp + fp + fn), "Precision": p, "Recall": r, "F1": 2 * p * r / (p + r)}


def confusion(values: pd.DataFrame, samples: pd.DataFrame | None, by: list[str], ok: pd.Series | None = None,
              missing: pd.DataFrame | None = None, stat_groups: bool = False, **criterion) -> pd.DataFrame:
    """TP/FP/FN and Accuracy/Precision/Recall/F1 per `by` group.

    ok: precomputed success mask (else `success(values, **criterion)`). samples: adds FN for values never
    returned (pass None to count only rows present); `missing` = precomputed `unreturned(values, samples)`.
    stat_groups: also split by `Stat Group` (each of STAT_GROUPS present, plus "all" pooling every stat).
    """
    ok = pd.Series(success(values, **criterion) if ok is None else ok, index=values.index)
    if missing is None and samples is not None:
        missing = unreturned(values, samples)
    if stat_groups:
        frames = []
        for g, sts in [*STAT_GROUPS.items(), (ALL, None)]:
            m = values["Stat"].isin(sts) if sts else pd.Series(True, index=values.index)
            if not m.any():
                continue
            mi = None if missing is None else missing[missing["Stat"].isin(sts)] if sts else missing
            frames.append(confusion(values[m], None, by, ok=ok[m], missing=mi).assign(**{"Stat Group": g}))
        out = pd.concat(frames, ignore_index=True)
        return out[["Stat Group", *out.columns[:-1]]]
    ok = ok.to_numpy()
    reported = values["Annotated"].notna().to_numpy()
    lab = pd.DataFrame({"TP": ok & reported, "FP": ~ok & reported, "FN": ~reported}, index=values.index).astype(int)
    out = pd.concat([values[by], lab], axis=1).groupby(by, dropna=False)[["TP", "FP", "FN"]].sum()
    if missing is not None and len(missing):
        extra = missing.groupby(by, dropna=False)["n"].sum()
        out["FN"] = out["FN"].add(extra, fill_value=0)
    out = out.fillna(0).astype(int)
    out["N"] = out[["TP", "FP", "FN"]].sum(axis=1)
    return out.assign(**scores(out["TP"], out["FP"], out["FN"])).reset_index()


def criteria(thrs=SENS_THRS) -> list[dict]:
    """Sensitivity grid: screen-only, %-error-only, and screen x %-error combined with AND / OR."""
    out = [{"screen": s, "pct": None, "how": "and", "Criterion": f"screen<{s}"} for s in thrs]
    out += [{"screen": None, "pct": p, "how": "and", "Criterion": f"pct<{p}"} for p in thrs]
    for how, (s, p) in itertools.product(("and", "or"), itertools.product(thrs, thrs)):
        out.append({"screen": s, "pct": p, "how": how, "Criterion": f"screen<{s} {how.upper()} pct<{p}"})
    return out


def sensitivity(values: pd.DataFrame, samples: pd.DataFrame | None, by: list[str], grid: list[dict] | None = None,
                stat_groups: bool = False) -> pd.DataFrame:
    """`confusion` for every criterion in `grid` (default `criteria()`), stacked with criterion columns."""
    grid = criteria() if grid is None else grid
    missing = unreturned(values, samples) if samples is not None else None
    frames = []
    for c in grid:
        ok = success(values, screen=c["screen"], pct=c["pct"], how=c["how"])
        mode = "screen" if c["pct"] is None else "pct" if c["screen"] is None else c["how"].upper()
        frames.append(confusion(values, None, by, ok=ok, missing=missing, stat_groups=stat_groups).assign(
            Criterion=c["Criterion"], Mode=mode, **{"Screen Thr": c["screen"], "Pct Thr": c["pct"]}))
    return pd.concat(frames, ignore_index=True)
