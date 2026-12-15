"""Success-based classification metrics (accuracy, precision, recall, F1) on extracted values.

Each ground-truth value (one row of values_long, plus values never returned because the sample
failed to parse or errored) is labelled::

  TP  reported and successful (default: |% screen error| < 1; |% relative error| is only in the sensitivity grid)
  FP  reported but not successful
  FN  not reported (missing group, parse failure, sample error)

There are no true negatives, so accuracy = TP / (TP + FP + FN) = success rate over all truth values;
precision = TP / reported, recall = TP / (TP + FN), F1 = 2PR / (P + R).
"""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd

from .specs import TASKS
from .style import STYLES

SCREEN = "Percent Absolute Screen Error"
PCT = "Percent Absolute Error"
# screen: % of axis span (log axes: % of decades); pct: % of truth. Screen error alone: with truth < axis span
# (linear 0-100, pie 100 pp) |% relative error| > |% screen error| always, so "screen<1 AND pct<1" == "pct<1", which
# mostly rewards large truth values; on log axes 1 % of 4 decades is already relative (about +-10 %).
DEFAULT = {"screen": 1, "pct": None, "how": "and"}
DEFAULT_CRITERION = "screen<1"  # its name in criteria()
SENS_THRS = (0.1, 0.25, 0.5, 1, 2, 5)
# columns identifying one model call (sample); present in both values_long and samples
# stat groups analysed separately; "all" pools every stat
STAT_GROUPS = {"central": ["Mean", "Median", "Value"], "error": ["SD"], "quartile": ["Q1", "Q3"]}
ALL = "all"
SAMPLE_KEYS = ["Model Settings", "Prompt", "Style", "Image Detail", "Experiment", "Image ID", "Iteration ID"]


def success(values: pd.DataFrame | dict, screen: float | None = DEFAULT["screen"], pct: float | None = DEFAULT["pct"],
            how: str = DEFAULT["how"]) -> np.ndarray:
    """Boolean per value row: ``|screen err| < screen`` and/or ``|% relative err| < pct`` (None = criterion unused). NaN -> False.

    values: a frame, or a dict of the SCREEN / PCT columns as arrays (faster when called many times).
    """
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


def _expected(got: pd.DataFrame, samples: pd.DataFrame, stats) -> pd.DataFrame:
    """Expected values per (Experiment, Style, Stat): groups x hue levels of the (styled) task spec for known
    tasks, so a task where every sample failed still counts its values as FN; else the max seen in any sample."""
    obs = got.groupby(["Experiment", "Style", "Stat"])["got"].max().rename("expected").reset_index()
    rows, known = [], set()
    for e, s in samples[["Experiment", "Style"]].drop_duplicates().itertuples(index=False):
        if e in TASKS and s in STYLES:
            spec = STYLES[s].apply(TASKS[e])
            known.add((e, s))
            rows += [{"Experiment": e, "Style": s, "Stat": st, "expected": spec.n_x1 * spec.n_x2}
                     for st in spec.stats if st in stats]
    obs = obs[[k not in known for k in zip(obs["Experiment"], obs["Style"])]]
    return pd.concat([pd.DataFrame(rows, columns=obs.columns), obs], ignore_index=True)


def unreturned(values: pd.DataFrame, samples: pd.DataFrame) -> pd.DataFrame:
    """Truth values with no row in `values` (failed/errored samples), one row per (sample, Stat) with count `n`.

    The expected number of values per (Experiment, Style, Stat) comes from the task spec (stats limited to those
    present in `values`); for unknown tasks it is the max seen in any sample.
    """
    keys = [k for k in SAMPLE_KEYS if k in values.columns and k in samples.columns]
    got = values.groupby(keys + ["Stat"], dropna=False).size().rename("got").reset_index()
    exp = _expected(got, samples, set(values["Stat"]))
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


class _Counter:
    """Group codes for `by` over one set of value rows, reused for any success mask.

    Grouping once and counting with np.bincount makes many success criteria (the sensitivity grid) cheap.
    """

    def __init__(self, values: pd.DataFrame, by: list[str], missing: pd.DataFrame | None):
        idx = values.set_index(by).index
        extra = (missing.groupby(by, dropna=False)["n"].sum() if missing is not None and len(missing)
                 else pd.Series(dtype=float))
        keys = idx.unique()
        if len(extra):  # include groups whose values were all unreturned (union of an empty index drops the name)
            keys = keys.union(extra.index)
        self.keys = keys.sort_values()
        self.codes = self.keys.get_indexer(idx)
        self.extra_fn = extra.reindex(self.keys, fill_value=0).to_numpy()
        self.reported = values["Annotated"].notna().to_numpy()

    def table(self, ok: np.ndarray) -> pd.DataFrame:
        n, r = len(self.keys), self.reported
        out = pd.DataFrame({"TP": np.bincount(self.codes[ok & r], minlength=n),
                            "FP": np.bincount(self.codes[~ok & r], minlength=n),
                            "FN": np.bincount(self.codes[~r], minlength=n) + self.extra_fn}, index=self.keys).astype(int)
        out["N"] = out[["TP", "FP", "FN"]].sum(axis=1)
        return out.assign(**scores(out["TP"], out["FP"], out["FN"])).reset_index()


def _stat_group_parts(values: pd.DataFrame, missing: pd.DataFrame | None, stat_groups: bool):
    """(label, row mask, missing subset) per stat group present, plus "all"; one unlabelled part if not stat_groups."""
    if not stat_groups:
        return [(None, np.ones(len(values), bool), missing)]
    parts = []
    for g, sts in [*STAT_GROUPS.items(), (ALL, None)]:
        m = values["Stat"].isin(sts).to_numpy() if sts else np.ones(len(values), bool)
        if m.any():
            parts.append((g, m, missing[missing["Stat"].isin(sts)] if sts and missing is not None else missing))
    return parts


def _label(table: pd.DataFrame, group: str | None) -> pd.DataFrame:
    return table if group is None else table.assign(**{"Stat Group": group})[["Stat Group", *table.columns]]


def confusion(values: pd.DataFrame, samples: pd.DataFrame | None, by: list[str], ok: pd.Series | None = None,
              missing: pd.DataFrame | None = None, stat_groups: bool = False, **criterion) -> pd.DataFrame:
    """TP/FP/FN and Accuracy/Precision/Recall/F1 per `by` group.

    ok: precomputed success mask (else `success(values, **criterion)`). samples: adds FN for values never
    returned (pass None to count only rows present); `missing` = precomputed `unreturned(values, samples)`.
    stat_groups: also split by `Stat Group` (each of STAT_GROUPS present, plus "all" pooling every stat).
    """
    ok = np.asarray(success(values, **criterion) if ok is None else ok, dtype=bool)
    if missing is None and samples is not None:
        missing = unreturned(values, samples)
    frames = [_label(_Counter(values[m], by, mi).table(ok[m]), g)
              for g, m, mi in _stat_group_parts(values, missing, stat_groups)]
    return pd.concat(frames, ignore_index=True)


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
    parts = [(g, m, _Counter(values[m], by, mi)) for g, m, mi in _stat_group_parts(values, missing, stat_groups)]
    screen, pct = values[SCREEN].to_numpy(), values[PCT].to_numpy()
    frames = []
    for c in grid:
        ok = success({SCREEN: screen, PCT: pct}, screen=c["screen"], pct=c["pct"], how=c["how"])
        mode = "screen" if c["pct"] is None else "pct" if c["screen"] is None else c["how"].upper()
        crit = {"Criterion": c["Criterion"], "Mode": mode, "Screen Thr": c["screen"], "Pct Thr": c["pct"]}
        frames += [_label(counter.table(ok[m]), g).assign(**crit) for g, m, counter in parts]
    return pd.concat(frames, ignore_index=True)
