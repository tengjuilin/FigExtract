"""Seeded data generation and ground truth. Seeds match the archive so figures 0-19 are comparable.

Designs and seeds::

    simple    : one value per group, seed = img_idx            (archive 01, 79, 101)
    replicate : 20 replicates per group, seed = img_idx*100+6  (archive 10/20/38/50/60 scheme, 1 factor)
    complex   : x1 × hue design, 20 replicates, seed = img_idx*100+6
    log axes  : simple loguniform (archive 101); replicates lognormal per group (median loguniform 0.2-20,
                log-SD U(0.2, 0.5)) so values span ~2 decades inside 1e-2..1e2 and Mean - SD stays > 0.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import loguniform

from .specs import TaskSpec
from .style import BASELINE, FigureStyle


def simple_data(spec: TaskSpec, img_idx: int) -> pd.DataFrame:
    """One value per group. Returns columns: Group, value."""
    seed = int(img_idx)
    np.random.seed(seed)
    x = spec.x1_labels()
    if spec.yscale == "log":
        y = loguniform.rvs(3e-2, 7e1, size=spec.n_x1, random_state=np.random.RandomState(seed))
    else:
        y = [np.random.uniform(5, 95) for _ in range(spec.n_x1)]
    return pd.DataFrame({"Group": x, "value": np.asarray(y, dtype=float)})


def replicate_data(spec: TaskSpec, img_idx: int) -> pd.DataFrame:
    """Long-format replicate data. Returns columns: x1, x2, y (x2 constant for 1-factor designs)."""
    n_x1, n_x2, n_rep = spec.n_x1, spec.n_x2, spec.n_replicate
    n_bar = n_x1 * n_x2
    seed = int(img_idx) * 100 + 6
    np.random.seed(seed)
    if spec.yscale == "log":
        medians = np.exp(np.random.uniform(np.log(0.2), np.log(20), n_bar))
        sigmas = np.random.uniform(0.2, 0.5, n_bar)
        draw = [np.random.lognormal(np.log(medians[i]), sigmas[i], n_rep) for i in range(n_bar)]
    else:
        true_means = np.random.uniform(20, 80, n_bar)
        true_stds = np.random.uniform(5, 20, n_bar)
        draw = [np.random.normal(loc=true_means[i], scale=true_stds[i], size=n_rep) for i in range(n_bar)]
    x1 = np.array([[spec.x1_labels()[i]] * n_rep for i in range(n_x1)] * n_x2).flatten()
    x2 = np.array([[spec.x2_labels()[i]] * n_rep * n_x1 for i in range(n_x2)]).flatten()
    y = np.array(draw).flatten()
    return pd.DataFrame({"x1": x1, "x2": x2, "y": y})


def _sort_groups(spec: TaskSpec, raw: pd.DataFrame, order: str) -> pd.DataFrame:
    """Relabel replicate groups so group means increase (asc) or decrease (desc) along the categorical axis."""
    means = raw.groupby("x1")["y"].mean()
    ranked = means.sort_values(ascending=order == "asc").index
    new = dict(zip(ranked, spec.x1_labels()))
    return raw.assign(x1=raw["x1"].map(new)).sort_values("x1", kind="stable", ignore_index=True)


def make_data(
    spec: TaskSpec, img_idx: int, style: FigureStyle = BASELINE
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (raw, truth). truth has columns spec.columns, one row per group.

    `spec` must already carry the style's group counts (`style.apply`); `style.sort_groups` reorders groups.
    """
    if spec.design == "simple":
        raw = simple_data(spec, img_idx)
        if style.sort_groups != "none":
            raw["value"] = np.sort(raw["value"].to_numpy())[:: 1 if style.sort_groups == "asc" else -1]
        truth = raw.copy()
        if spec.plot_kind == "pie":
            truth["Value"] = truth["value"] / truth["value"].sum() * 100
        else:
            truth["Mean"] = truth["value"]
        return raw, truth[spec.columns].reset_index(drop=True)

    raw = replicate_data(spec, img_idx)
    if style.sort_groups != "none":
        raw = _sort_groups(spec, raw, style.sort_groups)
    keys = ["x1", "x2"] if spec.design == "complex" else ["x1"]
    g = raw.groupby(keys)["y"]
    # pandas: std ddof=1 (= seaborn errorbar='sd'), quantile linear (= matplotlib boxplot / seaborn quart)
    truth = pd.DataFrame(
        {
            "Mean": g.mean(),
            "SD": g.std(),
            "Median": g.median(),
            "Q1": g.quantile(0.25),
            "Q3": g.quantile(0.75),
        }
    ).reset_index()
    truth = truth.rename(columns={"x1": spec.group_columns[0], "x2": "Group Hue"})
    return raw, truth[spec.columns].reset_index(drop=True)
