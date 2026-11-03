"""Sample-size calibration: how many figures (N) and epochs (E) per task?

Usage::

    uv run python -m figextract.power [results/full | …/values_long.parquet] [--target 0.25]

Outcome ``y = ln(|percent screen error| + floor)``, per value. Nested design per (model setting, task, stat)::

    figure f  >  group g (G per figure)  >  epoch e (E per group)

Variance components by ANOVA moment estimators (balanced design, clipped at 0)::

    s2_epoch = mean within-(f,g) variance across epochs
    s2_group = mean within-figure variance of (f,g) means  - s2_epoch / E
    s2_fig   = variance of figure means - s2_group / G - s2_epoch / (G E)

The variance of a task mean and the resulting precision::

    Var(task mean) = s2_fig/N + s2_group/(N G) + s2_epoch/(N G E)
    CI half-width = 1.96 * sqrt(Var); a paired difference between two models has at most
    2 * Var (less when figure effects are shared), so MDE(80% power) <= 2.8 * sqrt(2 * Var).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .export import load_results

ROOT = Path(__file__).resolve().parents[2]
FLOOR = 1e-3  # % of axis; avoids log(0) for exact answers
N_GRID = [10, 20, 30, 40, 50]
E_GRID = [1, 2, 3]


def components(df: pd.DataFrame) -> dict[str, float]:
    d = df.dropna(subset=["Percent Screen Error"]).copy()
    d["y"] = np.log(d["Percent Screen Error"].abs() + FLOOR)
    d["gkey"] = d["Group X"].fillna("").astype(str) + "|" + d["Group Hue"].fillna("").astype(str)
    E = d.groupby(["Image ID", "gkey"]).size().median()
    G = d.groupby("Image ID")["gkey"].nunique().median()
    cell = d.groupby(["Image ID", "gkey"])["y"]
    s2_epoch = float(cell.var(ddof=1).mean()) if E > 1 else np.nan
    cm = cell.mean().reset_index()
    s2_gm = float(cm.groupby("Image ID")["y"].var(ddof=1).mean())
    s2_group = max(s2_gm - (s2_epoch if E > 1 else 0) / E, 0.0)
    fm = cm.groupby("Image ID")["y"].mean()
    s2_fig = max(float(fm.var(ddof=1)) - s2_gm / G, 0.0)
    return {
        "N_obs": int(d["Image ID"].nunique()), "G": float(G), "E_obs": float(E),
        "s2_fig": s2_fig, "s2_group": s2_group, "s2_epoch": s2_epoch, "mean_y": float(d["y"].mean()),
    }


def var_mean(c: dict, N: int, E: int) -> float:
    s2e = 0.0 if np.isnan(c["s2_epoch"]) else c["s2_epoch"]
    return c["s2_fig"] / N + c["s2_group"] / (N * c["G"]) + s2e / (N * c["G"] * E)


def analyze(long: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    for key, g in long.groupby(["Model Settings", "Experiment", "Stat"]):
        rows.append({"Model Settings": key[0], "Experiment": key[1], "Stat": key[2], **components(g)})
    comp = pd.DataFrame(rows)
    grid = []
    for _, c in comp.iterrows():
        for N in N_GRID:
            for E in E_GRID:
                v = var_mean(c, N, E)
                grid.append(
                    {
                        "Model Settings": c["Model Settings"], "Experiment": c["Experiment"], "Stat": c["Stat"],
                        "N": N, "E": E, "calls": N * E,
                        "ci_halfwidth": 1.96 * np.sqrt(v), "mde_paired": 2.8 * np.sqrt(2 * v),
                    }
                )
    return comp, pd.DataFrame(grid)


def recommend(grid: pd.DataFrame, target: float, quantile: float = 0.9) -> pd.DataFrame:
    """For each (N, E): the `quantile` of CI half-width across model × task × stat cells."""
    agg = grid.groupby(["N", "E", "calls"])["ci_halfwidth"].quantile(quantile).reset_index()
    agg["meets_target"] = agg["ci_halfwidth"] <= target
    return agg.sort_values(["calls", "ci_halfwidth"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("values", nargs="?", default=str(ROOT / "results" / "full"),
                    help="values_long.parquet, or a results folder (per-model subfolders are concatenated)")
    ap.add_argument("--target", type=float, default=0.25, help="CI half-width on mean ln error")
    ap.add_argument("--min-epochs", type=int, default=2, help="E>=2 keeps run-to-run consistency measurable")
    ap.add_argument("--out", default=str(ROOT / "results"))
    args = ap.parse_args()
    src = Path(args.values)
    long = pd.read_parquet(src) if src.is_file() else load_results(src, "values_long")
    comp, grid = analyze(long)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    comp.to_csv(out / "power_components.csv", index=False)
    grid.to_csv(out / "power_grid.csv", index=False)
    pd.set_option("display.width", 200)
    print("Variance components (ln % screen error):")
    print(comp.round(3).to_string(index=False))
    rec = recommend(grid, args.target)
    print(f"\n90th-percentile CI half-width across cells; target {args.target}:")
    print(rec.round(3).to_string(index=False))
    ok = rec[rec["meets_target"] & (rec["E"] >= args.min_epochs)]
    if len(ok):
        best = ok.sort_values(["calls", "E"]).iloc[0]
        print(f"\nRECOMMENDED: N={int(best.N)} figures, E={int(best.E)} epochs ({int(best.calls)} calls/model/task)")
    else:
        print("\nNo (N, E) in grid meets target; consider N > 50 or a looser target.")


if __name__ == "__main__":
    main()
