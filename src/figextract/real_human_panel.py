"""Human-extraction panel for the real-figure benchmark: a short, priority-ordered list of benchmark figures.

Design (for a human with limited time):

- Candidates: figures in the benchmark set (`real_select`), so every model has answered them (paired comparison),
  with at most `MAX_VALUES` truth values (very long time courses excluded) and at least `MIN_KEPT` values kept by
  the 5 % rule (so the figure contributes to the headline metrics).
- Strata (`STRATA`): plot families, each with a target share of the panel. Within a stratum the order is random
  (seeded) and round-robin over papers, so papers are spread before any repeats.
- Priority order: strata interleaved by the D'Hondt sequence of their shares, so the panel (the first `N_CORE`
  figures of that order) is balanced across strata.
- Never chosen by model error: selecting on model answers would bias the human-vs-model comparison.

Usage::

    uv run python -m figextract.real_human_panel            # writes data/figures_real/human/{panel.csv, templates/, figures/}

Each template is the figure's truth table with the numbers blanked: group labels in figure order, then the
columns to fill: `Mean` and `Error Bar Top` (the drawn upper end of the error bar; SD = top − mean is computed
when scoring, as the truth defines it), or `Median`, `Q1`, `Q3`, or `Value`.
"""

from __future__ import annotations

import argparse
import shutil

import numpy as np
import pandas as pd

from .real_export import add_rule5
from .real_select import natural_key, selected_figures
from .real_tasks import REAL_DIR, load_figures, read_truth
from .specs import get_spec

HUMAN_DIR = REAL_DIR / "human"
SEED = 0
N_CORE = 40  # panel length (the 40 figures extracted in data/run_human_real)
MAX_VALUES = 60
MIN_KEPT = 4
SETUP_MIN, SEC_PER_VALUE = 1.5, 5.0  # rough digitizer time: axis calibration + one click per value

# stratum -> (share of the panel, test on figures.csv row)
STRATA = {
    "bar, simple":            (9, lambda r: r["Plot Kind"] == "bar" and r["Design"] == "simple" and r["Axis"] == "linear" and r["Orientation"] == "vertical" and r["Error Bars"]),
    "bar, complex":           (8, lambda r: r["Plot Kind"] == "bar" and r["Design"] == "complex" and r["Axis"] == "linear" and r["Orientation"] == "vertical" and r["Error Bars"]),
    "line":                   (6, lambda r: r["Plot Kind"] == "line" and r["Axis"] == "linear"),
    "mean":                   (5, lambda r: r["Plot Kind"] == "mean" and r["Axis"] == "linear"),
    "box / violin":           (4, lambda r: r["Plot Kind"] in ("box", "violin")),
    "log axis":               (4, lambda r: r["Axis"] == "log"),
    "horizontal or no error": (4, lambda r: r["Plot Kind"] == "bar" and r["Axis"] == "linear" and (r["Orientation"] == "horizontal" or not r["Error Bars"])),
}


def stratum(r) -> str | None:
    return next((s for s, (_, test) in STRATA.items() if test(r)), None)


def dhondt(shares: dict[str, int], n: int) -> list[str]:
    """Sequence of n stratum names in which every prefix is close to proportional to `shares`."""
    seats = dict.fromkeys(shares, 0)
    out = []
    for _ in range(n):
        s = max(shares, key=lambda k: shares[k] / (seats[k] + 1))
        seats[s] += 1
        out.append(s)
    return out


def _round_robin(df: pd.DataFrame, rng) -> pd.DataFrame:
    """Random order, then papers interleaved: each paper once before any paper twice."""
    df = df.sample(frac=1, random_state=rng)
    df = df.assign(_k=df.groupby("DOI").cumcount())
    return df.sort_values("_k", kind="stable").drop(columns="_k")


def candidates() -> pd.DataFrame:
    figs = load_figures()
    sel = selected_figures(write=False)
    figs = figs[figs["Figure"].isin(sel.loc[sel["Selected"], "Figure"])].copy()
    rows = []
    for _, r in figs.iterrows():
        spec = get_spec(r["Experiment"])
        t = read_truth(r["truth_csv"], spec)
        if "Group" in t:
            t = t.rename(columns={"Group": "Group X"}).assign(**{"Group Hue": ""})
        long = t.melt(id_vars=["Group X", "Group Hue"], value_vars=spec.stats, var_name="Stat",
                      value_name="Ground Truth").dropna(subset=["Ground Truth"])
        long = long.assign(Figure=r["Figure"], Axis=r["Axis"], **{"Axis Min": r["Axis Min"], "Axis Max": r["Axis Max"],
                                                                  "Annotated": 0.0})
        kept = int(add_rule5(long)["Rule5 Keep"].sum()) if spec.plot_kind != "pie" else len(long)
        rows.append({**r.to_dict(), "Groups": len(t), "Values": len(long), "Values Kept": kept,
                     "Stratum": stratum(r)})
    c = pd.DataFrame(rows)
    return c[(c["Values"] <= MAX_VALUES) & (c["Values Kept"] >= MIN_KEPT) & c["Stratum"].notna()]


def build_panel(n_core: int = N_CORE, seed: int = SEED) -> pd.DataFrame:
    c = candidates()
    rng = np.random.RandomState(seed)
    queues = {s: list(_round_robin(c[c["Stratum"] == s].sort_values("Figure", key=lambda x: x.map(natural_key)), rng)
                      .itertuples(index=False)) for s in STRATA}
    shares = {s: STRATA[s][0] for s in STRATA if queues[s]}
    order = []
    for s in dhondt(shares, sum(len(q) for q in queues.values()) * 2):
        if queues[s]:
            order.append(queues[s].pop(0))
        if not any(queues.values()):
            break
    p = pd.DataFrame(order, columns=c.columns)
    p.insert(0, "Rank", range(1, len(p) + 1))
    p = p.head(n_core)
    p.insert(1, "Role", "core")
    p["Est Minutes"] = (SETUP_MIN + p["Values"] * SEC_PER_VALUE / 60).round(1)
    p["Cum Minutes"] = p["Est Minutes"].cumsum().round(0)
    p["Cum Values Kept"] = p["Values Kept"].cumsum()
    return p


def template(r) -> pd.DataFrame:
    spec = get_spec(r["Experiment"])
    t = read_truth(r["truth_csv"], spec)[spec.group_columns]
    if set(spec.stats) == {"Mean", "SD"}:
        cols = ["Mean", "Error Bar Top"]
    else:
        cols = list(spec.stats)
    return t.assign(**dict.fromkeys(cols, ""))


def write(p: pd.DataFrame) -> None:
    (HUMAN_DIR / "templates").mkdir(parents=True, exist_ok=True)
    (HUMAN_DIR / "figures").mkdir(parents=True, exist_ok=True)
    for _, r in p.iterrows():
        stem = f"{r['Rank']:03d}_{r['Figure']}"
        template(r).to_csv(HUMAN_DIR / "templates" / f"{stem}.csv", index=False)
        shutil.copy(r["png"], HUMAN_DIR / "figures" / f"{stem}.png")
    keep = ["Rank", "Role", "Figure", "Stratum", "Experiment", "DOI", "Panel", "Error Bar Type", "Axis",
            "Groups", "Values", "Values Kept", "Est Minutes", "Cum Minutes", "Cum Values Kept"]
    p[keep].assign(**{"Start": "", "End": "", "Notes": ""}).to_csv(HUMAN_DIR / "panel.csv", index=False)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--n-core", type=int, default=N_CORE)
    args = ap.parse_args()
    p = build_panel(args.n_core)
    if HUMAN_DIR.exists():
        shutil.rmtree(HUMAN_DIR / "templates", ignore_errors=True)
        shutil.rmtree(HUMAN_DIR / "figures", ignore_errors=True)
    write(p)
    core = p[p["Role"] == "core"]
    print(core.groupby("Stratum").agg(figures=("Figure", "size"), papers=("DOI", "nunique"),
                                       values=("Values", "sum"), kept=("Values Kept", "sum")).to_string())
    print(f"\ncore: {len(core)} figures, {core['DOI'].nunique()} papers, {core['Values'].sum()} values "
          f"({core['Values Kept'].sum()} kept by the 5 % rule), ~{core['Est Minutes'].sum():.0f} min")
    for n in (10, 20, 30, 40):
        h = core.head(n)
        print(f"  first {n:2d}: {h['Values Kept'].sum():4d} kept values, ~{h['Est Minutes'].sum():3.0f} min, "
              f"{h['Stratum'].nunique()} strata, {h['DOI'].nunique()} papers")
    print(f"wrote {HUMAN_DIR}/panel.csv, templates/, figures/ ({len(p)} figures)")


if __name__ == "__main__":
    main()
