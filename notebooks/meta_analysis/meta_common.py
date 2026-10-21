"""Shared setup and helpers for the meta-analysis notebooks in this folder.

Usage (first cell of each notebook):

    import meta_common as mc
    final_res_df = mc.load(RESULTS, PROMPT, EXPERIMENTS)
    from meta_common import LOCATION_STATS, meta_box, ...  # data-dependent names: import AFTER mc.load

`load` reads the benchmark export and sets the module-level data state (`final_res_df`, stat lists, plot-kind order,
error groups) that the helpers use. Importing the module applies the plot style. The state survives `%autoreload`
(a reload re-executes this file in the same module dict, and the state is read back from it).
Defines: `load`; boxplot helpers (`box_panels`, `meta_box`, `meta_box_by_experiment`, `pooled`, `meta_box_pooled`);
per-model grid helpers; `factor_contrasts()`; `load_usage()`, `err_per_task`, `err_per_model`, `model_level_table()`.
"""
import os
import warnings
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from adjustText import adjust_text  # repel scatter labels
from scipy import stats

# plot settings
plt.rcParams.update(
    {
        "font.family": "Arial",  # Times New Roman, Calibri
        "font.weight": "normal",
        "mathtext.fontset": "stixsans",
        "font.size": 14,
        "lines.linewidth": 1,
        "axes.linewidth": 1,
        "axes.spines.top": True,
        "axes.spines.right": True,
        "axes.titleweight": "normal",
        "axes.titlesize": 14,
        "axes.labelweight": "normal",
        "xtick.major.size": 5,
        "xtick.major.width": 1,
        "ytick.major.size": 5,
        "ytick.major.width": 1,
        "figure.labelsize": 14,
        "figure.dpi": 80,
        "savefig.dpi": 300,
        "legend.framealpha": 1,
        "legend.edgecolor": "black",
        "legend.fancybox": False,
        "legend.fontsize": 12,
    }
)
try:
    from IPython import get_ipython

    get_ipython().run_line_magic("config", "InlineBackend.figure_format = 'retina'")
    get_ipython().run_line_magic("matplotlib", "inline")
except AttributeError:  # not running under IPython
    pass
warnings.filterwarnings("ignore", message="Glyph|findfont")

# ---------------------------------------------------------------- data
from figextract.export import FACTOR_COLS, factors, load_results
from figextract.specs import get_spec

# data state, set by load(); globals().get keeps it across %autoreload
RESULTS: Path = globals().get("RESULTS", Path(os.environ.get("FIGEXTRACT_RESULTS", "../../results/full")))
PROMPT: str = globals().get("PROMPT", "v1_unified")
EXPERIMENTS: list[str] | None = globals().get("EXPERIMENTS")
final_res_df: pd.DataFrame = globals().get("final_res_df", pd.DataFrame())
LOCATION_STATS: list[str] = globals().get("LOCATION_STATS", [])
SPREAD_STATS: list[str] = globals().get("SPREAD_STATS", [])
ALL_STATS: list[str] = globals().get("ALL_STATS", [])
CENTRAL_STATS: list[str] = globals().get("CENTRAL_STATS", [])
ERROR_STATS: list[str] = globals().get("ERROR_STATS", [])
VALUE_GROUPS: dict[str, list[str]] = globals().get("VALUE_GROUPS", {})
KIND_ORDER: list[str] = globals().get("KIND_ORDER", [])
KIND_PALETTE: dict = globals().get("KIND_PALETTE", {})
ERR_GROUPS: dict[str, list[str]] = globals().get("ERR_GROUPS", {})
ERR_SETS: dict[str, list[str]] = globals().get("ERR_SETS", {})


def has(stat, metric="Percent Absolute Screen Error"):
    c = f"{stat} {metric}"
    return c in final_res_df and final_res_df[c].notna().any()


def load(results=RESULTS, prompt=PROMPT, experiments=EXPERIMENTS):
    """Load `final_res_df` for one prompt (optionally a subset of tasks) and set the data-dependent module names.

    results: benchmark export, one folder per model (results/full/<model>/), all loaded and concatenated.
    """
    global RESULTS, PROMPT, EXPERIMENTS, final_res_df, LOCATION_STATS, SPREAD_STATS, ALL_STATS
    global CENTRAL_STATS, ERROR_STATS, VALUE_GROUPS, KIND_ORDER, KIND_PALETTE, ERR_GROUPS, ERR_SETS
    RESULTS, PROMPT, EXPERIMENTS = Path(results), prompt, experiments
    df = load_results(RESULTS, "final_res_df")
    df = df[df["Prompt"] == PROMPT].replace([np.inf, -np.inf], np.nan).reset_index(drop=True)
    if EXPERIMENTS:
        df = df[df["Experiment"].isin(EXPERIMENTS)].reset_index(drop=True)
    assert len(df), f"No rows for PROMPT={PROMPT!r} in {RESULTS}"
    # factorial design factors (older exports lack them; derive from the task registry)
    if not set(FACTOR_COLS) <= set(df.columns):
        f = pd.DataFrame([{"Experiment": e, **factors(get_spec(e))} for e in df["Experiment"].unique()])
        df = df.drop(columns=[c for c in FACTOR_COLS if c in df]).merge(f, on="Experiment")
    final_res_df = df

    LOCATION_STATS = [s for s in ["Mean", "Median", "Value"] if has(s)]
    SPREAD_STATS = [s for s in ["SD"] if has(s)]
    ALL_STATS = LOCATION_STATS + SPREAD_STATS
    # log10 of |% screen error| (export stores ln; mean over epochs of ln / ln 10 = mean of log10)
    for s in ALL_STATS:
        df[f"{s} log10 Percent Absolute Screen Error"] = df[f"{s} log Percent Absolute Screen Error"] / np.log(10)
    CENTRAL_STATS = LOCATION_STATS
    ERROR_STATS = SPREAD_STATS + [s for s in ["Q1", "Q3"] if has(s)]  # SD (bar/line/mean/point), Q1/Q3 (box/violin)
    VALUE_GROUPS = {"central": CENTRAL_STATS, "error": ERROR_STATS}
    KIND_ORDER = [k for k in ["bar", "line", "mean", "point", "box", "violin", "pie"] if k in set(df["Plot Kind"])]
    KIND_PALETTE = dict(zip(KIND_ORDER, sns.color_palette("tab10", len(KIND_ORDER))))
    ERR_GROUPS = {"location": LOCATION_STATS, **({"SD": SPREAD_STATS} if SPREAD_STATS else {})}
    ERR_SETS = ERR_GROUPS  # same grouping, name used by the cost / metadata analyses
    print(df["Experiment"].nunique(), "experiments;", df["Model Settings"].nunique(), "model settings;", ALL_STATS)
    return df


# ---------------------------------------------------------------- boxplot helpers
# |% error| and |% screen error| side by side on log x-axes (zeros cannot be shown on a log axis and are dropped)
ERR_METRICS = {"Percent Absolute Error": "|% error|", "Percent Absolute Screen Error": "|% screen error|"}
ERR_XLIM = (1e-3, 1e3)

def style_err_ax(ax, xlabel):
    ax.set_xscale("log")
    ax.set_xlim(*ERR_XLIM)
    for v in (0.25, 1):
        ax.axvline(v, color="k", lw=0.5, ls="--")
    ax.set_xlabel(xlabel)

def box_panels(d, order, title, hue=None, hue_order=None, palette=None, strip=True, legend_kw=None,
               box_h=0.06, row_pad=0.1, extra_h=1.0):
    """Two panels (|% error|, |% screen error|) of boxplots per Model Settings; d has columns named as ERR_METRICS.

    Height = models x (row_pad + box_h x hue levels) + extra_h inches."""
    kw = dict(hue=hue, hue_order=hue_order, palette=palette) if hue else dict(color="lightgray")
    n_hue = len(hue_order) if hue else 1
    fig, axs = plt.subplots(1, 2, figsize=(14, len(order) * (row_pad + box_h * n_hue) + extra_h), sharey=True)
    for ax, (m, label) in zip(axs, ERR_METRICS.items()):
        dm = d[d[m] > 0]
        sns.boxplot(data=dm, y="Model Settings", x=m, order=order, showfliers=False, whis=(5, 95), ax=ax,
                    legend=ax is axs[-1], **kw)
        if strip:
            sk = dict(hue=hue, hue_order=hue_order, palette=palette, dodge=True) if hue else dict(color="C0")
            sns.stripplot(data=dm.sample(min(len(dm), 60000), random_state=0), y="Model Settings", x=m, order=order,
                          alpha=0.15, size=2, legend=False, ax=ax, **sk)
        style_err_ax(ax, label)
    if hue:
        sns.move_legend(axs[-1], loc="upper left", bbox_to_anchor=(1.02, 1.02), **(legend_kw or {}))
    fig.suptitle(title)
    plt.tight_layout()
    plt.show()

def meta_box(stat):
    d = final_res_df.rename(columns={f"{stat} {m}": m for m in ERR_METRICS}).dropna(subset=list(ERR_METRICS))
    order = d.groupby("Model Settings")["Percent Absolute Screen Error"].median().sort_values().index.tolist()
    box_panels(d, order, stat, hue="Plot Kind", hue_order=[k for k in KIND_ORDER if k in set(d["Plot Kind"])], palette=KIND_PALETTE)

def meta_box_by_experiment(stat, kind):
    """Itemized boxplots: one box per experiment within a plot kind."""
    d = (final_res_df[final_res_df["Plot Kind"] == kind]
         .rename(columns={f"{stat} {m}": m for m in ERR_METRICS}).dropna(subset=list(ERR_METRICS)))
    if d.empty:
        return
    order = d.groupby("Model Settings")["Percent Absolute Screen Error"].median().sort_values().index.tolist()
    exps = sorted(d["Experiment"].unique())
    box_panels(d, order, f"{stat}: {kind}", hue="Experiment", hue_order=exps, palette=sns.color_palette("husl", len(exps)),
               strip=False, legend_kw=dict(fontsize=7, title=None), box_h=0.04, row_pad=0.25, extra_h=1.5)


def pooled(stats_, extra=()):
    """Long table over `stats_`: one row per (sample row, stat) with |% error|, |% screen error| (+ `extra` metrics)."""
    metrics = [*ERR_METRICS, *extra]
    parts = []
    for s in stats_:
        cols = {f"{s} {m}": m for m in metrics}
        parts.append(final_res_df[["Model Settings", "Plot Kind", "Experiment", "Axis", *cols]].rename(columns=cols).assign(Stat=s))
    return pd.concat(parts, ignore_index=True).dropna(subset=list(ERR_METRICS))

def meta_box_pooled(stats_, title, by_kind=True):
    """|% error| and |% screen error| pooled over `stats_` per Model Settings, optionally split by plot kind."""
    d = pooled(stats_)
    order = d.groupby("Model Settings")["Percent Absolute Screen Error"].median().sort_values().index.tolist()
    kinds = [k for k in KIND_ORDER if k in set(d["Plot Kind"])]
    box_panels(d, order, f"{title} ({', '.join(stats_)})", **(dict(hue="Plot Kind", hue_order=kinds, palette=KIND_PALETTE) if by_kind
                                                            else {}))
    return d.groupby("Model Settings")[list(ERR_METRICS)].quantile([0.5, 0.95]).unstack().loc[order]


# ---------------------------------------------------------------- per-model grids
def per_model_sample(d, n=4000, seed=0):
    """At most n rows per model, so dense models do not dominate scatter/KDE plots."""
    return d.sample(frac=1, random_state=seed).groupby("Model Settings").head(n)

def model_grid(n, ncols=5, size=3.2, **kw):
    nrows = int(np.ceil(n / ncols))
    fig, axs = plt.subplots(nrows, ncols, figsize=(size * ncols, size * nrows), squeeze=False, **kw)
    for ax in axs.flat[n:]:
        ax.axis("off")
    return fig, list(axs.flat)  # list: indexing a flatiter moves its iteration position


# ---------------------------------------------------------------- within-model factor contrasts
# reference -> comparison level per factor (difference = comparison − reference)
CONTRASTS = {"Orientation": ("vertical", "horizontal"), "Error Bars": (False, True), "Raw Points": (False, True),
             "Design": ("simple", "complex"), "Axis": ("linear", "log")}
CONTRAST_LABELS = {f: f"{f}\n{c} vs {r}" for f, (r, c) in CONTRASTS.items()}
DIFF_KINDS = {"absolute": "abs diff (% screen pts)", "relative": "rel diff (%)", "fold": "fold (×)"}
ALL_MODELS = "all models"
rng = np.random.default_rng(0)

def task_errors(stats_list):
    cols = [f"{s} Percent Absolute Screen Error" for s in stats_list]
    return (final_res_df.melt(id_vars=["Model Settings", "Experiment", *FACTOR_COLS], value_vars=cols)
            .dropna(subset=["value"]).groupby(["Model Settings", "Experiment", *FACTOR_COLS])["value"].median()
            .rename("err").reset_index())

def matched_pairs(te, f):
    ref, cmp = CONTRASTS[f]
    keys = ["Model Settings", *[c for c in FACTOR_COLS if c != f]]
    j = pd.concat({"ref": te[te[f] == ref].set_index(keys)["err"], "cmp": te[te[f] == cmp].set_index(keys)["err"]}, axis=1)
    j = j.dropna().reset_index()
    j = j[(j["ref"] > 0) & (j["cmp"] > 0)]
    return j.assign(absolute=j["cmp"] - j["ref"], relative=100 * (j["cmp"] - j["ref"]) / j["ref"],
                    log_fold=np.log10(j["cmp"] / j["ref"]))

def summarize(v, kind, n_boot=2000):
    # median for abs/rel; geometric mean for fold (v = log10 ratios); bootstrap CI over pairs
    stat = (lambda a: np.mean(a, axis=-1)) if kind == "fold" else (lambda a: np.median(a, axis=-1))
    boot = stat(v[rng.integers(0, len(v), (n_boot, len(v)))])
    est, (lo, hi) = stat(v), np.percentile(boot, [2.5, 97.5])
    p = stats.wilcoxon(v).pvalue if len(v) >= 5 and np.any(v != 0) else np.nan
    if kind == "fold":
        est, lo, hi = 10 ** est, 10 ** lo, 10 ** hi
    null = 1 if kind == "fold" else 0
    return {"estimate": est, "ci_lo": lo, "ci_hi": hi, "p_wilcoxon": p, "sig": bool(lo > null or hi < null)}


def factor_contrasts():
    """Within-model matched-pair contrasts for every factor -> (contrast_df, model_order). See 03_tasks_and_factors."""
    rows = []
    for eg, sl in ERR_GROUPS.items():
        te = task_errors(sl)
        for f in CONTRASTS:
            pr = matched_pairs(te, f)
            for model, d in [(ALL_MODELS, pr), *pr.groupby("Model Settings")]:
                for kind in DIFF_KINDS:
                    v = d["log_fold" if kind == "fold" else kind].to_numpy()
                    if len(v):
                        rows.append({"error": eg, "factor": f, "Model Settings": model, "diff": kind, "n_pairs": len(v),
                                     **summarize(v, kind)})
    contrast_df = pd.DataFrame(rows)
    # model order: overall median location error (best first), pooled row on top
    model_order = [ALL_MODELS] + (
        final_res_df.melt(id_vars=["Model Settings"], value_vars=[f"{s} Percent Absolute Screen Error" for s in LOCATION_STATS])
        .groupby("Model Settings")["value"].median().sort_values().index.tolist())
    return contrast_df, model_order


# ---------------------------------------------------------------- cost, tokens, model-level error
def load_usage():
    """Per-sample usage, cache hits excluded -> (usage_df, per_task, cost_df, tok_df); models in cost order."""
    usage_df = load_results(RESULTS, "samples")
    usage_df = usage_df[usage_df["Prompt"] == PROMPT]
    if "cache_hit" in usage_df:
        usage_df = usage_df[~usage_df["cache_hit"].astype(bool)]
    if EXPERIMENTS:
        usage_df = usage_df[usage_df["Experiment"].isin(EXPERIMENTS)]
    usage_df = usage_df.assign(
        total_tokens=usage_df["input_tokens"] + usage_df["output_tokens"],  # output_tokens includes reasoning
        answer_tokens=usage_df["output_tokens"] - usage_df["reasoning_tokens"].fillna(0),
    )

    # one row per (Model Settings, Experiment): totals over that task's figures
    per_task = (
        usage_df.groupby(["Model Settings", "Experiment", "Plot Kind"])
        .agg(cost=("cost", "sum"), total_tokens=("total_tokens", "sum"), input_tokens=("input_tokens", "sum"),
             output_tokens=("output_tokens", "sum"), reasoning_tokens=("reasoning_tokens", "sum"), n_figures=("cost", "size"))
        .reset_index()
    )
    cost_df = (
        usage_df.groupby("Model Settings")
        .agg(total_cost=("cost", "sum"), cost_per_figure=("cost", "mean"), median_cost_per_figure=("cost", "median"),
             n_figures=("cost", "size"), n_tasks=("Experiment", "nunique"))
        .assign(cost_per_task=lambda d: per_task.groupby("Model Settings")["cost"].mean())
        .sort_values("total_cost")
    )
    tok_df = (
        usage_df.groupby("Model Settings")
        .agg(total_tokens=("total_tokens", "sum"), input_per_figure=("input_tokens", "mean"),
             output_per_figure=("output_tokens", "mean"), reasoning_per_figure=("reasoning_tokens", "mean"),
             answer_per_figure=("answer_tokens", "mean"), median_output_per_figure=("output_tokens", "median"))
        .assign(tokens_per_task=lambda d: per_task.groupby("Model Settings")["total_tokens"].mean(),
                usd_per_mtok=lambda d: 1e6 * cost_df["total_cost"] / d["total_tokens"])
        .loc[cost_df.index]
    )
    return usage_df, per_task, cost_df, tok_df


def err_per_task(stats_list):
    cols = [f"{s} Percent Absolute Screen Error" for s in stats_list]
    return (final_res_df.melt(id_vars=["Model Settings", "Experiment"], value_vars=cols)
            .dropna(subset=["value"]).groupby(["Model Settings", "Experiment"])["value"].median())

def err_per_model(stats_list):
    cols = [f"{s} Percent Absolute Screen Error" for s in stats_list]
    return final_res_df.melt(id_vars=["Model Settings"], value_vars=cols).dropna(subset=["value"]).groupby("Model Settings")["value"].median()

def model_level_table(cost_df, tok_df):
    """One row per model: total / per-task cost and tokens, and median error per ERR_SETS group (err_<name>)."""
    model_level = pd.DataFrame({"total_cost": cost_df["total_cost"], "total_tokens": tok_df["total_tokens"],
                                "cost_per_task": cost_df["cost_per_task"], "tokens_per_task": tok_df["tokens_per_task"]})
    for name, sl in ERR_SETS.items():
        model_level[f"err_{name}"] = err_per_model(sl)
    return model_level
