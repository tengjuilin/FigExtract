"""Shared setup and helpers for the meta-analysis notebooks in this folder.

Usage (first cell of each notebook):

    import meta_common as mc
    final_res_df = mc.load(RESULTS, PROMPT, EXPERIMENTS)
    from meta_common import LOCATION_STATS, meta_box, ...  # data-dependent names: import AFTER mc.load

`load` reads the benchmark export and sets the module-level data state (`final_res_df`, stat lists, plot-kind order,
error groups) that the helpers use. Importing the module applies the plot style. The state survives `%autoreload`
(a reload re-executes this file in the same module dict, and the state is read back from it).
Defines: `load`; boxplot helpers (`box_panels`, `meta_box`, `meta_box_by_experiment`, `pooled`, `meta_box_pooled`,
`stat_groups`, `screen_error_pools`, `group_box`, `model_scatter`, `pooled_summary`);
per-model grid helpers; `factor_contrasts()`; `load_usage()`, `err_per_task`, `err_per_model`, `model_level_table()`.
"""
import os
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.colors import to_rgba
from matplotlib.patches import Patch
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
QUARTILE_STATS: list[str] = globals().get("QUARTILE_STATS", [])
VALUE_GROUPS: dict[str, list[str]] = globals().get("VALUE_GROUPS", {})
KIND_ORDER: list[str] = globals().get("KIND_ORDER", [])
KIND_PALETTE: dict = globals().get("KIND_PALETTE", {})
ERR_GROUPS: dict[str, list[str]] = globals().get("ERR_GROUPS", {})
ERR_SETS: dict[str, list[str]] = globals().get("ERR_SETS", {})


def present(levels, column):
    """`levels` that occur in `column`, in the given order (unique() first: iterating ~10^5 strings is slow)."""
    seen = set(column.unique())
    return [lv for lv in levels if lv in seen]


def has(stat, metric="Percent Absolute Screen Error"):
    c = f"{stat} {metric}"
    return c in final_res_df and final_res_df[c].notna().any()


def load(results=RESULTS, prompt=PROMPT, experiments=EXPERIMENTS):
    """Load `final_res_df` for one prompt (optionally a subset of tasks) and set the data-dependent module names.

    results: benchmark export, one folder per model setting (results/full/<model>@<effort>/), all loaded and
    concatenated; a list of roots (e.g. [results/full, results/reasoning]) is concatenated too.
    """
    global RESULTS, PROMPT, EXPERIMENTS, final_res_df, LOCATION_STATS, SPREAD_STATS, ALL_STATS
    global CENTRAL_STATS, ERROR_STATS, QUARTILE_STATS, VALUE_GROUPS, KIND_ORDER, KIND_PALETTE, ERR_GROUPS, ERR_SETS
    RESULTS = Path(results) if isinstance(results, (str, Path)) else [Path(r) for r in results]
    PROMPT, EXPERIMENTS = prompt, experiments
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
    CENTRAL_STATS = LOCATION_STATS
    QUARTILE_STATS = [s for s in ["Q1", "Q3"] if has(s)]
    # log10 of |% screen error| and |% error| (export stores ln; mean over epochs of ln / ln 10 = mean of log10)
    for s in ALL_STATS + QUARTILE_STATS:
        for m in ("Percent Absolute Screen Error", "Percent Absolute Error"):
            df[f"{s} log10 {m}"] = df[f"{s} log {m}"] / np.log(10)
    ERROR_STATS = SPREAD_STATS + QUARTILE_STATS  # SD (bar/line/mean/point), Q1/Q3 (box/violin)
    VALUE_GROUPS = {"central": CENTRAL_STATS, "error": ERROR_STATS}
    KIND_ORDER = present(["bar", "line", "mean", "point", "box", "violin", "pie"], df["Plot Kind"])
    KIND_PALETTE = dict(zip(KIND_ORDER, sns.color_palette("tab10", len(KIND_ORDER))))
    ERR_GROUPS = {"location": LOCATION_STATS, **({"SD": SPREAD_STATS} if SPREAD_STATS else {})}
    ERR_SETS = ERR_GROUPS  # same grouping, name used by the cost / metadata analyses
    print(df["Experiment"].nunique(), "experiments;", df["Model Settings"].nunique(), "model settings;", ALL_STATS)
    return df


# ---------------------------------------------------------------- boxplot helpers
# |% error| and |% screen error| side by side on log x-axes (zeros cannot be shown on a log axis and are dropped)
ERR_METRICS = {"Percent Absolute Error": "|% error|", "Percent Absolute Screen Error": "|% screen error|"}
ERR_XLIM = (1e-3, 1e3)
AXIS_PALETTE = {"linear": "C0", "log": "C1"}  # axis type colours, used by every notebook

def style_err_ax(ax, xlabel):
    ax.set_xscale("log")
    ax.set_xlim(*ERR_XLIM)
    ax.axvline(1, color="k", lw=0.5, ls="--", zorder=0)  # 1 % error
    ax.set_xlabel(xlabel)

def quantile_boxplot(ax, d, x, order, hue=None, hue_order=None, palette=None, color="lightgray", whis=(5, 95),
                     width=0.8, alpha=0.5):
    """Horizontal boxes of `x` per Model Settings (rows in `order`, first at the top), dodged by `hue`.

    Same layout as sns.boxplot(showfliers=False, whis=whis), so a dodged sns.stripplot lines up on top. The quantiles
    come from one groupby and each hue level is drawn as one PolyCollection (boxes) + one LineCollection (whiskers,
    caps, medians) instead of ~6 artists per box: much faster with hundreds of boxes. alpha = box fill opacity.
    """
    keys = ["Model Settings", hue] if hue else ["Model Settings"]
    q = d.groupby(keys, observed=True)[x].quantile([whis[0] / 100, 0.25, 0.5, 0.75, whis[1] / 100]).unstack()
    levels = hue_order if hue else [None]
    colors = palette if isinstance(palette, dict) else dict(zip(levels, palette or [color] * len(levels)))
    colors = {lv: to_rgba(c, alpha) for lv, c in colors.items()}
    w = width / len(levels)
    h = 0.8 * w  # box height
    for j, level in enumerate(levels):
        rows = [(i, (model, level) if hue else model) for i, model in enumerate(order)]
        rows = [(i, key) for i, key in rows if key in q.index]
        if not rows:
            continue
        y = np.array([i for i, _ in rows]) + w * (j - (len(levels) - 1) / 2)
        lo, q1, med, q3, hi = q.loc[[key for _, key in rows]].to_numpy().T
        boxes = np.stack([np.c_[q1, y - h / 2], np.c_[q3, y - h / 2], np.c_[q3, y + h / 2], np.c_[q1, y + h / 2]], axis=1)
        segments = np.concatenate([
            np.stack([np.c_[lo, y], np.c_[q1, y]], axis=1),  # lower whisker
            np.stack([np.c_[q3, y], np.c_[hi, y]], axis=1),  # upper whisker
            np.stack([np.c_[lo, y - h / 4], np.c_[lo, y + h / 4]], axis=1),  # caps
            np.stack([np.c_[hi, y - h / 4], np.c_[hi, y + h / 4]], axis=1),
            np.stack([np.c_[med, y - h / 2], np.c_[med, y + h / 2]], axis=1),  # median
        ])
        ax.add_collection(PolyCollection(boxes, facecolors=colors[level], edgecolors="0.25", linewidths=1, zorder=2))
        ax.add_collection(LineCollection(segments, colors="0.25", linewidths=1, zorder=2))
    ax.autoscale_view()
    ax.set_yticks(range(len(order)), order)
    ax.set_ylim(len(order) - 0.5, -0.5)
    ax.set_ylabel("Model Settings")
    if hue:
        handles = [Patch(facecolor=colors[lv], edgecolor="0.25", label=lv) for lv in levels]
        ax.legend(handles=handles, title=hue)


def box_panels(d, order, title, hue=None, hue_order=None, palette=None, strip=True, legend_kw=None,
               box_h=0.06, row_pad=0.1, extra_h=1.0, min_row_h=0.32):
    """Two panels (|% error|, |% screen error|) of boxplots per Model Settings; d has columns named as ERR_METRICS.

    Height = models x max(min_row_h, row_pad + box_h x hue levels) + extra_h inches; min_row_h keeps the
    model labels from overlapping when there are only one or two boxes per model."""
    n_hue = len(hue_order) if hue else 1
    fig, axs = plt.subplots(1, 2, figsize=(14, len(order) * max(min_row_h, row_pad + box_h * n_hue) + extra_h), sharey=True)
    for ax, (m, label) in zip(axs, ERR_METRICS.items()):
        dm = d[d[m] > 0]
        quantile_boxplot(ax, dm, m, order, hue=hue, hue_order=hue_order, palette=palette)
        if hue and ax is not axs[-1]:
            ax.get_legend().remove()
        if ax is not axs[0]:
            ax.set_ylabel("")
        if strip:
            sk = {"hue": hue, "hue_order": hue_order, "palette": palette, "dodge": True} if hue else {"color": "C0"}
            # 20k points show the spread as well as 60k and draw ~2x faster
            sns.stripplot(data=dm.sample(min(len(dm), 20000), random_state=0), y="Model Settings", x=m, order=order,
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
    box_panels(d, order, stat, hue="Plot Kind", hue_order=present(KIND_ORDER, d["Plot Kind"]), palette=KIND_PALETTE)

def meta_box_by_experiment(stat, kind):
    """Itemized boxplots: one box per experiment within a plot kind."""
    d = (final_res_df[final_res_df["Plot Kind"] == kind]
         .rename(columns={f"{stat} {m}": m for m in ERR_METRICS}).dropna(subset=list(ERR_METRICS)))
    if d.empty:
        return
    order = d.groupby("Model Settings")["Percent Absolute Screen Error"].median().sort_values().index.tolist()
    exps = sorted(d["Experiment"].unique())
    box_panels(d, order, f"{stat}: {kind}", hue="Experiment", hue_order=exps, palette=sns.color_palette("husl", len(exps)),
               strip=False, legend_kw={"fontsize": 7, "title": None}, box_h=0.04, row_pad=0.25, extra_h=1.5)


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
    kinds = present(KIND_ORDER, d["Plot Kind"])
    box_panels(d, order, f"{title} ({', '.join(stats_)})", **({"hue": "Plot Kind", "hue_order": kinds, "palette": KIND_PALETTE} if by_kind
                                                            else {}))
    return d.groupby("Model Settings")[list(ERR_METRICS)].quantile([0.5, 0.95]).unstack().loc[order]

# stat groups as in the pooled boxplots (error = SD + Q1/Q3) and their strip-point colours
GROUP_COLORS = {"all": "k", "central": "C0", "error": "C1"}

def stat_groups():
    return {"all": CENTRAL_STATS + ERROR_STATS, "central": CENTRAL_STATS, "error": ERROR_STATS}

def screen_error_pools(metric="Percent Absolute Screen Error"):
    """{group: pooled long table, zeros dropped (log axis)} and per-model medians (columns all / central / error)."""
    data = {g: pooled(s) for g, s in stat_groups().items()}
    data = {g: d[d[metric] > 0] for g, d in data.items()}
    med = pd.DataFrame({g: d.groupby("Model Settings")[metric].median() for g, d in data.items()}).sort_values("all")
    return data, med

def group_box(ax, d, x, order, group, values=None, fmt="{:.3f}", side="right", label_size=10):
    """Boxes (5-95 % whiskers) + strip points of `x` per Model Settings in the stat group's colour; square panel.
    values: per-model numbers written at the `side` ("right" / "left") edge of each row, where the axis is empty."""
    quantile_boxplot(ax, d, x, order)
    sns.stripplot(data=d.sample(min(len(d), 20000), random_state=0), y="Model Settings", x=x, order=order,
                  color=GROUP_COLORS[group], alpha=0.15, size=2, legend=False, ax=ax)
    ax.set_box_aspect(1)
    if values is not None:
        xpos, ha = (0.98, "right") if side == "right" else (0.02, "left")
        for y, v in enumerate(values.loc[order]):
            ax.text(xpos, y, fmt.format(v), transform=ax.get_yaxis_transform(), ha=ha, va="center", fontsize=label_size,
                    bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.5}, zorder=4)  # readable over whiskers
    ax.set_title(f"{group.capitalize()} ({', '.join(stat_groups()[group])})")

def model_scatter(ax, x, y, xlabel, ylabel, title, parity=True, label_size=8, lim=None):
    """Log-log scatter of one point per model setting (x, y: Series indexed by Model Settings), labelled with short
    model names; `parity` draws y = x on square limits (`lim`, default data range x/÷ 1.5). Spearman rho goes in the
    title. Call once the layout is fixed."""
    ax.scatter(x, y, color="k", s=20, alpha=0.7, zorder=3)
    ax.set(xscale="log", yscale="log", xlabel=xlabel, ylabel=ylabel)
    if parity:
        lo, hi = lim or (min(x.min(), y.min()) / 1.5, max(x.max(), y.max()) * 1.5)
        ax.plot([lo, hi], [lo, hi], "k--", lw=0.5, zorder=0)
        ax.set(xlim=(lo, hi), ylim=(lo, hi), aspect="equal")
    else:
        ax.set_box_aspect(1)
    ax.set_title(f"{title} (Spearman ρ = {stats.spearmanr(x, y).statistic:.2f})")
    short = [n.split("/")[-1].replace(" (minimal)", "") for n in x.index]
    _place_labels(ax, x.values, y.values, short, label_size)

def _place_labels(ax, x, y, names, size, pad=0.03):
    """Label points without overlaps: each label goes beside its point (right or left, inside the axes) at the nearest
    height, above or below, where it hits no placed label (and, within 1.5 lines, no point); a gray leader line marks any moved
    label. Labels are placed top-down. Works in axes fractions, so call after the limits and aspect are final."""
    ax.autoscale_view()
    ax.apply_aspect()
    to_axes = ax.transData + ax.transAxes.inverted()
    pts = to_axes.transform(np.c_[x, y])
    box = ax.get_position()
    w_in, h_in = box.width * ax.figure.get_figwidth(), box.height * ax.figure.get_figheight()
    line = 1.25 * size / 72 / h_in  # label height, axes fraction
    r = 0.6 * line  # point marker half-width, axes fraction
    obstacles = [(px - r, px + r, py) for px, py in pts]
    placed = []  # (x0, x1, y) of placed labels
    clear = lambda x0, x1, ty, boxes: all(not (a < x1 and x0 < b and abs(ty - c) < line) for a, b, c in boxes)
    for i in np.argsort(-pts[:, 1]):
        px, py = pts[i]
        tw = 0.55 * size * len(names[i]) / 72 / w_in  # approximate text width, axes fraction
        sides = [x0 for x0 in (px + pad, px - pad - tw) if 0.01 < x0 and x0 + tw < 0.99] or [px + pad]
        # candidates by distance: same height first, then half-line steps up / down, right side before left.
        # Pass 1 avoids points and labels within 1.5 lines; pass 2 avoids only labels (may cover a point)
        steps = [0] + [s_ * k * line / 2 for k in range(1, 200) for s_ in (1, -1)]
        x0, ty = sides[0], py
        for boxes, n in ((obstacles + placed, 7), (placed, len(steps))):
            hit = next(((x0_, py + d) for d in steps[:n] for x0_ in sides
                        if 0.02 < py + d < 0.98 and clear(x0_, x0_ + tw, py + d, boxes)), None)
            if hit:
                x0, ty = hit
                break
        placed.append((x0, x0 + tw, ty))
        ax.text(x0, ty, names[i], transform=ax.transAxes, fontsize=size, va="center")
        if abs(ty - py) > 0.3 * line:
            ax.plot([px, x0 + (0 if x0 > px else tw)], [py, ty], transform=ax.transAxes, color="gray", lw=0.5,
                    alpha=0.7, zorder=1)

def pooled_summary(pdf=None, metric="Percent Absolute Screen Error"):
    """1 x 4 summary of `metric` per Model Settings: boxes for (a) all values, (b) central, (c) error (shared y, rows
    in median order of all), and (d) parity scatter of each model's median error-value vs central-value `metric`.
    Saves to `pdf` if given; returns the per-model medians (columns all / central / error)."""
    data, med = screen_error_pools(metric)
    order = med.index.tolist()
    label = ERR_METRICS[metric]
    # (a-c) packed tightly; an empty spacer column leaves room for the y label of (d)
    fig = plt.figure(figsize=(17, 4.5))
    gs = fig.add_gridspec(1, 5, width_ratios=[1, 1, 1, 0.2, 1], wspace=0.14, left=0, right=1, bottom=0, top=1)
    axs = [fig.add_subplot(gs[0, j]) for j in (0, 1, 2, 4)]
    for i, (ax, (g, d)) in enumerate(zip(axs, data.items())):
        group_box(ax, d, metric, order, g, med[g])
        style_err_ax(ax, label)
        if i:
            ax.sharey(axs[0])
            ax.tick_params(labelleft=False)
            ax.set_ylabel("")
    model_scatter(axs[3], med["central"], med["error"], f"Median {label}, central", f"Median {label}, error",
                  "Error vs central")
    if pdf:
        Path(pdf).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(pdf, bbox_inches="tight")
    plt.show()
    return med


# ---------------------------------------------------------------- per-model grids
def _tick_label(v):
    return f"{v:g}" if isinstance(v, (int, float)) else str(v)


def annotated_heatmap(ax, pv, vmin=0, vmax=1, cmap="viridis", fmt="{:.2f}", fontsize=7):
    """Annotated heatmap of a pivot table (first row at the bottom) drawn with imshow + text.

    ~10x faster than sns.heatmap(annot=True) for grids of small panels. Returns the image for a colorbar.
    """
    cm, values = plt.get_cmap(cmap), pv.to_numpy(float)
    im = ax.imshow(values, cmap=cm, vmin=vmin, vmax=vmax, origin="lower", aspect="auto")
    for (i, j), v in np.ndenumerate(values):
        if np.isfinite(v):
            r, g, b, _ = cm((v - vmin) / (vmax - vmin))
            dark = 0.299 * r + 0.587 * g + 0.114 * b < 0.5  # perceived luminance of the cell colour
            ax.text(j, i, fmt.format(v), ha="center", va="center", fontsize=fontsize, color="w" if dark else "k")
    ax.set_xticks(range(values.shape[1]), [_tick_label(c) for c in pv.columns])
    ax.set_yticks(range(values.shape[0]), [_tick_label(r) for r in pv.index])
    ax.set_xlabel(pv.columns.name or "")
    ax.set_ylabel(pv.index.name or "")
    return im


def per_model_sample(d, n=4000, seed=0):
    """At most n rows per model, so dense models do not dominate scatter/KDE plots."""
    return d.sample(frac=1, random_state=seed).groupby("Model Settings").head(n)

def model_grid(n, ncols=5, size=3.2, **kw):
    """Grid of n square panels (one per model), unused panels hidden."""
    nrows = int(np.ceil(n / ncols))
    fig, axs = plt.subplots(nrows, ncols, figsize=(size * ncols, size * nrows), squeeze=False, **kw)
    for ax in axs.flat[:n]:
        ax.set_box_aspect(1)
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
