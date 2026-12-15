"""Figure renderers. Styling and seaborn calls are ported from ``archive/*/figure-generation.ipynb``."""

from __future__ import annotations

import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from .specs import TaskSpec
from .style import BASELINE, FigureStyle

RC_PARAMS = {
    "font.family": "Arial",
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
    "figure.dpi": 80,
    "savefig.dpi": 300,
    "legend.framealpha": 1,
    "legend.edgecolor": "black",
    "legend.fancybox": False,
    "legend.fontsize": 12,
}
X_LABEL = "Quantity being measured on x axis"
Y_LABEL = "Quantity being measured on y axis"


def _xy(spec: TaskSpec) -> dict:
    """seaborn x/y/orient kwargs for categorical column x1 and value column y."""
    if spec.orientation == "horizontal":
        return {"x": "y", "y": "x1", "orient": "h"}
    return {"x": "x1", "y": "y", "orient": "v"}


def _hue(spec: TaskSpec) -> dict:
    return {"hue": "x2"} if spec.design == "complex" else {}


def _colors(spec: TaskSpec, style: FigureStyle) -> list:
    """Palette colors, one per hue level (or per group for single-hue designs); [] = library defaults."""
    if not style.palette:
        return []
    return sns.color_palette(style.palette, spec.n_x2 if spec.design == "complex" else spec.n_x1)


def _color_kw(spec: TaskSpec, style: FigureStyle) -> dict:
    """seaborn color kwargs: palette for hue designs, first palette color otherwise."""
    if not style.palette:
        return {}
    return {"palette": style.palette} if spec.design == "complex" else {"color": _colors(spec, style)[0]}


def _swarm(spec: TaskSpec, raw: pd.DataFrame, ax, style: FigureStyle = BASELINE) -> None:
    size = (2 if spec.plot_kind == "violin" else 4) * style.marker_scale
    sns.swarmplot(
        data=raw, **_xy(spec), **_hue(spec),
        dodge=spec.design == "complex",
        size=size, marker=style.marker, color="k", edgecolor="w", linewidth=0.5, legend=False, ax=ax,
    )


def _simple(spec: TaskSpec, raw: pd.DataFrame, ax, style: FigureStyle = BASELINE) -> None:
    x, y = raw["Group"].tolist(), raw["value"].to_numpy()
    horizontal = spec.orientation == "horizontal"
    colors = _colors(spec, style)
    ckw = {"color": colors[0]} if colors else {}
    if spec.plot_kind == "bar":
        (ax.barh if horizontal else ax.bar)(x, y, **ckw)
    elif spec.plot_kind == "line":
        ax.plot(*((y, x) if horizontal else (x, y)), marker=style.marker, markersize=6 * style.marker_scale, **ckw)
    elif spec.plot_kind == "point":  # = point replicate
        ax.plot(*((y, x) if horizontal else (x, y)), marker=style.marker, markersize=4 * style.marker_scale,
                linestyle="none", **ckw)
    elif spec.plot_kind == "pie":
        ax.pie(y, labels=x, **({"colors": colors} if colors else {}))
    else:
        raise ValueError(f"simple design not supported for {spec.plot_kind}")
    if horizontal:
        ax.invert_yaxis()  # group A on top, as seaborn draws categorical y axes


def _line(spec: TaskSpec, raw: pd.DataFrame, ax, style: FigureStyle = BASELINE) -> None:
    """Reconstructed lineplot: lines through group means with SD error bars.

    Drawn manually so hue lines use the same dodge offsets as seaborn's swarmplot(dodge=True)
    (width 0.8 split across hue levels) and the overlaid points line up with their line.
    """
    import numpy as np

    hues = spec.x2_labels() if spec.design == "complex" else [None]
    width = 0.8
    offsets = (np.arange(len(hues)) + 0.5) * width / len(hues) - width / 2 if len(hues) > 1 else [0.0]
    pos = np.arange(spec.n_x1)
    colors = _colors(spec, style)
    for k, (h, off) in enumerate(zip(hues, offsets)):
        sub = raw if h is None else raw[raw["x2"] == h]
        g = sub.groupby("x1")["y"]
        m, s = g.mean().reindex(spec.x1_labels()), g.std().reindex(spec.x1_labels())
        s = s if spec.error else None
        kw = {"fmt": f"-{style.marker}", "capsize": 4, "elinewidth": 1.1, "markersize": 5 * style.marker_scale, "label": h, "zorder": 5}
        if colors:
            kw["color"] = colors[k]
        if spec.orientation == "horizontal":
            ax.errorbar(m, pos + off, xerr=s, **kw)
        else:
            ax.errorbar(pos + off, m, yerr=s, **kw)
    if spec.orientation == "horizontal":
        ax.set_yticks(pos, spec.x1_labels())
        ax.set_ylim(spec.n_x1 - 0.5, -0.5)
    else:
        ax.set_xticks(pos, spec.x1_labels())
        ax.set_xlim(-0.5, spec.n_x1 - 0.5)
    if spec.design == "complex":
        ax.legend()


def _replicate(spec: TaskSpec, raw: pd.DataFrame, ax, style: FigureStyle = BASELINE) -> None:
    xy, hue = _xy(spec), {**_hue(spec), **_color_kw(spec, style)}
    complex_ = spec.design == "complex"
    kind = spec.plot_kind
    errorbar = "sd" if spec.error else None
    if kind == "bar":
        sns.barplot(
            data=raw, **xy, **hue, errorbar=errorbar, capsize=0.25, linewidth=0.5,
            err_kws={"lw": 1.1}, ax=ax,
        )
    elif kind == "mean":
        sns.pointplot(
            data=raw, **xy, **hue, errorbar="sd", capsize=0.1, linewidth=1.5, linestyle="",
            marker="|" if spec.orientation == "horizontal" else "_", markersize=20 * style.marker_scale, zorder=10,
            dodge=0.5 if complex_ else False, err_kws={"lw": 1.1}, ax=ax,
        )
    elif kind == "point":
        sns.pointplot(
            data=raw, **xy, **hue, errorbar=errorbar, capsize=0.1, linewidth=0, linestyle="-",
            marker=style.marker, markersize=4 * style.marker_scale, zorder=10, dodge=0, err_kws={"lw": 1.1}, ax=ax,
        )
    elif kind == "line":
        _line(spec, raw, ax, style)
    elif kind == "box":
        sns.boxplot(data=raw, **xy, **hue, showfliers=False, zorder=0, ax=ax)
    elif kind == "violin":
        # log axes: cut=0 (default KDE tails would extend to <= 0) and equal widths (with equal
        # areas in data units, high-valued groups shrink to hairlines once the axis is log)
        cut = {"cut": 0, "density_norm": "width"} if spec.yscale == "log" else {}
        sns.violinplot(data=raw, **xy, **hue, inner="quart", alpha=0.75, zorder=0, ax=ax, **cut)
    else:
        raise ValueError(kind)


def render(spec: TaskSpec, raw: pd.DataFrame, path: Path | str, style: FigureStyle = BASELINE) -> None:
    """Draw one figure and save it. `spec` must already carry the style's group counts (`style.apply`)."""
    with plt.rc_context(RC_PARAMS):
        fig, _ = draw(spec, raw, style)
        # strip version metadata so PNG bytes are reproducible
        fig.savefig(path, dpi=style.dpi, metadata={"Software": None})
        plt.close(fig)


def draw(spec: TaskSpec, raw: pd.DataFrame, style: FigureStyle = BASELINE) -> tuple[plt.Figure, plt.Axes]:
    """Draw one figure as `render` saves it and return (fig, ax), e.g. to overlay values in data coordinates."""
    with plt.rc_context(RC_PARAMS), warnings.catch_warnings():
        warnings.simplefilter("ignore")  # swarmplot overlap warnings
        complex_ = spec.design == "complex"
        figsize = style.figsize or tuple(s * style.fig_scale for s in ((6, 5) if complex_ else (5, 5)))
        fig, ax = plt.subplots(figsize=figsize)
        if spec.design == "simple":
            _simple(spec, raw, ax, style)
        else:
            _replicate(spec, raw, ax, style)
        if spec.plot_kind != "pie":
            # scale is set AFTER the aggregate plot so seaborn computes arithmetic mean ± SD and
            # linear quartiles (with a log axis already in place it aggregates in log space)
            lim = (spec.axis_min, spec.axis_max)
            if spec.orientation == "horizontal":
                ax.set_xscale(spec.yscale)
                ax.set_xlim(*lim)
            else:
                ax.set_yscale(spec.yscale)
                ax.set_ylim(*lim)
            ax.set_xlabel(X_LABEL)
            ax.set_ylabel(Y_LABEL)
        if spec.points:
            # after the scale: swarm layout is computed in screen space
            _swarm(spec, raw, ax, style)
        ax.set_box_aspect(1)
        if complex_:
            sns.move_legend(ax, loc="upper left", bbox_to_anchor=(1.02, 1.02), title="Hue")
        plt.tight_layout()
    return fig, ax
