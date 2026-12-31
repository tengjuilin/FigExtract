"""Which real figures enter the benchmark (user decision 2026-12-15, data/figures_real/CLAUDE.md).

Rule, per `Experiment`:
  1. at most `MAX_ALL` (30) figures: use all of them;
  2. more than `MAX_ALL`: group the figures into colour-style groups and use only the first figure of each.

Style groups are formed per paper: two figures of one paper, one Experiment and one `Error Bar Type` are in
the same style group when the cosine similarity of their colour histograms is >= `THRESHOLD` (0.95, strict);
groups are the connected components of that graph. "First" = first in natural order of the PNG stem
(fig2 before fig10, main figures before Extended Data).

Colour histogram (`palette_hist`): the PNG shrunk to at most 400 px, chromatic pixels only (max - min channel
> 40 and max channel > 40, i.e. not white, grey or black), 6 bins per RGB channel (216 bins), normalised.
Figures with no chromatic pixel (black and grey only) count as one palette.

Usage::

    uv run python -m figextract.real_select            # write data/figures_real/selection.csv and print the counts

`real_run` uses `selected_figures()` by default (pass `--all-figures` to run every figure); `real_export`
adds the column `Selected` from the same selection.
"""

from __future__ import annotations

import argparse
import re

import numpy as np
import pandas as pd
from PIL import Image
from scipy.sparse.csgraph import connected_components

from .real_tasks import REAL_DIR, load_figures

MAX_ALL = 30  # an Experiment with at most this many figures keeps all of them
THRESHOLD = 0.95  # cosine similarity of colour histograms: same style group at or above
STYLE_KEY = ["DOI", "Experiment", "Error Bar Type"]  # groups never span papers, Experiments or error-bar types
SELECTION_CSV = REAL_DIR / "selection.csv"

_THUMB, _CHROMA, _BRIGHT, _BIN = 400, 40, 40, 43  # 256 // 43 = 6 bins per channel


def palette_hist(png) -> np.ndarray:
    """Normalised 216-bin histogram of the figure's chromatic pixels (all zeros if it has none)."""
    im = Image.open(png).convert("RGB")
    im.thumbnail((_THUMB, _THUMB))
    a = np.asarray(im).reshape(-1, 3).astype(int)
    hi, lo = a.max(1), a.min(1)
    c = a[(hi - lo > _CHROMA) & (hi > _BRIGHT)] // _BIN
    h = np.bincount(c[:, 0] * 36 + c[:, 1] * 6 + c[:, 2], minlength=216).astype(float)
    return h / h.sum() if h.sum() else h


def palette_similarity(hists: np.ndarray) -> np.ndarray:
    """Cosine similarity between histograms; two figures without colour are identical (1.0)."""
    n = np.linalg.norm(hists, axis=1, keepdims=True)
    u = np.divide(hists, n, out=np.zeros_like(hists), where=n > 0)
    s = u @ u.T
    none = n[:, 0] == 0
    s[np.ix_(none, none)] = 1.0
    return s


def natural_key(s: str) -> list:
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", s)]


def select(figs: pd.DataFrame, max_all: int = MAX_ALL, threshold: float = THRESHOLD,
           hists: np.ndarray | None = None) -> pd.DataFrame:
    """One row per figure: `Figure`, `DOI`, `Experiment`, `Error Bar Type`, `Style Group`, `Style Group Size`,
    `Selected`, `Reason`. `figs` needs those columns and `png` (as `real_tasks.load_figures`)."""
    figs = figs.copy()
    figs["_order"] = figs["Figure"].map(natural_key)
    figs = figs.sort_values(["Experiment", "_order"], key=lambda c: c if c.name == "Experiment" else c.map(tuple))
    figs = figs.reset_index(drop=True)
    if hists is None:
        hists = np.stack([palette_hist(p) for p in figs["png"]])
    sim = palette_similarity(hists)
    key = figs[STYLE_KEY].fillna("none").astype(str).agg("|".join, axis=1).to_numpy(dtype=object)
    _, comp = connected_components((sim >= threshold) & (key[:, None] == key[None, :]), directed=False)
    figs["_comp"] = comp
    first = figs.groupby("_comp")["Figure"].transform("first")  # rows are already in natural order
    figs["Style Group"] = first
    figs["Style Group Size"] = figs.groupby("_comp")["Figure"].transform("size")
    n_exp = figs.groupby("Experiment")["Figure"].transform("size")
    small = n_exp <= max_all
    figs["Selected"] = small | (figs["Figure"] == first)
    figs["Reason"] = np.where(small, f"Experiment has <= {max_all} figures: all used",
                              np.where(figs["Selected"], "first of its style group",
                                       "same style as " + first))
    return figs[["Figure", "DOI", "Experiment", "Error Bar Type", "Style Group", "Style Group Size",
                 "Selected", "Reason"]]


def selected_figures(write: bool = True) -> pd.DataFrame:
    """The selection for the figures imported now (recomputed every call, so it follows new imports);
    written to `SELECTION_CSV` when `write`."""
    sel = select(load_figures())
    if write:
        sel.to_csv(SELECTION_CSV, index=False)
    return sel


def counts(sel: pd.DataFrame) -> pd.DataFrame:
    t = sel.groupby("Experiment").agg(figures=("Figure", "size"), selected=("Selected", "sum"),
                                      papers=("DOI", "nunique"))
    t["rule"] = np.where(t["figures"] <= MAX_ALL, "all", "1 per style")
    t = t.sort_values("figures", ascending=False)
    t.loc["TOTAL"] = [t["figures"].sum(), t["selected"].sum(), sel["DOI"].nunique(), ""]
    return t


def main() -> None:
    argparse.ArgumentParser(description=__doc__.split("\n")[0]).parse_args()
    sel = selected_figures()
    pd.set_option("display.width", 200)
    print(counts(sel).to_string())
    print(f"\nwrote {SELECTION_CSV}")


if __name__ == "__main__":
    main()
