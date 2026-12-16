"""Benchmark-set selection for real figures (figextract.real_select); no real data needed."""

import numpy as np
import pandas as pd
from PIL import Image

from figextract.real_select import natural_key, palette_hist, palette_similarity, select


def _figs(n, exp="barplot_vertical_error_point", doi="d1", eb="SD"):
    return pd.DataFrame({"Figure": [f"{doi}-fig{i + 1}b" for i in range(n)], "DOI": doi, "Experiment": exp,
                         "Error Bar Type": eb, "png": ""})


def _hists(n, styles):
    """One-hot histograms: figure i gets colour bin styles[i]."""
    h = np.zeros((n, 216))
    h[np.arange(n), styles] = 1.0
    return h


def test_small_experiment_keeps_all():
    figs = _figs(30)  # exactly MAX_ALL: all kept even though every figure has the same style
    sel = select(figs, hists=_hists(30, [5] * 30))
    assert sel["Selected"].all()
    assert sel["Style Group Size"].eq(30).all()


def test_large_experiment_first_per_style():
    figs = _figs(31)
    styles = [5 if i % 2 == 0 else 9 for i in range(31)]
    sel = select(figs, hists=_hists(31, styles)).set_index("Figure")
    assert sel["Selected"].sum() == 2
    # natural order: fig1b (style 5) and fig2b (style 9) are first, not fig10b / fig11b
    assert sorted(sel.index[sel["Selected"]]) == ["d1-fig1b", "d1-fig2b"]
    assert sel.loc["d1-fig3b", "Reason"] == "same style as d1-fig1b"


def test_groups_never_span_papers_or_error_bar_types():
    figs = pd.concat([_figs(20, doi="d1"), _figs(11, doi="d2"), _figs(5, doi="d3", eb="SEM")], ignore_index=True)
    sel = select(figs, hists=_hists(len(figs), [5] * len(figs)))  # one palette everywhere
    assert sel["Selected"].sum() == 3  # one per (paper, error-bar type)


def test_palette_similarity_greyscale_figures_match():
    h = np.zeros((3, 216))
    h[2, 7] = 1.0
    s = palette_similarity(h)
    assert s[0, 1] == 1.0 and s[0, 2] == 0.0 and s[2, 2] == 1.0


def test_palette_hist_ignores_white_grey_black(tmp_path):
    a = np.full((50, 50, 3), 255, np.uint8)
    a[:10] = 128          # grey
    a[10:20] = 0          # black
    a[20:30] = (200, 30, 30)  # red: the only chromatic colour
    Image.fromarray(a).save(tmp_path / "f.png")
    h = palette_hist(tmp_path / "f.png")
    assert h.sum() == 1.0 and (h > 0).sum() == 1


def test_natural_key():
    names = ["x-fig10b", "x-fig2b", "x-figED1b", "x-fig1b"]
    assert sorted(names, key=natural_key) == ["x-fig1b", "x-fig2b", "x-fig10b", "x-figED1b"]


def test_missing_error_bar_type():
    figs = _figs(31, eb=None)  # figures without error bars have a blank Error Bar Type
    sel = select(figs, hists=_hists(31, [5] * 31))
    assert sel["Selected"].sum() == 1
