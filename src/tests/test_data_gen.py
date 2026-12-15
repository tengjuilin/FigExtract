import numpy as np
import pandas as pd
import pytest
from matplotlib import cbook

from figextract.data_gen import make_data
from figextract.specs import TASKS, get_spec
from figextract.style import FigureStyle


def test_deterministic():
    for name in ("barplot_vertical", "violinplot_vertical_error_point_complex_log", "pie"):
        a, b = make_data(get_spec(name), 7), make_data(get_spec(name), 7)
        pd.testing.assert_frame_equal(a[1], b[1])
        pd.testing.assert_frame_equal(a[0], b[0])


def test_same_seed_pairs_across_plot_kinds():
    """Tasks that differ only in plot kind / orientation / error / points (same design and axis) share raw data,
    which the paired cross-chart comparisons rely on."""
    groups: dict = {}
    for s in TASKS.values():
        if s.design == "simple" or s.plot_kind == "point":  # point-complex has 5 groups (own data)
            continue
        groups.setdefault((s.design, s.yscale), []).append(s)
    for specs in groups.values():
        ref = make_data(specs[0], 4)[0]
        for s in specs[1:]:
            pd.testing.assert_frame_equal(make_data(s, 4)[0], ref)


def test_different_figures_differ():
    spec = get_spec("barplot_vertical_error")
    assert not make_data(spec, 0)[1]["Mean"].equals(make_data(spec, 1)[1]["Mean"])


@pytest.mark.parametrize("name", ["boxplot_vertical_error_point", "violinplot_horizontal_error_complex_log"])
def test_quartiles_match_matplotlib_boxplot(name):
    spec = get_spec(name)
    raw, truth = make_data(spec, 2)
    keys = ["x1", "x2"] if spec.design == "complex" else ["x1"]
    for (_, sub), (_, t) in zip(raw.groupby(keys), truth.iterrows()):
        st = cbook.boxplot_stats(sub["y"].to_numpy())[0]
        assert (t["Median"], t["Q1"], t["Q3"]) == pytest.approx((st["med"], st["q1"], st["q3"]))


def test_truth_rows_follow_label_order():
    spec = get_spec("barplot_vertical_error_complex")
    _, truth = make_data(spec, 0)
    assert truth[["Group X", "Group Hue"]].values.tolist() == [[x, h] for x in spec.x1_labels() for h in spec.x2_labels()]


def test_sorting_only_relabels_groups():
    base = get_spec("barplot_vertical_error_point")
    st = FigureStyle("t", sort_groups="desc")
    _, t0 = make_data(base, 3)
    _, t1 = make_data(st.apply(base), 3, st)
    assert sorted(t0["Mean"]) == pytest.approx(sorted(t1["Mean"]))
    assert sorted(t0["SD"]) == pytest.approx(sorted(t1["SD"]))
    assert t1["Mean"].is_monotonic_decreasing and t1["Group"].tolist() == base.x1_labels()


def test_value_ranges():
    for i in range(10):
        _, t = make_data(get_spec("barplot_vertical"), i)
        assert t["Mean"].between(5, 95).all()
        _, t = make_data(get_spec("barplot_vertical_log"), i)
        assert t["Mean"].between(3e-2, 7e1).all()
        _, t = make_data(get_spec("pie"), i)
        assert (t["Value"] > 0).all() and t["Value"].sum() == pytest.approx(100)
    raw, _ = make_data(get_spec("barplot_vertical_error"), 0)
    assert raw.groupby("x1").size().eq(20).all() and np.isfinite(raw["y"]).all()
