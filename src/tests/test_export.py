import numpy as np
import pandas as pd
import pytest

from figextract.export import add_derived, dedupe_samples, factors, to_wide
from figextract.specs import get_spec


def _long(gt, ann):
    gt, ann = np.asarray(gt, float), np.asarray(ann, float)
    err = ann - gt
    return pd.DataFrame({"Ground Truth": gt, "Annotated": ann, "Error": err, "Percent Error": err / gt * 100,
                         "Percent Screen Error": err})


def test_derived_columns():
    d = add_derived(_long([50.0, 20.0], [45.0, 20.0]))
    assert d["Absolute Error"].tolist() == [5, 0] and d["Percent Absolute Error"].tolist() == [10, 0]
    assert d["log Percent Absolute Screen Error"].iloc[1] == -np.inf


def test_decimals_use_floor_of_rounded_value():
    d = add_derived(_long([2.99999, 12.25, 0.0123], [3.0, 12.2500001, np.nan]))
    assert d["Ground Truth Decimals"].tolist() == pytest.approx([0.0, 0.25, 0.0123])
    assert d["Annotated Decimals"].iloc[:2].tolist() == pytest.approx([0.0, 0.25]) and np.isnan(d["Annotated Decimals"].iloc[2])
    assert d["Ground Truth Decimals"].between(0, 1, inclusive="left").all()


def test_factors():
    f = factors(get_spec("violinplot_horizontal_error_point_complex_log"))
    assert f == {"Plot Kind": "violin", "Orientation": "horizontal", "Error Bars": True, "Raw Points": True,
                 "Design": "complex", "Axis": "log"}
    assert factors(get_spec("barplot_vertical_point"))["Design"] == "simple"  # replicate designs pool with simple


def _samples():
    base = {"Experiment": "pie", "Model": "m", "Reasoning": "minimal", "Prompt": "p", "Style": "baseline",
            "Image Detail": "high", "Image ID": 0, "Iteration ID": 0}
    return pd.DataFrame([
        {**base, "Log": "a.eval", "parsed": 0.0, "coverage": 0.0, "error": None},
        {**base, "Log": "a-recovered.eval", "parsed": 1.0, "coverage": 0.8, "error": None},
        {**base, "Log": "b-recovered.eval", "parsed": 1.0, "coverage": 1.0, "error": None},
        {**base, "Image ID": 1, "Log": "a.eval", "parsed": 1.0, "coverage": 1.0, "error": None},
        {**base, "Image ID": 1, "Log": "a-recovered.eval", "parsed": 1.0, "coverage": 1.0, "error": None},
    ])


def test_dedupe_keeps_best_sample_and_its_values():
    s = _samples()
    v = s[["Experiment", "Model", "Reasoning", "Prompt", "Style", "Image Detail", "Image ID", "Iteration ID", "Log"]]
    v = v.assign(Stat="Value")
    best, vals = dedupe_samples(s, v)
    assert len(best) == 2
    assert best.set_index("Image ID")["Log"].to_dict() == {0: "b-recovered.eval", 1: "a-recovered.eval"}
    assert sorted(vals["Log"]) == ["a-recovered.eval", "b-recovered.eval"]


def test_to_wide_one_row_per_group():
    idx = {"Experiment": "x", "Plot Kind": "bar", "Orientation": "vertical", "Error Bars": True, "Raw Points": False,
           "Design": "simple", "Axis": "linear", "Model": "m", "Reasoning": "r", "Model Settings": "m (r)",
           "Prompt": "p", "Style": "baseline", "Image Detail": "high", "Image ID": 0, "Iteration ID": 0,
           "Group X": "A", "Group Hue": "", "Log": "l", "max_connections": 10}
    long = pd.DataFrame([{**idx, "Stat": "Mean", "Annotated": 1.0}, {**idx, "Stat": "SD", "Annotated": 2.0}])
    w = to_wide(long)
    assert len(w) == 1 and (w.loc[0, "Mean Annotated"], w.loc[0, "SD Annotated"]) == (1.0, 2.0)
    assert "Log" not in w.columns
