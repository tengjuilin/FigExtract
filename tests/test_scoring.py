import math

import numpy as np
import pandas as pd
import pytest
from inspect_ai.scorer import Score

from figextract.scoring import nanmean_reducer, score_keys, summarize, value_errors
from figextract.specs import get_spec

LIN = get_spec("barplot_vertical_error")
LOG = get_spec("barplot_vertical_error_log")


def _truth():
    return pd.DataFrame({"Group": ["A", "B", "C"], "Mean": [50.0, 20.0, 80.0], "SD": [10.0, 4.0, 8.0]})


def test_error_sign_and_definitions():
    pred = pd.DataFrame({"Group": ["A", "B"], "Mean": [45.0, 22.0], "SD": [12.0, 4.0]})
    e = value_errors(pred, _truth(), LIN).set_index(["Group", "Stat"])
    assert e.loc[("A", "Mean"), "Error"] == -5  # pred - truth
    assert e.loc[("A", "Mean"), "Percent Error"] == pytest.approx(-10)  # / truth
    assert e.loc[("A", "Mean"), "Percent Screen Error"] == pytest.approx(-5)  # / 100-unit axis
    assert e.loc[("A", "SD"), "Percent Error"] == pytest.approx(20)
    assert e.loc[("B", "SD"), "Error"] == 0


def test_missing_group_and_coverage():
    pred = pd.DataFrame({"Group": ["a"], "Mean": [50.0], "SD": [np.nan]})  # lower-case label still matches
    e = value_errors(pred, _truth(), LIN)
    assert len(e) == 6  # one row per truth value, never imputed
    s = summarize(e, LIN, True)
    assert s["coverage"] == pytest.approx(1 / 6)
    assert s["Mean_abs_screen"] == 0 and math.isnan(s["SD_abs_screen"])


def test_extra_predicted_groups_ignored():
    pred = pd.DataFrame({"Group": ["A", "B", "C", "Z"], "Mean": [50.0, 20.0, 80.0, 1.0], "SD": [10.0, 4.0, 8.0, 1.0]})
    e = value_errors(pred, _truth(), LIN)
    assert len(e) == 6 and np.allclose(e["Error"], 0)


def test_log_screen_error_symmetric_in_log_space():
    truth = pd.DataFrame({"Group": ["A", "B"], "Mean": [1.0, 1.0], "SD": [0.5, 0.5]})
    pred = pd.DataFrame({"Group": ["A", "B"], "Mean": [10.0, 0.1], "SD": [0.5, 0.5]})
    e = value_errors(pred, truth, LOG).set_index(["Group", "Stat"])
    assert e.loc[("A", "Mean"), "Percent Screen Error"] == pytest.approx(25)
    assert e.loc[("B", "Mean"), "Percent Screen Error"] == pytest.approx(-25)


def test_log_nonpositive_prediction_has_no_screen_error():
    truth = pd.DataFrame({"Group": ["A"], "Mean": [1.0], "SD": [0.5]})
    e = value_errors(pd.DataFrame({"Group": ["A"], "Mean": [0.0], "SD": [-1.0]}), truth, LOG)
    assert e["Percent Screen Error"].isna().all() and e["Percent Error"].notna().all()


def test_pie_screen_span_is_100_points():
    pie = get_spec("pie")
    e = value_errors(pd.DataFrame({"Group": ["A"], "Value": [22.0]}), pd.DataFrame({"Group": ["A"], "Value": [20.0]}), pie)
    assert e.loc[0, "Percent Screen Error"] == pytest.approx(2) and e.loc[0, "Percent Error"] == pytest.approx(10)


def test_complex_merge_on_both_group_columns():
    spec = get_spec("barplot_vertical_error_complex")
    truth = pd.DataFrame({"Group X": ["A", "A"], "Group Hue": ["X", "Y"], "Mean": [10.0, 20.0], "SD": [1.0, 2.0]})
    pred = pd.DataFrame({"Group X": ["A"], "Group Hue": ["Y"], "Mean": [21.0], "SD": [2.0]})
    e = value_errors(pred, truth, spec).set_index(["Group Hue", "Stat"])
    assert np.isnan(e.loc[("X", "Mean"), "Annotated"]) and e.loc[("Y", "Mean"), "Error"] == 1


def test_summarize_unparsed():
    s = summarize(None, LIN, False)
    assert set(s) == set(score_keys(LIN))
    assert s["parsed"] == 0 and s["coverage"] == 0 and all(math.isnan(s[k]) for k in score_keys(LIN)[2:])


def test_epoch_reducer_ignores_nan():
    reduce = nanmean_reducer()
    out = reduce([Score(value={"a": 1.0, "b": float("nan")}), Score(value={"a": 3.0, "b": float("nan")}),
                  Score(value={"a": float("nan"), "b": float("nan")})])
    assert out.value["a"] == 2.0 and math.isnan(out.value["b"])
