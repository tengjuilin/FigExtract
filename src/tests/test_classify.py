import numpy as np
import pandas as pd

from figextract.classify import confusion, criteria, sensitivity


def _frames():
    base = {"Model Settings": "m", "Prompt": "p", "Style": "baseline", "Image Detail": "high",
            "Experiment": "e", "Iteration ID": 0, "Stat": "Mean"}
    values = pd.DataFrame([
        {**base, "Image ID": 0, "Annotated": 1.0, "Percent Absolute Screen Error": 0.1, "Percent Absolute Error": 9.0},
        {**base, "Image ID": 0, "Annotated": 1.0, "Percent Absolute Screen Error": 0.9, "Percent Absolute Error": 0.2},
        {**base, "Image ID": 0, "Annotated": np.nan, "Percent Absolute Screen Error": np.nan, "Percent Absolute Error": np.nan},
    ])
    # image 1 failed to parse: no value rows, 3 truth values missing
    samples = pd.DataFrame([{k: v for k, v in base.items() if k != "Stat"} | {"Image ID": i} for i in (0, 1)])
    return values, samples


def test_confusion_counts_unreturned_as_fn():
    values, samples = _frames()
    r = confusion(values, samples, ["Model Settings"], screen=0.5, pct=None).iloc[0]
    assert (r.TP, r.FP, r.FN, r.N) == (1, 1, 4, 6)
    assert np.isclose(r.Accuracy, 1 / 6) and np.isclose(r.Precision, 0.5) and np.isclose(r.Recall, 0.2)
    assert np.isclose(r.F1, 2 * 0.5 * 0.2 / 0.7)


def test_combined_criteria():
    values, _ = _frames()
    tp = lambda **c: confusion(values, None, ["Stat"], **c).iloc[0].TP
    assert tp(screen=1, pct=1, how="and") == 1 and tp(screen=0.5, pct=1, how="or") == 2
    s = sensitivity(values, None, ["Stat"])
    assert len(s) == len(criteria()) == 6 + 6 + 2 * 36


def test_stat_groups():
    values, samples = _frames()
    sd = values.assign(Stat="SD")
    v = pd.concat([values, sd], ignore_index=True)
    r = confusion(v, samples, ["Model Settings"], stat_groups=True, screen=0.5, pct=None).set_index("Stat Group")
    assert list(r.index) == ["central", "error", "all"]
    assert r.loc["central", "N"] == r.loc["error", "N"] == 6 and r.loc["all", "N"] == 12
    assert r.loc["all", "TP"] == 2


def test_group_columns_kept_without_unreturned_values():
    values, _ = _frames()
    for by in (["Model Settings"], ["Model Settings", "Stat"]):
        r = confusion(values, None, by)
        assert list(r.columns[: len(by)]) == by and r["N"].sum() == 3


def test_task_where_every_sample_failed_still_counts_fn():
    """Expected values come from the task spec, not from samples that happened to parse."""
    from figextract.classify import unreturned

    base = {"Model Settings": "m", "Prompt": "p", "Style": "baseline", "Image Detail": "high", "Iteration ID": 0}
    values = pd.DataFrame([{**base, "Experiment": "barplot_vertical", "Image ID": 0, "Stat": "Mean", "Annotated": 1.0}
                           for _ in range(10)])
    samples = pd.DataFrame([{**base, "Experiment": e, "Image ID": 0} for e in ("barplot_vertical", "lineplot_vertical")])
    m = unreturned(values, samples)  # lineplot_vertical: no sample parsed, so no rows to infer the count from
    assert m[["Experiment", "Stat", "n"]].values.tolist() == [["lineplot_vertical", "Mean", 10]]
    # stats are limited to those present in values (a Mean-only analysis adds no SD FNs)
    samples = pd.DataFrame([{**base, "Experiment": "barplot_vertical_error", "Image ID": 0}])
    assert unreturned(values.assign(Experiment="barplot_vertical_error"), samples).empty


def test_styled_task_expected_counts():
    from figextract.classify import unreturned

    base = {"Model Settings": "m", "Prompt": "p", "Image Detail": "high", "Iteration ID": 0, "Image ID": 0,
            "Experiment": "barplot_vertical_error_complex", "Stat": "Mean"}
    values = pd.DataFrame([{**base, "Style": "baseline", "Annotated": 1.0}])
    samples = pd.DataFrame([{k: v for k, v in base.items() if k != "Stat"} | {"Style": s} for s in ("baseline", "hue_2")])
    m = unreturned(values, samples).set_index("Style")["n"]
    assert m.to_dict() == {"baseline": 3 * 3 - 1, "hue_2": 3 * 2}


def test_success_rules():
    from figextract.classify import PCT, SCREEN, success

    v = pd.DataFrame({SCREEN: [0.5, 0.5, 2.0, np.nan, 1.0], PCT: [0.5, 2.0, 0.5, 0.1, 0.5]})
    assert success(v).tolist() == [True, True, False, False, False]  # default: screen < 1 alone; strict "<", NaN fails
    assert success(v, pct=1).tolist() == [True, False, False, False, False]
    assert success(v, pct=1, how="or").tolist() == [True, True, True, True, True]
    assert success(v, screen=None, pct=1).tolist() == [True, False, True, True, True]
    import pytest

    with pytest.raises(ValueError):
        success(v, screen=None, pct=None)
    with pytest.raises(ValueError):
        success(v, how="xor")


def test_default_criterion_in_grid():
    from figextract.classify import DEFAULT, DEFAULT_CRITERION, criteria

    c = {g["Criterion"]: g for g in criteria()}[DEFAULT_CRITERION]
    assert (c["screen"], c["pct"], c["how"]) == (DEFAULT["screen"], DEFAULT["pct"], DEFAULT["how"])
