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
