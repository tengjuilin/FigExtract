"""Real-figure benchmark (data/figures_real): truth round-trips through parser and scorer; mock end-to-end.

Skipped when no paper has been imported (data/ is gitignored).
"""

import math

import pandas as pd
import pytest
from inspect_ai import eval as inspect_eval
from inspect_ai.model import ModelOutput, get_model

from figextract.parsing import parse_completion
from figextract.real_tasks import (
    REAL_DIR,
    figextract_real,
    figure_spec,
    load_figures,
    read_truth,
    real_value_errors,
)
from figextract.scoring import summarize, value_errors
from figextract.specs import get_spec

pytestmark = pytest.mark.skipif(not list(REAL_DIR.glob("*/output/figures.csv")), reason="no imported real data")


def _figs():
    return load_figures() if list(REAL_DIR.glob("*/output/figures.csv")) else pd.DataFrame()


def test_figures_consistent():
    figs = _figs()
    for _, r in figs.iterrows():
        spec = get_spec(r["Experiment"])
        assert (r["Plot Kind"], r["Axis"]) == (spec.plot_kind, spec.yscale), r["Figure"]
        assert pd.read_csv(r["truth_csv"]).columns.tolist() == spec.columns, r["Figure"]
        assert pd.io.common.file_exists(r["png"]), r["Figure"]
        if spec.plot_kind != "pie":
            fs = figure_spec(r["Experiment"], r["Axis Min"], r["Axis Max"])
            assert fs.axis_span > 0, r["Figure"]
            if spec.yscale == "log":
                assert fs.axis_min > 0, r["Figure"]


def test_truth_roundtrip_scores_zero():
    """The truth CSV given as the model answer parses with full coverage and zero error (labels unique after
    normalisation, per-figure axis valid)."""
    figs = _figs()
    for _, r in figs.iterrows():
        spec = figure_spec(r["Experiment"], r["Axis Min"], r["Axis Max"])
        truth = read_truth(r["truth_csv"], spec)
        parsed = parse_completion(truth.to_csv(index=False), spec)
        assert parsed.ok, (r["Figure"], parsed.error)
        errs = real_value_errors(parsed.df, truth, spec)
        assert len(errs) == len(truth) * len(spec.stats), r["Figure"]  # no duplicated labels
        s = summarize(errs, spec, True)
        assert s["coverage"] == pytest.approx(errs["Ground Truth"].notna().mean()), r["Figure"]
        for st in spec.stats:
            v = s[f"{st}_abs_screen"]
            assert math.isnan(v) or v == pytest.approx(0, abs=1e-9), (r["Figure"], st)


def test_mock_end_to_end(tmp_path):
    """One figure through Inspect with a mock model answering the truth: perfect score."""
    r = _figs().iloc[0]
    truth = pd.read_csv(r["truth_csv"], dtype=str, keep_default_na=False).to_csv(index=False)
    model = get_model("mockllm/model", custom_outputs=[ModelOutput.from_content("mockllm/model", truth)])
    log = inspect_eval(figextract_real(experiment=r["Experiment"], figures=[r["Figure"]]), model=model,
                       display="none", log_dir=str(tmp_path))[0]
    sc = log.samples[0].scores["figextract_real_scorer"].value
    assert sc["parsed"] == 1 and sc["coverage"] > 0


def test_real_value_errors_matches_synthetic_scorer():
    """Without zeros, real_value_errors equals scoring.value_errors (linear and log)."""
    for name in ("barplot_vertical_error_point_complex", "barplot_vertical_error_log"):
        spec = get_spec(name)
        cols = spec.group_columns
        truth = pd.DataFrame({**{c: ["A", "B"] for c in cols}, "Mean": [10.0, 20.0], "SD": [1.0, 2.0]})
        pred = truth.assign(Mean=[11.0, 19.0], SD=[1.5, 2.5]).iloc[[1, 0]]
        a, b = real_value_errors(pred, truth, spec), value_errors(pred, truth, spec)
        pd.testing.assert_frame_equal(a, b, check_dtype=False)


def test_add_rule5():
    from figextract.real_export import add_rule5

    g = {"Figure": "f", "Group Hue": "", "Axis": "linear", "Axis Min": 0.0, "Axis Max": 100.0, "Percent Error": 1.0}
    v = pd.DataFrame([
        {**g, "Group X": "A", "Stat": "Mean", "Ground Truth": 50.0, "Annotated": 50.5},  # kept
        {**g, "Group X": "A", "Stat": "SD", "Ground Truth": 10.0, "Annotated": 10.0},    # arm 10 %: kept
        {**g, "Group X": "B", "Stat": "Mean", "Ground Truth": 40.0, "Annotated": 40.0},
        {**g, "Group X": "B", "Stat": "SD", "Ground Truth": 2.0, "Annotated": 2.0},      # arm 2 %: dropped
        {**g, "Group X": "C", "Stat": "Mean", "Ground Truth": 3.0, "Annotated": 3.0},    # near bottom: dropped
        {**g, "Group X": "C", "Stat": "SD", "Ground Truth": 20.0, "Annotated": 20.0},    # its mean near bottom: dropped
        {**g, "Group X": "D", "Stat": "Mean", "Ground Truth": 60.0, "Annotated": None},  # failure: kept (a miss)
        {**g, "Group X": "E", "Stat": "Mean", "Ground Truth": 0.0, "Annotated": 0.0,
         "Axis Min": -50.0},                                                             # truth 0: dropped
    ])
    out = add_rule5(v)
    assert out["Rule5 Keep"].tolist() == [True, True, True, False, False, False, True, False]
    assert out["Failure"].tolist() == [False] * 6 + [True, False]
    # log axis 1..1e4 (4 decades): mean 100 is 50 % up; SD 1 -> arm log10(101/100)/4 = 0.1 %: dropped
    lg = v.iloc[[0, 1]].assign(Axis="log", **{"Axis Min": 1.0, "Axis Max": 1e4})
    lg["Ground Truth"] = [100.0, 1.0]
    out = add_rule5(lg)
    assert out["Axis Position %"].iloc[0] == pytest.approx(50)
    assert out["Rule5 Keep"].tolist() == [True, False]
