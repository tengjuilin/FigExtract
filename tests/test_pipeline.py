import base64
import hashlib
import math

import numpy as np
import pandas as pd
import pytest
from inspect_ai import eval as inspect_eval
from inspect_ai.model import ContentImage, ModelOutput, get_model

from figextract.data_gen import make_data
from figextract.generate import generate_task, task_dir
from figextract.parsing import parse_completion
from figextract.prompts import build_prompt
from figextract.scoring import summarize, value_errors
from figextract.specs import TASKS, get_spec
from figextract.tasks import figextract


# ---------- specs / ground truth ----------
def test_task_registry():
    from collections import Counter

    from figextract.specs import ARCHIVE_ALIASES

    kinds = Counter(s.plot_kind for s in TASKS.values())
    assert kinds == {"bar": 32, "line": 32, "mean": 16, "point": 16, "box": 16, "violin": 16, "pie": 1}
    assert not any(s.plot_kind in ("mean", "box", "violin") and not s.error for s in TASKS.values())
    assert not any(s.plot_kind == "point" and s.points for s in TASKS.values())
    assert len({(s.plot_kind, s.orientation, s.error, s.points, s.design == "complex", s.yscale)
                for s in TASKS.values()}) == len(TASKS)
    assert all(get_spec(a).name == n for a, n in ARCHIVE_ALIASES.items())
    assert get_spec("38_pointplot_horizontal_error_point_complex").n_x1 == 5
    assert get_spec("101_barplot_vertical_log").axis_span == pytest.approx(4.0)
    assert get_spec("barplot_vertical").design == "simple"
    assert get_spec("barplot_vertical_point").design == "replicate"


@pytest.mark.parametrize("name", ["barplot_vertical_error_log", "violinplot_horizontal_error_point_complex_log"])
def test_log_replicate_data_on_axis(name):
    spec = get_spec(name)
    for i in range(30):
        raw, truth = make_data(spec, i)
        assert raw["y"].between(spec.axis_min, spec.axis_max).all()
        if "SD" in truth:
            assert (truth["Mean"] - truth["SD"] > 0).all()  # lower error bar stays on the log axis


@pytest.mark.parametrize("name", sorted(TASKS))
def test_truth_matches_raw(name):
    spec = get_spec(name)
    raw, truth = make_data(spec, 3)
    assert list(truth.columns) == spec.columns
    assert len(truth) == spec.n_x1 * spec.n_x2
    if spec.design != "simple":
        a = truth.iloc[0]
        sub = raw[(raw.x1 == a.iloc[0]) & ((raw.x2 == a["Group Hue"]) if spec.design == "complex" else True)]["y"]
        for st in spec.stats:
            ref = {"Mean": sub.mean(), "SD": sub.std(ddof=1), "Median": np.median(sub),
                   "Q1": np.percentile(sub, 25), "Q3": np.percentile(sub, 75)}[st]
            assert a[st] == pytest.approx(ref)
    if spec.plot_kind == "pie":
        assert truth["Value"].sum() == pytest.approx(100)


def test_archive_seed_compat():
    # archive 01_barplot_vertical: np.random.seed(0); uniform(5, 95) x10
    np.random.seed(0)
    expected = [np.random.uniform(5, 95) for _ in range(10)]
    _, truth = make_data(get_spec("01_barplot_vertical"), 0)
    assert truth["Mean"].tolist() == pytest.approx(expected)


# ---------- parsing ----------
SPEC_C = get_spec("10_barplot_horizontal_error_point_complex")


def test_parse_fenced_with_prose():
    text = "Sure!\n```csv\nGroup X,Group Hue,Mean,SD\nA,X,50.1,10\nB,Y,40,5.5\n```\nHope this helps."
    r = parse_completion(text, SPEC_C)
    assert r.ok and r.df.shape == (2, 4) and r.df.loc[0, "Mean"] == 50.1


def test_parse_synonyms_and_symbols():
    text = "x group, hue, average, std dev\nGroup A, x, 50%, ±10\n"
    r = parse_completion(text.replace("x group", "Group X").replace("std dev", "Std"), SPEC_C)
    assert r.ok and r.df.loc[0, "Group X"] == "A" and r.df.loc[0, "Group Hue"] == "X"
    assert r.df.loc[0, "SD"] == 10


def test_parse_explicit_endpoints():
    text = "Group X,Group Hue,Mean,Lower,Upper\nA,X,50,40,60\n"
    r = parse_completion(text, SPEC_C)
    assert r.ok and r.df.loc[0, "SD"] == 10


def test_parse_positional_and_failure():
    assert parse_completion("a,b,c,d\nA,X,1,2\n", SPEC_C).ok
    assert not parse_completion("I cannot read this figure.", SPEC_C).ok


def test_parse_pie_archive_header():
    r = parse_completion("Group,Value\nA,20.5\nB,79.5\n", get_spec("79_pie"))
    assert r.ok and r.df["Value"].sum() == 100


# ---------- scoring ----------
def test_screen_error_linear_and_log():
    spec = get_spec("01_barplot_vertical")
    truth = pd.DataFrame({"Group": ["A", "B"], "Mean": [50.0, 20.0]})
    pred = pd.DataFrame({"Group": ["A"], "Mean": [51.0]})
    e = value_errors(pred, truth, spec)
    assert e.loc[0, "Percent Screen Error"] == pytest.approx(1.0)
    assert e.loc[0, "Percent Error"] == pytest.approx(2.0)
    s = summarize(e, spec, True)
    assert s["coverage"] == 0.5 and s["Mean_abs_screen"] == pytest.approx(1.0)

    log = get_spec("101_barplot_vertical_log")
    e = value_errors(pd.DataFrame({"Group": ["A"], "Mean": [10.0]}), pd.DataFrame({"Group": ["A"], "Mean": [1.0]}), log)
    assert e.loc[0, "Percent Screen Error"] == pytest.approx(25.0)  # one decade of four

    # log-axis SD: scored by the upper bar end (true Mean + SD); percent error stays relative to SD
    log_sd = get_spec("barplot_vertical_error_log")
    truth = pd.DataFrame({"Group": ["A"], "Mean": [5.0], "SD": [5.0]})
    e = value_errors(pd.DataFrame({"Group": ["A"], "Mean": [5.0], "SD": [95.0]}), truth, log_sd).set_index("Stat")
    assert e.loc["SD", "Percent Screen Error"] == pytest.approx(25.0)  # 10 -> 100: one decade
    assert e.loc["SD", "Percent Error"] == pytest.approx(1800.0)
    assert e.loc["SD", "Annotated"] == 95.0


def test_prompts_render_all():
    for name in TASKS:
        for v in ("v0_archive", "v1_unified"):
            p = build_prompt(get_spec(name), v)
            assert "CSV" in p
    assert "asymmetric" in build_prompt(get_spec("meanplot_vertical_error_log"))
    assert "asymmetric" not in build_prompt(get_spec("meanplot_vertical_error"))
    assert ",".join(SPEC_C.columns) in build_prompt(SPEC_C)


# ---------- end to end with mockllm ----------
def _echo_truth(tasks):
    lookup = {}
    for t in tasks:
        d = task_dir(t)
        for f in (d / "figures").glob("*.png"):
            lookup[hashlib.md5(f.read_bytes()).hexdigest()] = d / "truth" / f"{f.stem}.csv"

    def out(messages, tools, tool_choice, config):
        img = next(c for c in messages[-1].content if isinstance(c, ContentImage)).image
        raw = base64.b64decode(img.split(",", 1)[1]) if img.startswith("data:") else open(img, "rb").read()
        truth = pd.read_csv(lookup[hashlib.md5(raw).hexdigest()])
        return ModelOutput.from_content("mockllm/model", "```csv\n" + truth.to_csv(index=False) + "```")

    return out


@pytest.mark.parametrize("task", ["01_barplot_vertical", "50_boxplot_horizontal_error_point_complex", "79_pie",
                                  "pointplot_horizontal_complex_log", "lineplot_vertical_point"])
def test_end_to_end_mock(task, tmp_path):
    generate_task(get_spec(task), 2)
    model = get_model("mockllm/model", custom_outputs=_echo_truth([task]))
    log = inspect_eval(figextract(task=task, n_figures=2, epochs=2), model=model,
                       log_dir=str(tmp_path), display="none")[0]
    assert log.status == "success"
    m = {s.name: s.metrics for s in log.results.scores}
    assert m["parsed"]["figextract/nanmean"].value == 1.0
    assert m["coverage"]["figextract/nanmean"].value == 1.0
    stat = get_spec(task).stats[0]
    assert m[f"{stat}_abs_screen"]["figextract/nanmean"].value < 1e-6
    assert not math.isnan(m[f"{stat}_abs_pct"]["figextract/nanmean"].value)


def test_parse_skips_comma_prose_before_csv():
    text = (
        "Estimated from the slice angles, measured from the center at (375, 375).\n\n"
        "- A ends at (468, 118). That gives dx = 93, dy = 257, so 19.5%.\n"
        "The total is 19.5 + 80.5 = 100. I rounded to A 19.5, B 80.5.\n\n"
        "Group,Value\nA,19.5\nB,80.5\n"
    )
    r = parse_completion(text, get_spec("79_pie"))
    assert r.ok and r.df["Value"].tolist() == [19.5, 80.5]


def test_export_includes_timing(tmp_path):
    from figextract.export import export

    task = "01_barplot_vertical"
    generate_task(get_spec(task), 2)
    model = get_model("mockllm/model", custom_outputs=_echo_truth([task]))
    inspect_eval(figextract(task=task, n_figures=2, epochs=1), model=model,
                 log_dir=str(tmp_path / "logs"), display="none")
    tables = export([str(tmp_path / "logs")], tmp_path / "out")
    s = tables["samples"]
    for c in ("latency_s", "working_time_s", "total_time_s", "n_model_calls", "cache_hit", "output_tps"):
        assert c in s.columns
    assert (s["n_model_calls"] == 1).all() and s["latency_s"].notna().all()
    assert "max_connections" not in tables["merge_res_df"].columns
    f = tables["final_res_df"].iloc[0]
    assert (f["Experiment"], f["Plot Kind"], f["Design"], f["Axis"]) == ("barplot_vertical", "bar", "simple", "linear")


def test_runner_runs_models_concurrently(tmp_path):
    from figextract.run import build_tasks

    tasks = ["01_barplot_vertical", "79_pie"]
    for t in tasks:
        generate_task(get_spec(t), 1)
    models = [{"id": "mockllm/a", "reasoning_effort": "minimal"}, {"id": "mockllm/b", "reasoning_effort": "low"}]
    objs = build_tasks(models, dict(n_figures=1, epochs=1, prompts=["v1_unified"]), tasks, max_connections=7)
    logs = inspect_eval(objs, log_dir=str(tmp_path), max_tasks=len(objs), display="none")
    assert sorted((l.eval.model, l.eval.task_args["task"]) for l in logs) == [
        (m, t) for m in ("mockllm/a", "mockllm/b") for t in tasks]
    cfg = {l.eval.model: l.eval.model_generate_config for l in logs}
    assert cfg["mockllm/a"].reasoning_effort == "minimal" and cfg["mockllm/b"].reasoning_effort == "low"
    assert cfg["mockllm/a"].max_connections == 7
    assert all(l.status == "success" for l in logs)
