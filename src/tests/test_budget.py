import pytest

from figextract import budget
from figextract.budget import LedgerRow

M = "openrouter/x/model"
PRICE = {M: {"input": 1.0, "output": 10.0, "input_cache_read": 0.1, "input_cache_write": 2.0}}


def row(effort, task, tin, tout, calls=25, style="baseline", detail="high", model=M, cr=0, cw=0):
    return LedgerRow(f"logs/{effort}/{task}.eval", model, calls, tin * calls, tout * calls, 0.0,
                     cr * calls, cw * calls, effort, task, style, detail)


@pytest.fixture(autouse=True)
def pricing(monkeypatch):
    monkeypatch.setattr(budget, "load_pricing", lambda: PRICE)


def cost(tin, tout, n, cr=0, cw=0):
    return n * (tin * 1.0 + tout * 10.0 + cr * 0.1 + cw * 2.0) / 1e6


def test_same_setting_uses_per_task_means_and_cache_tokens():
    rows = [row("minimal", "a", 1000, 100, cr=50, cw=10), row("minimal", "b", 1000, 300),
            row("high", "a", 1000, 5000)]  # other effort must not leak into the minimal estimate
    e = budget.estimate_cost(M, ["a", "b"], 25, "minimal", rows=rows)
    assert e.source == "measured"
    assert e.cost == pytest.approx(cost(1000, 100, 25, 50, 10) + cost(1000, 300, 25))


def test_unmeasured_task_uses_setting_mean():
    rows = [row("minimal", "a", 1000, 100), row("minimal", "b", 1000, 300)]
    e = budget.estimate_cost(M, ["c"], 10, "minimal", rows=rows)
    assert e.cost == pytest.approx(cost(1000, 200, 10))


def test_style_and_detail_relaxed_before_effort():
    rows = [row("minimal", "a", 3000, 100, style="dpi_200", detail="auto"), row("high", "a", 1000, 900)]
    e = budget.estimate_cost(M, ["a"], 10, "minimal", style="dpi_200", rows=rows)
    assert e.source == "measured, any image detail"
    assert e.cost == pytest.approx(cost(3000, 100, 10))


def test_unmeasured_effort_scales_lowest_measured_effort():
    rows = [row("minimal", "a", 1000, 100), row("medium", "a", 1000, 400)]
    e = budget.estimate_cost(M, ["a"], 10, "high", rows=rows)
    assert e.source == "other effort, scaled from minimal"
    assert e.cost == pytest.approx(cost(1000, 100 * budget.EFFORT_SCALE["high"], 10))


def test_no_logs_falls_back_to_a_priori():
    rows = [row("minimal", "a", 1000, 100, model="openrouter/other/model")]
    e = budget.estimate_cost(M, ["a", "b"], 10, "medium", rows=rows)
    assert e.source.startswith("a-priori")
    assert e.cost == pytest.approx(cost(budget.EST_INPUT_TOKENS, budget.EST_OUTPUT_TOKENS * 2.0, 20))
