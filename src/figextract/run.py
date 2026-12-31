"""Eval runner (real models via OpenRouter); the dev budget cap applies to ad-hoc runs, not `--phase full`.

Usage::

    uv run python -m figextract.run --phase full          # print estimate only
    uv run python -m figextract.run --phase full --yes    # run it
    uv run python -m figextract.run --phase full --models openrouter/anthropic/claude-haiku-5.5 --reasoning high --log-dir reasoning --yes
    uv run python -m figextract.run --tasks barplot_vertical --n-figures 5 --models openrouter/google/gemini-3.8-flash --yes

Phases::

  full  benchmark  all 129 factorial tasks × 25 figs × 1 epoch (data/run_logs/full/<model>@<effort>/; with
        --log-dir X, e.g. a reasoning sensitivity study, data/run_logs/X/<model>@<effort>/)

Without --phase, --tasks (or `--tasks all`) runs ad hoc into data/run_logs/adhoc.
"""

from __future__ import annotations

import argparse
import sys

from dotenv import load_dotenv

from . import budget
from .paths import LOGS_DIR, ROOT
from .specs import TASKS
from .style import STYLES

PHASES = {
    "full": {"tasks": sorted(TASKS), "n_figures": 25, "epochs": 1, "prompts": ["v1_unified"]},  # real benchmark
}


def _register_progress_hook(total: int, every: int) -> None:
    """Print a line each time `every` more of `total` tasks have completed (Inspect TaskEnd hook)."""
    from inspect_ai.hooks import Hooks, TaskEnd, hooks

    @hooks(name="figextract_progress", description=f"report every {every} completed tasks")
    class Progress(Hooks):
        done = 0

        async def on_task_end(self, data: TaskEnd) -> None:
            Progress.done += 1
            if Progress.done % every == 0 or Progress.done == total:
                print(f"[progress] {Progress.done}/{total} tasks complete", flush=True)


def build_tasks(models, plan, tasks, first_figure=0, max_connections=10, cost_limit=None) -> list:
    """All (model, task, prompt) combinations for one concurrent eval call.

    Models run concurrently, each with its own connection pool (max_connections is per model), so
    max_tasks no longer throttles many small tasks. Reasoning effort is set on the model so the log
    records it in model_generate_config (read by export).
    """
    from inspect_ai import task_with
    from inspect_ai.model import GenerateConfig, get_model

    from .tasks import DEFAULT_MAX_TOKENS, figextract

    out = []
    for m in models:
        effort = plan.get("reasoning", m["reasoning_effort"])
        model = get_model(m["id"], config=GenerateConfig(reasoning_effort=effort, max_connections=max_connections))
        out += [
            task_with(
                figextract(
                    task=t, n_figures=plan["n_figures"], epochs=plan["epochs"], prompt=p,
                    first_figure=first_figure, cost_limit=cost_limit,
                    # gemini-flash can spend ~4k+ reasoning tokens even at "minimal" (P3, P4); a low cap
                    # truncates the CSV. Billing is per token used and cost_limit still caps a sample
                    max_tokens=DEFAULT_MAX_TOKENS,
                    style=plan.get("style", "baseline"), image_detail=plan.get("image_detail", "high"),
                ),
                model=model,
            )
            for t in tasks
            for p in plan["prompts"]
        ]
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=sorted(PHASES))
    ap.add_argument("--tasks", nargs="*")
    ap.add_argument("--models", nargs="*", help="override configs/models.yaml ids")
    ap.add_argument("--n-figures", type=int)
    ap.add_argument("--first-figure", type=int, default=0)
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--prompts", nargs="*")
    ap.add_argument("--style", choices=sorted(STYLES), help="figure-appearance ablation (data/figures_synthetic/_styles/<style>)")
    ap.add_argument("--image-detail", choices=["auto", "low", "high"], help="image detail sent to the model (default high)")
    ap.add_argument("--reasoning", help="override reasoning_effort for all models")
    ap.add_argument("--max-connections", type=int, default=10, help="concurrent API calls per model")
    ap.add_argument("--max-tasks", type=int, help="concurrent tasks across all models (default: all)")
    ap.add_argument("--log-dir", help="log directory under data/run_logs/ (default: the phase name, or adhoc)")
    ap.add_argument("--report-every", type=int, default=1, help="print progress every N completed tasks")
    ap.add_argument("--yes", action="store_true", help="actually run (otherwise estimate only)")
    args = ap.parse_args()

    plan = dict(PHASES.get(args.phase, {}))
    for k in ("tasks", "n_figures", "epochs", "prompts"):
        if getattr(args, k) is not None:
            plan[k] = getattr(args, k)
    if args.reasoning:
        plan["reasoning"] = args.reasoning
    if args.style:
        plan["style"] = args.style
    if args.image_detail:
        plan["image_detail"] = args.image_detail
    if not plan.get("tasks"):
        ap.error("give --phase or --tasks")
    plan.setdefault("n_figures", 25)
    plan.setdefault("epochs", 1)
    plan.setdefault("prompts", ["v1_unified"])
    tasks = sorted(TASKS) if plan["tasks"] == ["all"] else plan["tasks"]

    cfg = budget.load_config()
    models = [m for m in cfg["models"] if not args.models or m["id"] in args.models]
    models += [{"id": m, "reasoning_effort": "minimal"} for m in (args.models or []) if m not in [x["id"] for x in models]]
    pricing = budget.load_pricing()
    if any(m["id"] not in pricing for m in models):
        pricing = budget.fetch_pricing(sorted({m["id"] for m in models} | set(pricing)))

    calls_per_task = plan["n_figures"] * plan["epochs"] * len(plan["prompts"])
    n_calls = len(tasks) * calls_per_task
    rows = budget.ledger()  # one scan of data/run_logs/ for both the estimate and the spend
    est = {}
    for m in models:
        effort = plan.get("reasoning", m["reasoning_effort"])
        e = budget.estimate_cost(m["id"], tasks, calls_per_task, effort, plan.get("style", "baseline"),
                                 plan.get("image_detail", "high"), rows)
        est[m["id"]] = e.cost
        print(f"{m['id']:45s} effort={effort:8s} calls={n_calls:5d} est=${e.cost:.3f}  [{e.source}]")
        if e.source.startswith("a-priori"):  # output length at the same effort varies ~100x across models
            print(f"  WARNING: no logs for {m['id']}; estimate may be off >5x. Pilot first, e.g. "
                  f"--tasks all --n-figures 1 --models {m['id']}")
    total_est, spent, cap = sum(est.values()), budget.spent(rows=rows), cfg["budget_cap_usd"]
    capped = args.phase != "full"  # the cap is a dev-phase guard; the full benchmark is uncapped
    print(f"estimate ${total_est:.3f} + spent ${spent:.3f} = ${total_est + spent:.3f}"
          + (f" (cap ${cap:.2f})" if capped else " (no cap: full benchmark)"))
    if capped and total_est + spent > cap:
        sys.exit("REFUSED: would exceed budget cap")
    if not args.yes:
        print("dry run; pass --yes to execute")
        return

    load_dotenv(ROOT / ".env")
    budget.register_costs()
    from inspect_ai import eval as inspect_eval

    task_objs = build_tasks(models, plan, tasks, args.first_figure, args.max_connections,
                            cfg["per_sample_cost_limit_usd"] if capped else None)
    if args.report_every:
        _register_progress_hook(len(task_objs), args.report_every)
    log_dir = LOGS_DIR / (args.log_dir or args.phase or "adhoc")
    logs = inspect_eval(
        task_objs,
        log_dir=str(log_dir),
        max_tasks=args.max_tasks or len(task_objs),
        fail_on_error=0.2,
        tags=[args.phase or "adhoc"],
        display="plain",
    )
    if args.phase == "full":  # benchmark layout: <log_dir>/<model>@<effort>/ (export reads logs recursively)
        from .export import organize_logs

        # only this run's logs: a concurrent run may still be writing its own into the same log_dir
        organize_logs(log_dir, paths=[lg.location for lg in logs])
    print(f"spent so far: ${budget.spent():.3f}")
    if capped and budget.spent() > cap:
        sys.exit("WARNING: budget cap exceeded")


if __name__ == "__main__":
    main()
