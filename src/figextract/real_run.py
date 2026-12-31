"""Runner for the real-figure benchmark (data/figures_real). Separate from `figextract.run` (synthetic benchmark).

Usage::

    uv run python -m figextract.real_run                                   # estimate only (default model gpt-6.2-sol)
    uv run python -m figextract.real_run --yes                             # run the benchmark set (figextract.real_select)
    uv run python -m figextract.real_run --all-figures --yes               # every imported figure, no style selection
    uv run python -m figextract.real_run --models M --only-missing --max-connections 2 --yes   # finish an interrupted run
    uv run python -m figextract.real_run --limit 2 --yes                   # pilot: first 2 figures per Experiment
    uv run python -m figextract.real_run --models openrouter/google/gemini-3.8-flash --reasoning minimal --yes
    uv run python -m figextract.real_run --models mockllm/model --yes      # $0 end-to-end check (logs to real_mock/)

Logs go to data/run_logs/<log-dir>/<model>@<effort>/ (default log dir `real`); export with
`python -m figextract.real_export`. The project-wide dev cap is not applied (the ledger already exceeds it
with the benchmark); instead this run refuses when its own estimate exceeds --max-usd, and every sample
has a per-figure cost limit (`--cost-limit`, default REAL_COST_LIMIT = $1.00; relaxed from configs/models.yaml).
"""

from __future__ import annotations

import argparse
import sys

from dotenv import load_dotenv

from . import budget
from .paths import LOGS_DIR, ROOT
from .export import model_dir
from .real_select import selected_figures
from .real_tasks import DATASET_MARKER, load_figures

DEFAULT_MODELS = ["openrouter/openai/gpt-6.2-sol"]
# real crops are larger than the synthetic 640x480 figures; scale the synthetic per-call estimate by this
REAL_TOKEN_FACTOR = 2.0
# per-figure cost limit for real runs (user decision 2026-12-16: relaxed from the dev-wide
# per_sample_cost_limit_usd = 0.10 in configs/models.yaml, which cut off a long GPT-6.2 Astra answer)
REAL_COST_LIMIT = 1.00


def answered_figures(folder) -> set[str]:
    """Figures with a sample that finished without error and has an answer, in any log under `folder`."""
    from inspect_ai.log import list_eval_logs, read_eval_log

    done: set[str] = set()
    if not folder.exists():
        return done
    for info in list_eval_logs(str(folder), recursive=True):
        for s in read_eval_log(info).samples or []:
            if not s.error and s.output and s.output.completion:
                done.add(s.metadata.get("figure") or str(s.id))
    return done


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", default=DEFAULT_MODELS)
    ap.add_argument("--reasoning", default="minimal")
    ap.add_argument("--experiments", nargs="*", help="only these canonical Experiments (default: all present)")
    ap.add_argument("--all-figures", action="store_true",
                    help="every imported figure (default: the benchmark set chosen by figextract.real_select)")
    ap.add_argument("--only-missing", action="store_true",
                    help="skip figures this model setting already answered without error in the log dir")
    ap.add_argument("--limit", type=int, help="at most N figures per Experiment (pilot)")
    ap.add_argument("--image-detail", choices=["auto", "low", "high"], default="high")
    ap.add_argument("--max-connections", type=int, default=10)
    ap.add_argument("--cost-limit", type=float, default=REAL_COST_LIMIT,
                    help=f"per-figure cost limit in US$ (default {REAL_COST_LIMIT})")
    ap.add_argument("--max-usd", type=float, default=10.0, help="refuse if this run's estimate exceeds it")
    ap.add_argument("--log-dir", help="under data/run_logs/ (default: real, or real_mock for mockllm)")
    ap.add_argument("--yes", action="store_true", help="actually run (otherwise estimate only)")
    args = ap.parse_args()

    figs = load_figures()
    n_all = len(figs)
    if not args.all_figures:
        sel = selected_figures()  # also writes data/figures_real/selection.csv
        figs = figs[figs["Figure"].isin(sel.loc[sel["Selected"], "Figure"])]
        print(f"benchmark set (figextract.real_select): {len(figs)} of {n_all} imported figures")
    if args.experiments:
        figs = figs[figs["Experiment"].isin(args.experiments)]
    by_exp = {e: list(g["Figure"])[: args.limit] if args.limit else list(g["Figure"])
              for e, g in figs.groupby("Experiment")}
    n_fig = sum(len(v) for v in by_exp.values())
    print(f"{n_fig} figures in {len(by_exp)} Experiments from {figs['DOI'].nunique()} papers")
    for e, v in by_exp.items():
        print(f"  {e:42s} {len(v):4d}")

    mock = all(m.startswith("mockllm") for m in args.models)
    log_dir = LOGS_DIR / (args.log_dir or ("real_mock" if mock else "real"))
    plan = {m: by_exp for m in args.models}  # model -> {Experiment: figures}
    if args.only_missing:
        for m in args.models:
            done = answered_figures(log_dir / model_dir(m, args.reasoning))
            plan[m] = {e: [f for f in v if f not in done] for e, v in by_exp.items()}
            plan[m] = {e: v for e, v in plan[m].items() if v}
            print(f"{m}: {len(done)} figures already answered, {sum(len(v) for v in plan[m].values())} to run")
    total = 0.0
    if not mock:
        pricing = budget.load_pricing()
        if any(m not in pricing for m in args.models):
            pricing = budget.fetch_pricing(sorted(set(args.models) | set(pricing)))
        rows = budget.ledger()
        for m in args.models:
            n_fig = sum(len(v) for v in plan[m].values())
            # tokens measured on this model's real-figure logs if any, else its synthetic logs x REAL_TOKEN_FACTOR
            real_rows = [r for r in rows if r.style == DATASET_MARKER and r.model == m]
            if sum(r.calls for r in real_rows) >= budget.MIN_MEASURED_CALLS:
                e = budget.estimate_cost(m, [None], n_fig, args.reasoning, DATASET_MARKER, args.image_detail, real_rows)
                cost, src = e.cost, e.source + " (real figures)"
            else:
                e = budget.estimate_cost(m, ["_"], n_fig, args.reasoning, "baseline", args.image_detail, rows)
                cost, src = e.cost * REAL_TOKEN_FACTOR, e.source + f" (synthetic x{REAL_TOKEN_FACTOR})"
            total += cost
            print(f"{m:45s} effort={args.reasoning:8s} calls={n_fig:5d} est=${cost:.3f}  [{src}]")
        print(f"estimate ${total:.3f} (max ${args.max_usd:.2f} for this run)")
        if total > args.max_usd:
            sys.exit("REFUSED: estimate exceeds --max-usd")
    if not args.yes:
        print("dry run; pass --yes to execute")
        return

    load_dotenv(ROOT / ".env")
    budget.register_costs()
    from inspect_ai import eval as inspect_eval
    from inspect_ai import task_with
    from inspect_ai.model import GenerateConfig, get_model

    from .export import organize_logs
    from .real_tasks import figextract_real

    cost_limit = None if mock else args.cost_limit
    task_objs = []
    for m in args.models:
        model = get_model(m, config=GenerateConfig(reasoning_effort=args.reasoning, max_connections=args.max_connections))
        task_objs += [
            task_with(figextract_real(experiment=e, figures=v, image_detail=args.image_detail, cost_limit=cost_limit),
                      model=model)
            for e, v in plan[m].items()
        ]
    if not task_objs:
        print("nothing to run")
        return
    logs = inspect_eval(task_objs, log_dir=str(log_dir), max_tasks=len(task_objs), fail_on_error=0.2,
                        tags=["real"], display="plain")
    organize_logs(log_dir, paths=[lg.location for lg in logs])
    bad = [lg for lg in logs if lg.status != "success"]
    for lg in bad:
        print(f"WARNING: {lg.eval.task} {lg.status}: {lg.error.message if lg.error else ''}")
    if not mock:
        print(f"spent so far in {log_dir}: ${budget.spent(log_dir):.3f}")


if __name__ == "__main__":
    main()
