"""Spend control.

    uv run python -m figextract.budget pricing    # refresh configs/pricing.yaml from OpenRouter
    uv run python -m figextract.budget status     # ledger: actual spend recorded in data/run_logs/
    uv run python -m figextract.budget meta       # refresh configs/model_meta.yaml (open weights, release date)

The ledger sums model usage cost over every eval log under data/run_logs/ (mock logs excluded). Where
Inspect did not record total_cost, cost is recomputed from token counts and pricing.yaml.
The OpenRouter key credit limit (set by the user on openrouter.ai) is the only hard guarantee.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import requests
import yaml

from .paths import CONFIG_DIR, LOGS_DIR, RESULTS_DIR

CONFIG = CONFIG_DIR / "models.yaml"
PRICING = CONFIG_DIR / "pricing.yaml"
MODEL_META = CONFIG_DIR / "model_meta.yaml"
LOG_DIR = LOGS_DIR

# a-priori per-call tokens for a model with no logs (medians over the 23 benchmark models, Nov 2026);
# output tokens at effort e = output at minimal x EFFORT_SCALE[e] (median ratio over the reasoning sweep;
# the spread across models is wide, ~1-16x at xhigh)
EST_INPUT_TOKENS = 1000
EST_OUTPUT_TOKENS = 600
EFFORT_SCALE = {"none": 0.5, "minimal": 1.0, "low": 1.4, "medium": 2.0, "high": 3.5, "xhigh": 4.5, "max": 6.0}
MIN_MEASURED_CALLS = 10


def load_config() -> dict:
    return yaml.safe_load(CONFIG.read_text())


def fetch_pricing(model_ids: list[str]) -> dict:
    data = requests.get("https://openrouter.ai/api/v1/models", timeout=30).json()["data"]
    by_id = {m["id"]: m["pricing"] for m in data}
    old = yaml.safe_load(PRICING.read_text()) if PRICING.exists() else {}
    out = {}
    for mid in model_ids:
        p = by_id.get(mid.removeprefix("openrouter/"))
        if old.get(mid, {}).get("reprice"):  # list price differs from the billed (promotional) price: keep the manual entry
            out[mid] = old[mid]
            continue
        if p is None:  # delisted on OpenRouter: keep the last known price (old logs still need it)
            if mid not in old:
                raise KeyError(f"{mid} is not listed on OpenRouter")
            out[mid] = old[mid]
            continue
        out[mid] = {
            "input": float(p["prompt"]) * 1e6,
            "output": float(p["completion"]) * 1e6,
            "input_cache_write": float(p.get("input_cache_write") or 0) * 1e6,
            "input_cache_read": float(p.get("input_cache_read") or 0) * 1e6,
        }
    PRICING.write_text(yaml.safe_dump(out, sort_keys=True))
    return out


def load_pricing() -> dict:
    return yaml.safe_load(PRICING.read_text()) if PRICING.exists() else {}


def model_meta(m: dict) -> dict:
    """Open weights = OpenRouter lists a Hugging Face repo; release date = the canonical slug's YYYYMMDD
    suffix (OpenRouter's version date), else the date OpenRouter added the model."""
    import datetime as dt
    import re

    hit = re.search(r"-(\d{8})$", m.get("canonical_slug") or "")
    date = dt.datetime.strptime(hit[1], "%Y%m%d").date() if hit else dt.date.fromtimestamp(m["created"])
    return {
        "open_weights": bool(m.get("hugging_face_id")),
        "hugging_face_id": m.get("hugging_face_id") or None,
        "release_date": date.isoformat(),
    }


def fetch_model_meta(model_ids: list[str]) -> dict:
    """Write configs/model_meta.yaml keyed by the export's `Model` (provider/model, no openrouter/ prefix).
    Hand-edits survive only until the next refresh."""
    data = requests.get("https://openrouter.ai/api/v1/models", timeout=30).json()["data"]
    by_id = {m["id"]: m for m in data}
    out = {mid: model_meta(by_id[mid]) for mid in (m.removeprefix("openrouter/") for m in model_ids)}
    MODEL_META.write_text(yaml.safe_dump(out, sort_keys=True))
    return out


def load_model_meta() -> dict:
    return yaml.safe_load(MODEL_META.read_text()) if MODEL_META.exists() else {}


def register_costs() -> None:
    """Make Inspect aware of model prices (required for cost_limit and total_cost)."""
    from inspect_ai.model import ModelCost, ModelInfo, set_model_info

    for mid, p in load_pricing().items():
        set_model_info(mid, ModelInfo(cost=ModelCost(**p)))


def _token_cost(p: dict, tin: float, tout: float, tcr: float = 0, tcw: float = 0) -> float:
    """USD for token counts; `tin` excludes cache reads/writes (Inspect's convention)."""
    return (tin * p["input"] + tout * p["output"]
            + tcr * p.get("input_cache_read", 0) + tcw * p.get("input_cache_write", 0)) / 1e6


def _usage_cost(model: str, u, pricing: dict) -> float:
    p = pricing.get(model)
    if u.total_cost is not None and not (p and p.get("reprice")):  # reprice: logged cost is promotional
        return float(u.total_cost)
    if p is None:
        return 0.0
    return _token_cost(p, u.input_tokens, u.output_tokens, u.input_tokens_cache_read or 0, u.input_tokens_cache_write or 0)


@dataclass
class LedgerRow:
    log: str
    model: str
    calls: int
    input_tokens: int
    output_tokens: int
    cost: float
    cache_read: int = 0
    cache_write: int = 0
    effort: str | None = None
    task: str | None = None
    style: str | None = None
    image_detail: str | None = None


def ledger(log_dir: Path = LOG_DIR) -> list[LedgerRow]:
    from inspect_ai.log import list_eval_logs, read_eval_log

    pricing = load_pricing()
    rows = []
    if not log_dir.exists():
        return rows
    for info in list_eval_logs(str(log_dir), recursive=True):
        if "/mock" in info.name:
            continue
        log = read_eval_log(info, header_only=True)
        if log.stats is None:
            continue
        calls = (log.results.completed_samples if log.results else 0) or 0
        args = log.eval.task_args or {}
        gen = log.eval.model_generate_config
        for model, u in (log.stats.model_usage or {}).items():
            if model.startswith("mockllm"):
                continue
            rows.append(LedgerRow(
                info.name, model, calls, u.input_tokens, u.output_tokens, _usage_cost(model, u, pricing),
                u.input_tokens_cache_read or 0, u.input_tokens_cache_write or 0,
                gen.reasoning_effort if gen else None, args.get("task"), args.get("style", "baseline"),
                args.get("image_detail"),
            ))
    return rows


def spent(log_dir: Path = LOG_DIR, rows: list[LedgerRow] | None = None) -> float:
    return sum(r.cost for r in (ledger(log_dir) if rows is None else rows))


@dataclass
class Estimate:
    cost: float
    source: str  # where the per-call tokens came from


def _per_call(rows: list[LedgerRow]) -> tuple[float, float, float, float]:
    """Mean (input, output, cache read, cache write) tokens per call."""
    n = sum(r.calls for r in rows)
    return tuple(sum(getattr(r, k) for r in rows) / n
                 for k in ("input_tokens", "output_tokens", "cache_read", "cache_write"))


def estimate_cost(model: str, tasks: list[str], calls_per_task: int, reasoning_effort: str = "minimal",
                  style: str = "baseline", image_detail: str = "high",
                  rows: list[LedgerRow] | None = None) -> Estimate:
    """Cost of `calls_per_task` calls on each of `tasks`, at current prices, from tokens measured in logs.

    Tokens come from the closest measured setting of the same model: same effort, style and image detail,
    then relaxing image detail, style, and finally effort (output tokens then rescaled by EFFORT_SCALE from
    the model's lowest measured effort). Within that setting, tasks with logs use their own mean (tasks
    differ ~2x in output length), the rest the setting's mean. A model with no logs uses the a-priori constants.
    """
    p = load_pricing()[model]
    rows = [r for r in (ledger() if rows is None else rows) if r.model == model and r.calls > 0]
    levels = [  # (description, row filter, matches the requested effort)
        ("measured", lambda r: (r.effort, r.style, r.image_detail) == (reasoning_effort, style, image_detail), True),
        ("measured, any image detail", lambda r: (r.effort, r.style) == (reasoning_effort, style), True),
        ("measured, any style", lambda r: r.effort == reasoning_effort, True),
        ("other effort, scaled", lambda r: (r.style, r.image_detail) == (style, image_detail), False),
        ("other effort, any style, scaled", lambda r: True, False),
    ]
    for source, keep, same_effort in levels:
        ref = [r for r in rows if keep(r)]
        if sum(r.calls for r in ref) < MIN_MEASURED_CALLS:
            continue
        scale = 1.0
        if not same_effort:  # rescale from the lowest measured effort; input tokens do not depend on effort
            base = min({r.effort for r in ref}, key=lambda e: EFFORT_SCALE.get(e, 1.0))
            ref = [r for r in ref if r.effort == base]
            scale = EFFORT_SCALE.get(reasoning_effort, 6.0) / EFFORT_SCALE.get(base, 1.0)
            source += f" from {base}"
        mean = _per_call(ref)
        by_task: dict[str, list[LedgerRow]] = {}
        for r in ref:
            by_task.setdefault(r.task, []).append(r)
        cost = 0.0
        for t in tasks:
            tin, tout, tcr, tcw = _per_call(by_task[t]) if t in by_task else mean
            cost += calls_per_task * _token_cost(p, tin, tout * scale, tcr, tcw)
        return Estimate(cost, source)
    tout = EST_OUTPUT_TOKENS * EFFORT_SCALE.get(reasoning_effort, 6.0)
    return Estimate(len(tasks) * calls_per_task * _token_cost(p, EST_INPUT_TOKENS, tout), "a-priori (no logs)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["pricing", "status", "meta"])
    args = ap.parse_args()
    cfg = load_config()
    if args.cmd == "pricing":
        print(yaml.safe_dump(fetch_pricing([m["id"] for m in cfg["models"]])))
    elif args.cmd == "meta":
        # dev models + every benchmark model folder (data/run_results/<root>/<provider:model>@<effort>/)
        ids = {m["id"] for m in cfg["models"]} | {d.name.split("@")[0].replace(":", "/") for d in RESULTS_DIR.glob("*/*:*") if d.is_dir()}
        print(yaml.safe_dump(fetch_model_meta(sorted(ids))))
    else:
        rows = ledger()
        by_model: dict[str, list[LedgerRow]] = {}
        for r in rows:
            by_model.setdefault(r.model, []).append(r)
        for m, rs in by_model.items():
            n = sum(r.calls for r in rs)
            print(f"{m:45s} samples={n:5d} cost=${sum(r.cost for r in rs):7.3f}")
        total = sum(r.cost for r in rows)
        print(f"TOTAL spent ${total:.3f} of ${cfg['budget_cap_usd']:.2f} cap (remaining ${cfg['budget_cap_usd'] - total:.3f})")


if __name__ == "__main__":
    main()
