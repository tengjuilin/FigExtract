"""Spend control.

    uv run python -m figextract.budget pricing    # refresh configs/pricing.yaml from OpenRouter
    uv run python -m figextract.budget status     # ledger: actual spend recorded in logs/
    uv run python -m figextract.budget meta       # refresh configs/model_meta.yaml (open weights, release date)

The ledger sums model usage cost over every eval log under logs/ (mock logs excluded). Where
Inspect did not record total_cost, cost is recomputed from token counts and pricing.yaml.
The OpenRouter key credit limit (set by the user on openrouter.ai) is the only hard guarantee.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import requests
import yaml

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "configs" / "models.yaml"
PRICING = ROOT / "configs" / "pricing.yaml"
MODEL_META = ROOT / "configs" / "model_meta.yaml"
RESULTS = ROOT / "results" / "full"
LOG_DIR = ROOT / "logs"

# a-priori per-call token estimates, replaced by measured means once logs exist
EST_INPUT_TOKENS = 1600  # ~1.1-1.3k image tokens + prompt
EST_OUTPUT_TOKENS = {"none": 400, "minimal": 800, "low": 1500, "medium": 3500, "high": 6000}


def load_config() -> dict:
    return yaml.safe_load(CONFIG.read_text())


def fetch_pricing(model_ids: list[str]) -> dict:
    data = requests.get("https://openrouter.ai/api/v1/models", timeout=30).json()["data"]
    by_id = {m["id"]: m["pricing"] for m in data}
    old = yaml.safe_load(PRICING.read_text()) if PRICING.exists() else {}
    out = {}
    for mid in model_ids:
        p = by_id.get(mid.removeprefix("openrouter/"))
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


def _usage_cost(model: str, u, pricing: dict) -> float:
    if u.total_cost is not None:
        return float(u.total_cost)
    p = pricing.get(model)
    if p is None:
        return 0.0
    return (u.input_tokens * p["input"] + u.output_tokens * p["output"]) / 1e6


@dataclass
class LedgerRow:
    log: str
    model: str
    calls: int
    input_tokens: int
    output_tokens: int
    cost: float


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
        for model, u in (log.stats.model_usage or {}).items():
            if model.startswith("mockllm"):
                continue
            rows.append(
                LedgerRow(info.name, model, calls, u.input_tokens, u.output_tokens, _usage_cost(model, u, pricing))
            )
    return rows


def spent(log_dir: Path = LOG_DIR) -> float:
    return sum(r.cost for r in ledger(log_dir))


def measured_tokens(model: str) -> tuple[float, float] | None:
    """Mean (input, output) tokens per call for a model, from existing logs."""
    rows = [r for r in ledger() if r.model == model and r.calls > 0]
    n = sum(r.calls for r in rows)
    if n < 10:
        return None
    return sum(r.input_tokens for r in rows) / n, sum(r.output_tokens for r in rows) / n


def estimate_cost(model: str, n_calls: int, reasoning_effort: str = "minimal") -> float:
    p = load_pricing()[model]
    meas = measured_tokens(model) if reasoning_effort in ("none", "minimal") else None
    tin, tout = meas or (EST_INPUT_TOKENS, EST_OUTPUT_TOKENS.get(reasoning_effort, 6000))
    return n_calls * (tin * p["input"] + tout * p["output"]) / 1e6


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["pricing", "status", "meta"])
    args = ap.parse_args()
    cfg = load_config()
    if args.cmd == "pricing":
        print(yaml.safe_dump(fetch_pricing([m["id"] for m in cfg["models"]])))
    elif args.cmd == "meta":
        # dev models + every benchmark model folder (results/<root>/<provider:model>@<effort>/)
        ids = {m["id"] for m in cfg["models"]} | {d.name.split("@")[0].replace(":", "/") for d in RESULTS.parent.glob("*/*:*") if d.is_dir()}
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
