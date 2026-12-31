"""Inspect task for the real-figure benchmark (data/figures_real, see data/figures_real/CLAUDE.md).

One Inspect task per canonical `Experiment`; its samples are every real figure of that Experiment across
all imported papers (``data/figures_real/**/output/figures.csv``). Prompt, parser and per-value errors are the
synthetic benchmark's (`v1_unified`, `parse_completion`, `value_errors`); the only change is the axis:
``|% screen error|`` uses each figure's own `Axis Min` / `Axis Max` (decades on log axes; pie 100 pp).

Usage (prefer `python -m figextract.real_run`)::

    uv run inspect eval src/figextract/real_tasks.py@figextract_real -T experiment=barplot_vertical_error_point --model mockllm/model
"""

from __future__ import annotations

import dataclasses
from functools import cache
from pathlib import Path

import numpy as np
import pandas as pd
from inspect_ai import Task, task
from inspect_ai.dataset import MemoryDataset, Sample
from inspect_ai.model import ChatMessageUser, ContentImage, ContentText, GenerateConfig
from inspect_ai.scorer import Score, Target, scorer
from inspect_ai.solver import TaskState, generate

from .parsing import normalize_label, parse_completion
from .paths import REAL_DIR
from .prompts import build_prompt
from .scoring import nanmean, nanmedian, summarize
from .specs import TaskSpec, get_spec
from .tasks import DEFAULT_MAX_TOKENS

DATASET_MARKER = "real"  # logged as task arg `style`, so the budget ledger keeps real runs apart from synthetic ones
META_COLS = ["DOI", "Panel", "Plot Title", "Error Bar Type", "Error Bar Level", "Error Bar Symmetric",
             "Axis Min", "Axis Max", "Plot Kind", "Orientation", "Error Bars", "Raw Points", "Design", "Axis"]


@cache
def load_figures(real_dir: Path = REAL_DIR) -> pd.DataFrame:
    """All imported real figures: figures.csv rows + `Figure` (PNG stem), `png`, `truth_csv` paths."""
    frames = []
    for f in sorted(Path(real_dir).glob("*/output/figures.csv")):
        d = pd.read_csv(f)
        out = f.parent
        d["Figure"] = d["File"].map(lambda x: Path(x).stem)
        d["png"] = d["File"].map(lambda x, o=out: str((o / "figures" / x).resolve()))
        d["truth_csv"] = d["Figure"].map(lambda x, o=out: str((o / "truth" / f"{x}.csv").resolve()))
        frames.append(d)
    if not frames:
        raise FileNotFoundError(f"no {real_dir}/*/output/figures.csv (run figextract.real_import first)")
    figs = pd.concat(frames, ignore_index=True)
    dup = figs["Figure"][figs["Figure"].duplicated()]
    if len(dup):
        raise ValueError(f"duplicate figure keys: {sorted(dup)}")
    return figs


def figure_spec(experiment: str, axis_min: float | None, axis_max: float | None) -> TaskSpec:
    """The Experiment's spec with this figure's value axis (pie keeps 0-100)."""
    spec = get_spec(experiment)
    if spec.plot_kind == "pie" or pd.isna(axis_min) or pd.isna(axis_max):
        return spec
    return dataclasses.replace(spec, axis_min=float(axis_min), axis_max=float(axis_max))


def real_value_errors(pred: pd.DataFrame, truth: pd.DataFrame, spec: TaskSpec) -> pd.DataFrame:
    """`scoring.value_errors` for real truth, which can hold genuine zeros (e.g. SD = 0) and blanks:
    % relative error is NaN where truth is 0, % screen error on log axes is NaN where a value is <= 0."""
    truth, pred = truth.copy(), pred.copy()
    for c in spec.group_columns:
        truth[c] = truth[c].map(normalize_label)
        pred[c] = pred[c].map(normalize_label)
    m = truth.merge(pred, on=spec.group_columns, how="left", suffixes=(" Ground Truth", " Annotated"))
    out = []
    for st in spec.stats:
        t = m[f"{st} Ground Truth"].astype(float).to_numpy()
        p = m[f"{st} Annotated"].astype(float).to_numpy()
        err = p - t
        with np.errstate(divide="ignore", invalid="ignore"):
            rel = np.where(t != 0, err / t * 100, np.nan)
            if spec.yscale == "log":
                ok = (p > 0) & (t > 0)
                screen = np.where(ok, (np.log10(np.where(ok, p, 1)) - np.log10(np.where(ok, t, 1))) / spec.axis_span * 100, np.nan)
            else:
                screen = err / spec.axis_span * 100
        out.append(m[spec.group_columns].assign(**{"Stat": st, "Ground Truth": t, "Annotated": p, "Error": err,
                                                   "Percent Error": rel, "Percent Screen Error": screen}))
    # row order as scoring.value_errors: by group, then stat
    return (pd.concat(out).rename_axis("_row").reset_index()
            .sort_values(["_row", "Stat"], key=lambda c: c if c.name == "_row" else c.map(spec.stats.index))
            .drop(columns="_row").reset_index(drop=True))


def order_value_errors(pred: pd.DataFrame, truth: pd.DataFrame, spec: TaskSpec) -> pd.DataFrame | None:
    """Secondary, lenient matching: pair answer rows with truth rows by position (both in figure order),
    ignoring labels. None when the row counts differ. For figures whose truth labels are composed by the
    extractor rather than printed (e.g. "-/+" condition matrices under the axis)."""
    if pred is None or len(pred) != len(truth):
        return None
    pred = pred.reset_index(drop=True).copy()
    for c in spec.group_columns:
        pred[c] = truth[c].to_numpy()
    return real_value_errors(pred, truth, spec)


def _clean(v):
    return None if pd.isna(v) else (v.item() if hasattr(v, "item") else v)


def read_truth(path, spec) -> pd.DataFrame:
    """A truth CSV with group labels kept verbatim: pandas would read labels such as "None" or "NA" as missing."""
    return pd.read_csv(path, dtype={c: str for c in spec.group_columns}, keep_default_na=False,
                       na_values={c: [""] for c in spec.stats})


def build_real_dataset(experiment: str, figures: list[str] | None = None, image_detail: str = "high") -> MemoryDataset:
    spec = get_spec(experiment)
    rows = load_figures()
    rows = rows[rows["Experiment"] == experiment]
    if figures:
        rows = rows[rows["Figure"].isin(figures)]
    text = build_prompt(spec, "v1_unified")  # unchanged for real figures (data/figures_real/CLAUDE.md)
    samples = []
    for _, r in rows.iterrows():
        truth = read_truth(r["truth_csv"], spec)
        samples.append(Sample(
            id=r["Figure"],
            input=[ChatMessageUser(content=[ContentText(text=text), ContentImage(image=r["png"], detail=image_detail)])],
            target=truth.to_csv(index=False),
            metadata={"experiment": experiment, "figure": r["Figure"], "truth": truth.to_dict(orient="list"),
                      **{c: _clean(r[c]) for c in META_COLS if c in r}},
        ))
    return MemoryDataset(samples, name=f"real_{experiment}")


@scorer(metrics={"*": [nanmean(), nanmedian()]})
def figextract_real_scorer(experiment: str):
    async def score(state: TaskState, target: Target) -> Score:
        m = state.metadata
        spec = figure_spec(experiment, m.get("Axis Min"), m.get("Axis Max"))
        completion = state.output.completion
        parsed = parse_completion(completion, spec)
        errors = real_value_errors(parsed.df, pd.DataFrame(m["truth"]), spec) if parsed.ok else None
        return Score(
            value=summarize(errors, spec, parsed.ok),
            answer=completion,
            explanation=parsed.error or "; ".join(parsed.notes) or None,
            metadata={"values": errors.to_dict(orient="records") if errors is not None else [],
                      "n_pred_rows": 0 if parsed.df is None else len(parsed.df)},
        )

    return score


@task
def figextract_real(
    experiment: str = "barplot_vertical_error_point",
    figures: list[str] | None = None,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    image_detail: str = "high",
    cost_limit: float | None = None,
    style: str = DATASET_MARKER,
) -> Task:
    return Task(
        dataset=build_real_dataset(experiment, figures, image_detail),
        solver=generate(),
        scorer=figextract_real_scorer(experiment),
        config=GenerateConfig(max_tokens=max_tokens, cache_prompt=False),
        cost_limit=cost_limit,
        name=f"figextract_real_{experiment}",
        metadata={"experiment": experiment, "prompt": "v1_unified", "dataset": "real", "image_detail": image_detail},
    )
