"""Inspect task.

Usage::

    uv run inspect eval src/figextract/tasks.py@figextract -T task=barplot_vertical --model mockllm/model

Prefer `python -m figextract.run` for real models: it enforces the budget and sets cost data.
"""

from __future__ import annotations

import pandas as pd
from inspect_ai import Epochs, Task, task
from inspect_ai.dataset import MemoryDataset, Sample
from inspect_ai.model import ChatMessageUser, ContentImage, ContentText, GenerateConfig
from inspect_ai.solver import generate

from figextract.generate import generate_task, task_dir
from figextract.prompts import build_prompt
from figextract.scoring import figextract_scorer, nanmean_reducer
from figextract.specs import get_spec
from figextract.style import get_style

DEFAULT_N_FIGURES = 25
DEFAULT_EPOCHS = 1
DEFAULT_MAX_TOKENS = 2**16  # reasoning models can spend thousands of tokens before the CSV; billing is per token used


def build_dataset(
    task_name: str, n_figures: int, prompt: str, first_figure: int = 0, style: str = "baseline",
    image_detail: str = "high",
) -> MemoryDataset:
    spec = get_spec(task_name)
    d = task_dir(task_name, style)
    last = first_figure + n_figures - 1
    if not (d / "figures" / f"{last}.png").exists() or not (d / "truth" / f"{last}.csv").exists():
        generate_task(spec, last + 1, style)
    text = build_prompt(spec, prompt)
    samples = []
    for i in range(first_figure, first_figure + n_figures):
        truth = pd.read_csv(d / "truth" / f"{i}.csv", dtype={c: str for c in spec.group_columns})
        samples.append(
            Sample(
                id=f"{task_name}-{i}",
                input=[
                    ChatMessageUser(
                        content=[
                            ContentText(text=text),
                            ContentImage(image=str((d / "figures" / f"{i}.png").resolve()), detail=image_detail),
                        ]
                    )
                ],
                target=truth.to_csv(index=False),
                metadata={"task": task_name, "img_idx": i, "truth": truth.to_dict(orient="list")},
            )
        )
    return MemoryDataset(samples, name=task_name)


@task
def figextract(
    task: str = "barplot_vertical",
    n_figures: int = DEFAULT_N_FIGURES,
    epochs: int = DEFAULT_EPOCHS,
    prompt: str = "v1_unified",
    first_figure: int = 0,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    style: str = "baseline",
    image_detail: str = "high",
    cost_limit: float | None = None,
) -> Task:
    spec = get_spec(task)
    return Task(
        dataset=build_dataset(task, n_figures, prompt, first_figure, get_style(style).name, image_detail),
        solver=generate(),
        scorer=figextract_scorer(task),
        epochs=Epochs(epochs, nanmean_reducer()),
        config=GenerateConfig(max_tokens=max_tokens, cache_prompt=False),
        cost_limit=cost_limit,
        name=f"figextract_{task}",
        metadata={"task": task, "prompt": prompt, "style": style, "image_detail": image_detail, "spec": spec.__dict__},
    )
