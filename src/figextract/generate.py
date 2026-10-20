"""Render benchmark figures and ground truth.

    uv run python -m figextract.generate --all [--n-figures 25] [--contact-sheet]
    uv run python -m figextract.generate 01_barplot_vertical 79_pie

Layout: data/<task>/figures/{i}.png, data/<task>/truth/{i}.csv, data/<task>/raw/{i}.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

from .data_gen import make_data
from .plotting import render
from .specs import TASKS, TaskSpec, get_spec
from .style import BASELINE, STYLES, FigureStyle, get_style

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
DEFAULT_N_FIGURES = 25


def task_dir(task: str, style: str | FigureStyle | None = None) -> Path:
    """Data folder of a task; archive aliases share the canonical task's data, styled variants live apart."""
    style = get_style(style)
    root = DATA_DIR if style.is_baseline else DATA_DIR / "_styles" / style.name
    return root / get_spec(task).name


def generate_task(spec: TaskSpec, n_figures: int = DEFAULT_N_FIGURES, style: str | FigureStyle | None = None) -> Path:
    style = get_style(style)
    out = task_dir(spec.name, style)
    spec = style.apply(spec)
    for sub in ("figures", "truth", "raw"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    for i in range(n_figures):
        raw, truth = make_data(spec, i, style)
        raw.to_csv(out / "raw" / f"{i}.csv", index=False)
        truth.to_csv(out / "truth" / f"{i}.csv", index=False)
        render(spec, raw, out / "figures" / f"{i}.png", style)
    return out


def contact_sheet(tasks: list[str], img_idx: int = 0, path: Path | None = None, style=None) -> Path:
    import math

    import matplotlib.image as mpimg
    import matplotlib.pyplot as plt

    style = get_style(style)
    path = path or DATA_DIR / f"contact_sheet_{img_idx}{'' if style.is_baseline else '_' + style.name}.png"
    cols = 6
    rows = math.ceil(len(tasks) / cols)
    fig, axs = plt.subplots(rows, cols, figsize=(cols * 3.2, rows * 3))
    for ax in axs.flat:
        ax.axis("off")
    for ax, t in zip(axs.flat, tasks):
        ax.imshow(mpimg.imread(task_dir(t, style) / "figures" / f"{img_idx}.png"))
        ax.set_title(t, fontsize=6)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("tasks", nargs="*")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--n-figures", type=int, default=DEFAULT_N_FIGURES)
    ap.add_argument("--contact-sheet", action="store_true")
    ap.add_argument("--style", default="baseline", choices=sorted(STYLES), help="figure-appearance ablation preset")
    args = ap.parse_args()
    tasks = sorted(TASKS) if args.all else args.tasks
    if not tasks:
        ap.error("give task names or --all")
    style = get_style(args.style)
    for t in tasks:
        print(f"generating {t} -> {generate_task(get_spec(t), args.n_figures, style)}")
    if args.contact_sheet:
        print(f"contact sheet -> {contact_sheet(tasks, style=style)}")


if __name__ == "__main__":
    main()
