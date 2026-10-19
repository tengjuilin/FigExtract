"""Task specifications: one TaskSpec per benchmark task (ported from archive/ task folders)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

PlotKind = Literal["bar", "mean", "point", "line", "box", "violin", "pie"]
Design = Literal["simple", "replicate", "complex"]
Orientation = Literal["vertical", "horizontal", "none"]

# statistic name -> definition used in prompts
STAT_DEFINITIONS = {
    "Mean": "the mean of the group (bar height, marker position, or line vertex)",
    "SD": "the standard deviation, i.e. the half-length of the error bar (the ± value), NOT the error bar endpoint",
    "Median": "the median of the group",
    "Q1": "the first quartile (25th percentile) of the group",
    "Q3": "the third quartile (75th percentile) of the group",
    "Value": "the percentage of the whole represented by the slice (all slices sum to 100)",
}


@dataclass(frozen=True)
class TaskSpec:
    name: str
    plot_kind: PlotKind
    orientation: Orientation
    design: Design
    error: bool = False  # SD error bars drawn
    points: bool = False  # raw replicate points overlaid (swarm)
    yscale: Literal["linear", "log"] = "linear"
    n_x1: int = 10  # groups on the categorical axis
    n_x2: int = 1  # hue groups (complex designs only)
    n_replicate: int = 20
    axis_min: float = 0.0
    axis_max: float = 100.0
    reconstructed: bool = False  # True if no archive figure-generation code existed for this task

    @property
    def stats(self) -> list[str]:
        if self.plot_kind == "pie":
            return ["Value"]
        if self.plot_kind in ("box", "violin"):
            return ["Median", "Q1", "Q3"]
        return ["Mean", "SD"] if self.error else ["Mean"]

    @property
    def group_columns(self) -> list[str]:
        return ["Group X", "Group Hue"] if self.design == "complex" else ["Group"]

    @property
    def columns(self) -> list[str]:
        return self.group_columns + self.stats

    @property
    def axis_span(self) -> float:
        """Screen span used for percent screen error (decades for log axes)."""
        if self.yscale == "log":
            import math

            return math.log10(self.axis_max) - math.log10(self.axis_min)
        return self.axis_max - self.axis_min

    @property
    def value_axis(self) -> str:
        return {"vertical": "y", "horizontal": "x"}.get(self.orientation, "")

    def x1_labels(self) -> list[str]:
        return [chr(65 + i) for i in range(self.n_x1)]  # A, B, C, ...

    def x2_labels(self) -> list[str]:
        return [chr(65 + 23 + i) for i in range(self.n_x2)]  # X, Y, Z


def _variants() -> list[TaskSpec]:
    specs: list[TaskSpec] = []
    # (number vertical, number horizontal, kind, design, error, points, reconstructed_v, reconstructed_h)
    table = [
        (1, 2, "bar", "simple", False, False, False, True),
        (3, 4, "bar", "replicate", True, False, True, True),
        (5, 6, "bar", "replicate", True, True, True, True),
        (9, 10, "bar", "complex", True, True, True, False),
        (13, 14, "mean", "replicate", True, False, True, True),
        (15, 16, "mean", "replicate", True, True, True, True),
        (19, 20, "mean", "complex", True, True, True, False),
        (21, 22, "line", "simple", False, False, True, True),
        (23, 24, "line", "replicate", True, False, True, True),
        (27, 28, "line", "complex", True, True, True, True),
        (33, 34, "point", "replicate", True, False, True, True),
        (37, 38, "point", "complex", True, False, True, False),
    ]
    for nv, nh, kind, design, error, points, rec_v, rec_h in table:
        for num, orient, rec in ((nv, "vertical", rec_v), (nh, "horizontal", rec_h)):
            # archive naming: complex tasks are always "_error_point_complex", even the
            # pointplot ones, which draw no raw points (archive 38)
            if design == "complex":
                suffix = "_error_point_complex"
            else:
                suffix = ("_error" if error else "") + ("_point" if points else "")
            name = f"{num:02d}_{kind}plot_{orient}{suffix}"
            n_x1, n_x2 = (10, 1)
            if design == "complex":
                n_x1, n_x2 = (5, 3) if kind == "point" else (3, 3)
            specs.append(
                TaskSpec(
                    name=name,
                    plot_kind=kind,
                    orientation=orient,
                    design=design,
                    error=error,
                    points=points,
                    n_x1=n_x1,
                    n_x2=n_x2,
                    reconstructed=rec,
                )
            )
    specs += [
        TaskSpec(
            "50_boxplot_horizontal_error_point_complex", "box", "horizontal", "complex",
            error=False, points=True, n_x1=3, n_x2=3,
        ),
        TaskSpec(
            "60_violinplot_horizontal_error_point_complex", "violin", "horizontal", "complex",
            error=False, points=True, n_x1=3, n_x2=3,
        ),
        TaskSpec("79_pie", "pie", "none", "simple", n_x1=5),
        TaskSpec(
            "101_barplot_vertical_log", "bar", "vertical", "simple",
            yscale="log", axis_min=1e-2, axis_max=1e2,
        ),
    ]
    return specs


TASKS: dict[str, TaskSpec] = {s.name: s for s in _variants()}
# TODO(user): "y_barplot_horizontal_error_point_complex_rot" exists in the archive meta-analysis
# but its definition is unknown; add it here once specified.


def get_spec(name: str) -> TaskSpec:
    try:
        return TASKS[name]
    except KeyError as e:
        raise KeyError(f"Unknown task {name!r}. Known: {sorted(TASKS)}") from e
