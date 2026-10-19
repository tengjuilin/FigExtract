"""Task specifications: one TaskSpec per benchmark task.

Tasks are the full factorial of plot kind × orientation × error bars × raw points × design × axis
scale (minus combinations that make no sense), plus the pie chart. Archive task IDs resolve as aliases.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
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


KINDS: list[PlotKind] = ["bar", "mean", "line", "point", "box", "violin"]
ALWAYS_ERROR = {"mean", "box", "violin"}  # error bars / whiskers / quartiles are part of the plot
NEVER_POINTS = {"point"}  # point plots conventionally show no raw data points
LOG_AXIS = (1e-2, 1e2)

# archive task IDs (archive/ folders, old logs) -> factorial task names
ARCHIVE_ALIASES = {
    "01_barplot_vertical": "barplot_vertical",
    "02_barplot_horizontal": "barplot_horizontal",
    "03_barplot_vertical_error": "barplot_vertical_error",
    "04_barplot_horizontal_error": "barplot_horizontal_error",
    "05_barplot_vertical_error_point": "barplot_vertical_error_point",
    "06_barplot_horizontal_error_point": "barplot_horizontal_error_point",
    "09_barplot_vertical_error_point_complex": "barplot_vertical_error_point_complex",
    "10_barplot_horizontal_error_point_complex": "barplot_horizontal_error_point_complex",
    "13_meanplot_vertical_error": "meanplot_vertical_error",
    "14_meanplot_horizontal_error": "meanplot_horizontal_error",
    "15_meanplot_vertical_error_point": "meanplot_vertical_error_point",
    "16_meanplot_horizontal_error_point": "meanplot_horizontal_error_point",
    "19_meanplot_vertical_error_point_complex": "meanplot_vertical_error_point_complex",
    "20_meanplot_horizontal_error_point_complex": "meanplot_horizontal_error_point_complex",
    "21_lineplot_vertical": "lineplot_vertical",
    "22_lineplot_horizontal": "lineplot_horizontal",
    "23_lineplot_vertical_error": "lineplot_vertical_error",
    "24_lineplot_horizontal_error": "lineplot_horizontal_error",
    "27_lineplot_vertical_error_point_complex": "lineplot_vertical_error_point_complex",
    "28_lineplot_horizontal_error_point_complex": "lineplot_horizontal_error_point_complex",
    "33_pointplot_vertical_error": "pointplot_vertical_error",
    "34_pointplot_horizontal_error": "pointplot_horizontal_error",
    # archive named every complex task "_error_point_complex"; its pointplots draw no raw points
    "37_pointplot_vertical_error_point_complex": "pointplot_vertical_error_complex",
    "38_pointplot_horizontal_error_point_complex": "pointplot_horizontal_error_complex",
    "50_boxplot_horizontal_error_point_complex": "boxplot_horizontal_error_point_complex",
    "60_violinplot_horizontal_error_point_complex": "violinplot_horizontal_error_point_complex",
    "79_pie": "pie",
    "101_barplot_vertical_log": "barplot_vertical_log",
}
# archive tasks that had figure-generation code (the rest of the factorial is reconstructed)
ARCHIVE_CODED = {ARCHIVE_ALIASES[k] for k in (
    "01_barplot_vertical", "10_barplot_horizontal_error_point_complex",
    "20_meanplot_horizontal_error_point_complex", "38_pointplot_horizontal_error_point_complex",
    "50_boxplot_horizontal_error_point_complex", "60_violinplot_horizontal_error_point_complex",
    "79_pie", "101_barplot_vertical_log",
)}


def task_name(kind: str, orientation: str, error: bool, points: bool, complex_: bool, log: bool) -> str:
    return (
        f"{kind}plot_{orientation}" + ("_error" if error else "") + ("_point" if points else "")
        + ("_complex" if complex_ else "") + ("_log" if log else "")
    )


def _variants() -> list[TaskSpec]:
    """Full factorial: kind × orientation × error × points × design × axis, minus invalid cells."""
    specs: list[TaskSpec] = []
    for kind, orient, error, points, complex_, log in product(
        KINDS, ("vertical", "horizontal"), (False, True), (False, True), (False, True), (False, True)
    ):
        if (kind in ALWAYS_ERROR and not error) or (kind in NEVER_POINTS and points):
            continue
        # one value per group when nothing shows the replicates (archive 01/21/101); else 20 replicates
        design = "complex" if complex_ else ("replicate" if error or points else "simple")
        n_x1, n_x2 = ((5, 3) if kind == "point" else (3, 3)) if complex_ else (10, 1)
        name = task_name(kind, orient, error, points, complex_, log)
        lo, hi = LOG_AXIS if log else (0.0, 100.0)
        specs.append(
            TaskSpec(
                name=name, plot_kind=kind, orientation=orient, design=design, error=error, points=points,
                yscale="log" if log else "linear", n_x1=n_x1, n_x2=n_x2, axis_min=lo, axis_max=hi,
                reconstructed=name not in ARCHIVE_CODED,
            )
        )
    specs.append(TaskSpec("pie", "pie", "none", "simple", n_x1=5))
    return specs


TASKS: dict[str, TaskSpec] = {s.name: s for s in _variants()}
# TODO(user): "y_barplot_horizontal_error_point_complex_rot" exists in the archive meta-analysis
# but its definition is unknown; add it here once specified.


def get_spec(name: str) -> TaskSpec:
    try:
        return TASKS[ARCHIVE_ALIASES.get(name, name)]
    except KeyError as e:
        raise KeyError(f"Unknown task {name!r}. Known: {sorted(TASKS)}") from e
