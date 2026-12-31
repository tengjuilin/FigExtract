"""Figure-appearance ablation parameters.

A `FigureStyle` changes how figures look (resolution, size, markers, colors, group order, group
density) without changing the task. The default style `baseline` reproduces the benchmark figures
byte-for-byte. Same seeds + different style = paired comparisons against the baseline figures.

Styled data lives in data/figures_synthetic/_styles/<style>/<task>/ so the baseline data is never touched.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Literal

from .specs import TaskSpec

MAX_HUE = 3  # hue labels X, Y, Z
MAX_GROUPS = 26  # group labels A-Z


@dataclass(frozen=True)
class FigureStyle:
    name: str = "baseline"
    # resolution / size
    dpi: int = 150  # pixels per inch of the saved PNG
    fig_scale: float = 1.0  # multiplies the figure size in inches (text size is fixed, so it shrinks relatively)
    figsize: tuple[float, float] | None = None  # explicit inches (width, height); None = 5x5 (6x5 complex) × fig_scale
    # markers (swarm points, line/point-plot markers, simple-design markers)
    marker_scale: float = 1.0  # multiplies marker size
    marker: str = "o"  # matplotlib marker shape for points and line vertices
    # colors
    palette: str | None = None  # seaborn palette name (hue palette, or first color when there is no hue); None = defaults
    # group order and density
    sort_groups: Literal["none", "asc", "desc"] = "none"  # order groups by mean along the axis (none = random seed order)
    n_groups: int | None = None  # categorical groups per axis (None = task default: 10, 3 complex, 5 pointplot-complex)
    n_hue: int | None = None  # hue levels in complex designs (None = 3)

    def __post_init__(self) -> None:
        if self.n_groups is not None and not 1 <= self.n_groups <= MAX_GROUPS:
            raise ValueError(f"n_groups must be in 1..{MAX_GROUPS}")
        if self.n_hue is not None and not 1 <= self.n_hue <= MAX_HUE:
            raise ValueError(f"n_hue must be in 1..{MAX_HUE}")
        if self.sort_groups not in ("none", "asc", "desc"):
            raise ValueError("sort_groups must be none|asc|desc")

    @property
    def is_baseline(self) -> bool:
        return self == BASELINE

    def apply(self, spec: TaskSpec) -> TaskSpec:
        """Task spec with this style's group counts (truth/score columns are unaffected)."""
        n_x1 = self.n_groups or spec.n_x1
        n_x2 = (self.n_hue or spec.n_x2) if spec.design == "complex" else spec.n_x2
        return replace(spec, n_x1=n_x1, n_x2=n_x2)


BASELINE = FigureStyle()

STYLES: dict[str, FigureStyle] = {s.name: s for s in [
    BASELINE,
    # resolution
    FigureStyle("dpi_50", dpi=50), FigureStyle("dpi_75", dpi=75), FigureStyle("dpi_300", dpi=300),
    # size
    FigureStyle("size_0.5x", fig_scale=0.5), FigureStyle("size_1.5x", fig_scale=1.5),
    FigureStyle("size_2x", fig_scale=2.0),
    # markers
    FigureStyle("marker_small", marker_scale=0.5), FigureStyle("marker_large", marker_scale=2.0),
    FigureStyle("marker_square", marker="s"), FigureStyle("marker_triangle", marker="^"),
    FigureStyle("marker_cross", marker="X"),
    # colors
    FigureStyle("palette_pastel", palette="pastel"), FigureStyle("palette_dark", palette="dark"),
    FigureStyle("palette_colorblind", palette="colorblind"), FigureStyle("palette_gray", palette="gray"),
    # group order
    FigureStyle("sorted_asc", sort_groups="asc"), FigureStyle("sorted_desc", sort_groups="desc"),
    # density of experimental groups
    FigureStyle("groups_5", n_groups=5), FigureStyle("groups_15", n_groups=15), FigureStyle("groups_20", n_groups=20),
    FigureStyle("hue_2", n_hue=2),
]}


def get_style(name: str | FigureStyle | None) -> FigureStyle:
    if isinstance(name, FigureStyle):
        return name
    try:
        return STYLES[name or "baseline"]
    except KeyError as e:
        raise KeyError(f"Unknown style {name!r}. Known: {sorted(STYLES)}") from e
