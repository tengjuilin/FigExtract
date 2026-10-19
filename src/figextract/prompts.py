"""Prompt templates.

v1_unified : one template for every task, filled from TaskSpec (default).
v0_archive : the per-task prompts used in archive/ notebooks, kept for continuity/ablation.
"""

from __future__ import annotations

from .specs import STAT_DEFINITIONS, TaskSpec

# on a log axis the bar from Mean - SD to Mean + SD is drawn asymmetric, so "half-length" is wrong
LOG_SD_DEFINITION = (
    "the standard deviation in data units, i.e. the ± value such that the error bar runs from "
    "Mean - SD to Mean + SD (it looks asymmetric on the log axis), NOT the error bar endpoint"
)

ROLE = "You are a very careful data annotator and experienced in data extraction from journal article figures."
OUTPUT_ONLY = "Do not output any explanation. Only output the CSV text content without any extra wrapper."


def v1_unified(spec: TaskSpec) -> str:
    header = ",".join(spec.columns)
    if spec.design == "complex":
        groups = (
            'one row per combination of category on the categorical axis ("Group X") '
            'and legend entry ("Group Hue")'
        )
    else:
        groups = 'one row per group ("Group")'
    defs = dict(STAT_DEFINITIONS)
    if spec.yscale == "log":
        defs["SD"] = LOG_SD_DEFINITION
    stats = "\n".join(f"- {s}: {defs[s]}" for s in spec.stats)
    units = (
        "Report values as percentages (0-100)."
        if spec.plot_kind == "pie"
        else "Report values in the data units shown on the axis (for a log axis, report the actual value, not its logarithm)."
    )
    return (
        f"{ROLE} Carefully extract the following statistics for every group in the figure:\n"
        f"{stats}\n\n"
        f"Export the values as CSV with exactly this header row:\n{header}\n"
        f"Use {groups}, with group labels exactly as shown in the figure. "
        f"Numeric cells must contain plain numbers only. {units} "
        f"The accuracy of data extraction matters. {OUTPUT_ONLY}"
    )


def v0_archive(spec: TaskSpec) -> str:
    cols = ", ".join(f"“{c}”" for c in spec.columns)
    if spec.plot_kind == "pie":
        what = "the value in percentage for each group"
        cols = "“Group”, “Value”. The column “Value” has type float"
    elif spec.plot_kind in ("box", "violin"):
        what = "the statistics for each group"
    elif spec.error:
        what = "the mean and error for each group"
    else:
        what = "the mean for each group"
    return (
        f"{ROLE} Carefully extract {what} and export the values to a CSV file. "
        f"The CSV file has columns {cols}. The accuracy of data extraction matters. {OUTPUT_ONLY}"
    )


PROMPTS = {"v1_unified": v1_unified, "v0_archive": v0_archive}


def build_prompt(spec: TaskSpec, version: str = "v1_unified") -> str:
    return PROMPTS[version](spec)
