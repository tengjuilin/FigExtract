"""Parse model completions into a DataFrame with the task's columns.

Robust to code fences, leading prose, column-name variants, units/symbols in cells, and
error-bar endpoints reported instead of the ± value. Unlike archive `extract_data()`, endpoint
columns are only used when they are explicitly named (lower/upper/min/max), never guessed.
"""

from __future__ import annotations

import io
import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .specs import TaskSpec

SYNONYMS = {
    "groupx": "Group X", "x": "Group X", "category": "Group X", "groupx1": "Group X", "xgroup": "Group X",
    "grouphue": "Group Hue", "hue": "Group Hue", "huegroup": "Group Hue", "legend": "Group Hue", "subgroup": "Group Hue",
    "group": "Group", "label": "Group", "slice": "Group", "name": "Group",
    "mean": "Mean", "average": "Mean", "avg": "Mean",
    "sd": "SD", "std": "SD", "stdev": "SD", "stddev": "SD", "standarddeviation": "SD", "error": "SD", "err": "SD",
    "errorbar": "SD",
    "median": "Median", "q2": "Median",
    "q1": "Q1", "firstquartile": "Q1", "lowerquartile": "Q1", "25th": "Q1", "25thpercentile": "Q1", "p25": "Q1",
    "q3": "Q3", "thirdquartile": "Q3", "upperquartile": "Q3", "75th": "Q3", "75thpercentile": "Q3", "p75": "Q3",
    "percent": "Value", "percentage": "Value", "pct": "Value", "share": "Value", "valuepercent": "Value",
}
LOWER = {"lower", "low", "min", "lowererror", "errorlower", "lowerbound", "meansd", "lowerbar"}
UPPER = {"upper", "high", "max", "uppererror", "errorupper", "upperbound", "meanplussd", "upperbar"}


@dataclass
class ParseResult:
    df: pd.DataFrame | None
    ok: bool
    error: str | None = None
    notes: list[str] = field(default_factory=list)


def _norm(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(name).lower().replace("+", "plus").replace("−", "-"))


def normalize_label(x: object) -> str:
    s = str(x).strip().strip('"').strip("'").strip()
    s = re.sub(r"^(group|hue|category)\s+", "", s, flags=re.IGNORECASE)
    return s.upper()


NUMBER = r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?"
SUPERSCRIPT = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺", "0123456789-+")


def to_number(x: object) -> float:
    if isinstance(x, (int, float, np.number)):
        return float(x)
    s = str(x).strip().replace("−", "-").replace(",", "")
    # "1.5 × 10^-2", "1.5x10**-2", "1.5·10⁻²": the mantissa alone would be off by orders of magnitude
    m = re.search(rf"({NUMBER})\s*[×xX*·]\s*10\s*(?:\^|\*\*)?\s*([-+]?\d+|[⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺]+)", s)
    if m:
        return float(m.group(1)) * 10.0 ** int(m.group(2).translate(SUPERSCRIPT))
    m = re.search(NUMBER, s)
    return float(m.group(0)) if m else np.nan


def _is_number(x: object) -> bool:
    """True if a cell is a plain number (used to spot a data row read as the header)."""
    return re.fullmatch(rf"\s*{NUMBER}\s*%?\s*", str(x).replace("−", "-")) is not None


def _is_header(line: str, spec: TaskSpec) -> bool:
    cells = [c.strip().strip('"') for c in line.split(",")]
    mapped, _ = _map_columns(cells, spec)
    return len(mapped) >= len(spec.group_columns) + 1


def extract_csv_text(text: str, spec: TaskSpec | None = None) -> str:
    fence = re.findall(r"```(?:csv|text)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if fence:
        text = max(fence, key=len)
    lines = [ln for ln in text.strip().splitlines() if ln.strip()]
    # preferred: last line that looks like the expected header, plus the rows after it with the
    # same field count (models sometimes reason in comma-laden prose before the CSV)
    if spec is not None:
        heads = [i for i, ln in enumerate(lines) if _is_header(ln, spec)]
        if heads:
            i = heads[-1]
            n = lines[i].count(",")
            block = [lines[i]]
            for ln in lines[i + 1 :]:
                if ln.count(",") != n:
                    break
                block.append(ln)
            if len(block) > 1:
                return "\n".join(block)
    # keep the longest contiguous run of lines containing commas (drops prose before/after)
    best, cur = [], []
    for ln in lines:
        if "," in ln:
            cur.append(ln)
            best = cur if len(cur) > len(best) else best
        else:
            cur = []
    return "\n".join(best)


def _map_columns(cols: list[str], spec: TaskSpec) -> tuple[dict, list[str]]:
    mapping, notes = {}, []
    for c in cols:
        n = _norm(c)
        target = SYNONYMS.get(n)
        if target is None:
            for st in spec.columns:
                if _norm(st) == n:
                    target = st
        if target == "Group" and spec.design == "complex":
            target = None
        if target == "Group X" and spec.design != "complex":
            target = "Group"
        if target in spec.columns and target not in mapping.values():
            mapping[c] = target
    return mapping, notes


def parse_completion(text: str, spec: TaskSpec) -> ParseResult:
    csv_text = extract_csv_text(text or "", spec)
    if not csv_text:
        return ParseResult(None, False, "no CSV content found")
    try:
        df = pd.read_csv(io.StringIO(csv_text), skipinitialspace=True, dtype=str, keep_default_na=False)
    except Exception as e:  # noqa: BLE001
        return ParseResult(None, False, f"read_csv failed: {e}")
    df.columns = [str(c).strip() for c in df.columns]
    mapping, notes = _map_columns(list(df.columns), spec)

    # headerless CSV: the first data row was read as the header. It would be dropped, and in complex designs
    # a hue label "X" would match the "Group X" synonym and swap the label columns. A header has no numbers.
    n_groups = len(spec.group_columns)
    if len(df.columns) == len(spec.columns) and all(_is_number(c) for c in df.columns[n_groups:]):
        df = pd.read_csv(io.StringIO(csv_text), skipinitialspace=True, dtype=str, keep_default_na=False, header=None,
                         names=spec.columns)
        mapping = {c: c for c in spec.columns}
        notes.append("headerless CSV; positional column mapping")

    # explicit error-bar endpoints -> SD = half the bar length
    if "SD" in spec.stats and "SD" not in mapping.values():
        lo = next((c for c in df.columns if _norm(c) in LOWER), None)
        hi = next((c for c in df.columns if _norm(c) in UPPER), None)
        if lo and hi:
            df["__SD"] = (df[hi].map(to_number) - df[lo].map(to_number)) / 2
            mapping["__SD"] = "SD"
            notes.append("SD derived from explicit lower/upper columns")

    # positional fallback for the unrecognized columns when their count matches the unfilled targets;
    # recognized names keep their mapping, and endpoint columns are never taken as a statistic
    todo = [c for c in spec.columns if c not in mapping.values()]
    rest = [c for c in df.columns if c not in mapping and not c.startswith("__")]
    if todo and len(rest) == len(todo) and not any(_norm(c) in LOWER | UPPER for c in rest):
        mapping.update(zip(rest, todo))
        notes.append("positional column mapping")

    missing = [c for c in spec.group_columns + spec.stats[:1] if c not in mapping.values()]
    if missing:
        return ParseResult(None, False, f"missing columns {missing}; got {list(df.columns)}", notes)

    out = df[list(mapping)].rename(columns=mapping)
    for c in spec.group_columns:
        out[c] = out[c].map(normalize_label)
    for c in spec.stats:
        out[c] = out[c].map(to_number) if c in out else np.nan
    out = out.drop_duplicates(subset=spec.group_columns, keep="first").reset_index(drop=True)
    return ParseResult(out[spec.columns], True, None, notes)
