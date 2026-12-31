"""Import one real-data paper's extraction deliverables into the layout the real-data benchmark reads.

Usage::

    uv run python -m figextract.real_import data/figures_real/<doi folder>/output            # skip if already imported
    uv run python -m figextract.real_import data/figures_real/<doi folder>/output --force    # overwrite

Reads ``<doi>-stats.xlsx`` and ``<doi>-plots.zip`` in the given ``output/`` folder and writes, next to them::

    figures.csv          `figures` sheet (one row per PNG)
    skipped.csv          `skipped` sheet
    truth/<stem>.csv     one ground-truth sheet per PNG (sheet named in figures.Sheet)
    figures/<stem>.png   PNGs unzipped flat

Idempotent: without --force an output folder that already has figures.csv is left untouched. The workbook
and ZIP are never modified. See data/figures_real/CLAUDE.md for the conventions.
"""

from __future__ import annotations

import argparse
import zipfile
from pathlib import Path

import pandas as pd

from .specs import get_spec

GROUP_COLS = ["Group", "Group X", "Group Hue"]


def _one(folder: Path, pattern: str) -> Path:
    hits = sorted(folder.glob(pattern))
    if len(hits) != 1:
        raise FileNotFoundError(f"expected one {pattern} in {folder}, found {len(hits)}")
    return hits[0]


def import_output(folder: Path, force: bool = False) -> int:
    """Import one paper's output folder; returns the number of figures written (0 if skipped)."""
    folder = Path(folder)
    if (folder / "figures.csv").exists() and not force:
        print(f"{folder}: already imported (figures.csv exists); pass --force to overwrite")
        return 0
    book = pd.ExcelFile(_one(folder, "*-stats.xlsx"))
    figs = book.parse("figures")
    skipped = book.parse("skipped") if "skipped" in book.sheet_names else pd.DataFrame()

    problems = []
    (folder / "truth").mkdir(exist_ok=True)
    for _, r in figs.iterrows():
        spec = get_spec(r["Experiment"])  # raises on a non-canonical name
        truth = book.parse(r["Sheet"], dtype={c: str for c in GROUP_COLS}, keep_default_na=False,
                           na_values={c: [""] for c in spec.stats})  # labels verbatim ("None", "NA")
        if list(truth.columns) != spec.columns:
            problems.append(f"{r['File']}: columns {list(truth.columns)} != {spec.columns}")
            continue
        truth.to_csv(folder / "truth" / f"{Path(r['File']).stem}.csv", index=False)

    with zipfile.ZipFile(_one(folder, "*-plots.zip")) as z:
        names = {Path(n).name: n for n in z.namelist() if n.lower().endswith(".png")}
        missing = sorted(set(figs["File"]) - set(names))
        if missing:
            problems.append(f"PNGs listed in figures but not in ZIP: {missing}")
        (folder / "figures").mkdir(exist_ok=True)
        for f in figs["File"]:
            if f in names:
                (folder / "figures" / f).write_bytes(z.read(names[f]))
        extra = sorted(set(names) - set(figs["File"]))
        if extra:
            print(f"note: {len(extra)} PNG(s) in ZIP without a figures row (not imported): {extra[:5]}")

    if problems:
        raise ValueError("import failed:\n  " + "\n  ".join(problems))
    figs.to_csv(folder / "figures.csv", index=False)  # written last: its presence marks a complete import
    skipped.to_csv(folder / "skipped.csv", index=False)
    print(f"{folder}: {len(figs)} figures, {len(skipped)} skipped panels")
    return len(figs)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("folders", nargs="+", type=Path, help="data/figures_real/<doi folder>/output")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    for f in args.folders:
        import_output(f, args.force)


if __name__ == "__main__":
    main()
