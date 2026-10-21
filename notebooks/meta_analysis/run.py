"""Execute the meta-analysis notebooks top to bottom and export each to html/<name>.html.

The .ipynb files are left unchanged (committed without outputs); the HTML holds the figures and tables.

    uv run python notebooks/meta_analysis/run.py            # all notebooks
    uv run python notebooks/meta_analysis/run.py 01 07      # notebooks whose name starts with 01 or 07
"""

import argparse
import sys
import time
from pathlib import Path

import nbformat
from nbconvert import HTMLExporter
from nbconvert.preprocessors import CellExecutionError, ExecutePreprocessor

HERE = Path(__file__).resolve().parent
HTML_DIR = HERE / "html"


def run(path: Path, timeout: int) -> bool:
    """Execute one notebook in this folder and write its HTML (also when a cell fails, to show the error)."""
    nb = nbformat.read(path, as_version=4)
    ok = True
    t0 = time.time()
    try:
        ExecutePreprocessor(timeout=timeout).preprocess(nb, {"metadata": {"path": str(HERE)}})
    except CellExecutionError as e:
        ok = False
        print(f"  {path.name}: cell failed\n{str(e).splitlines()[-1]}", file=sys.stderr)
    html, _ = HTMLExporter().from_notebook_node(nb)
    out = HTML_DIR / f"{path.stem}.html"
    out.write_text(html, encoding="utf-8")
    print(f"{'ok ' if ok else 'ERR'} {path.name:<34} {time.time() - t0:6.1f}s -> {out.relative_to(HERE)}")
    return ok


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("prefixes", nargs="*", help="run only notebooks whose name starts with one of these")
    ap.add_argument("--timeout", type=int, default=3000, help="per-cell timeout in seconds")
    args = ap.parse_args()
    notebooks = sorted(p for p in HERE.glob("*.ipynb") if not args.prefixes or p.name.startswith(tuple(args.prefixes)))
    if not notebooks:
        sys.exit(f"no notebooks match {args.prefixes}")
    HTML_DIR.mkdir(exist_ok=True)
    failed = [p.name for p in notebooks if not run(p, args.timeout)]
    if failed:
        sys.exit(f"failed: {', '.join(failed)}")


if __name__ == "__main__":
    main()
