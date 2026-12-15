"""Re-score existing eval logs in place after parser/scorer changes (no model calls, $0).

    uv run python -m figextract.rescore data/run_logs/full [data/run_logs/adhoc ...]
"""

from __future__ import annotations

import argparse

from dotenv import load_dotenv
from inspect_ai import score
from inspect_ai.log import list_eval_logs, read_eval_log, write_eval_log

from .scoring import figextract_scorer


def rescore(paths: list[str]) -> None:
    # score() instantiates the log's model (needs the key); figextract_scorer never calls it
    from .paths import ROOT

    load_dotenv(ROOT / ".env")
    for p in paths:
        for info in list_eval_logs(p, recursive=True):
            log = read_eval_log(info)
            if log.status != "success":
                continue
            task = (log.eval.task_args or {})["task"]
            new = score(log, scorers=[figextract_scorer(task)], action="overwrite", display="none")
            write_eval_log(new, info.name)
            print(f"rescored {task} ({log.eval.model}) -> {info.name.rsplit('/', 1)[-1]}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("logs", nargs="+")
    rescore(ap.parse_args().logs)


if __name__ == "__main__":
    main()
