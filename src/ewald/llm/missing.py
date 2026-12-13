"""Computations Ask AI needed and ewald had no step for: the ``report_missing_step`` tool appends
one JSON line per computation to ``<settings folder>/ai/missing-steps.jsonl`` (time, goal, the
search_api queries tried, the ewald version). Nothing leaves the computer; the file is a list of
steps worth adding, read with :func:`read` (``ewald eval`` results carry each task's entries too)."""
from __future__ import annotations

import json
import time
from pathlib import Path

#: Longest goal or query text kept, in characters (a model may paste a whole cell).
MAX_TEXT = 300


def path() -> Path:
    from ..settings import config_dir

    return Path(config_dir()) / "ai" / "missing-steps.jsonl"


def record(goal: str, searched: str = "") -> dict:
    """Append one entry and return it (the file is created on first use; a write error only
    loses the line)."""
    from .. import __version__

    entry = {"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "goal": " ".join(str(goal).split())[:MAX_TEXT],
             "searched": " ".join(str(searched).split())[:MAX_TEXT], "ewald": __version__}
    try:
        target = path()
        target.parent.mkdir(parents=True, exist_ok=True)
        with open(target, "a", encoding="utf-8", newline="\n") as fh:
            fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
    except OSError:
        pass
    return entry


def read() -> list[dict]:
    """Every entry recorded so far, oldest first (lines that do not parse are skipped)."""
    try:
        text = path().read_text(encoding="utf-8")
    except OSError:
        return []
    out = []
    for line in text.splitlines():
        try:
            item = json.loads(line)
        except ValueError:
            continue
        if isinstance(item, dict) and item.get("goal"):
            out.append(item)
    return out
