"""A JSON Lines ledger of every attempt, and a summary of it per model.

    router = load_router("router.toml", on_attempt=JsonlLedger("attempts.jsonl"))
    python -m llm_router.ledger attempts.jsonl
"""
from __future__ import annotations

import json
import logging
import os
import sys
import time
from collections import defaultdict

from .base import Attempt

log = logging.getLogger("llm_router")


def _ends_mid_line(path: str) -> bool:
    """True when the file has a last line with no newline: a write was cut short there."""
    if not os.path.isfile(path):   # no file yet; or a pipe or a device, which must not be opened for reading
        return False
    try:
        with open(path, "rb") as f:
            f.seek(-1, os.SEEK_END)
            return f.read(1) != b"\n"
    except OSError:   # empty, or not readable: the row is appended as it is
        return False


class JsonlLedger:
    """Appends one line per attempt: when, which role and model, how it went, tokens, cost, duration."""

    def __init__(self, path: str):
        self.path = path

    def __call__(self, attempt: Attempt) -> None:
        row = {"ts": round(time.time(), 3), **attempt.as_dict()}
        # after a torn line the row starts on a line of its own, so only the torn one is lost
        start = "\n" if _ends_mid_line(self.path) else ""
        # half a surrogate pair (an error text cut inside an emoji, an undecodable byte) has no UTF-8 form: it is
        # written as its JSON escape, \udXXX, so the row is kept and reads back the same
        with open(self.path, "a", encoding="utf-8", errors="backslashreplace") as f:
            f.write(start + json.dumps(row, ensure_ascii=False) + "\n")


def _summable(value) -> bool:
    """A number that can go into a sum: not true or false, NaN, endless, or a whole number too big for a float."""
    return isinstance(value, (int, float)) and not isinstance(value, bool) and abs(value) <= sys.float_info.max


def _read(row) -> tuple[str, str, str, float | None, float]:
    """Provider, model, outcome, cost and duration of one row; ValueError when it is JSON, but not an attempt."""
    if isinstance(row, dict):
        names = [row.get(name) for name in ("provider", "model", "outcome")]
        cost, ms = row.get("cost"), row.get("duration_ms", 0)
        if all(isinstance(name, str) for name in names) and _summable(ms) and (cost is None or _summable(cost)):
            return *names, cost, ms
    raise ValueError("it is not an attempt")


def summarize(path: str) -> list[dict]:
    """Per provider and model: attempts, successes, failures by kind, known cost, attempts of unknown cost, and
    the average duration of successful calls only (a fast failure would make a slow model look quick).
    A line that cannot be read as an attempt (one cut short, say) is left out, with a warning that names it."""
    rows: dict[tuple[str, str], dict] = defaultdict(lambda: {
        "attempts": 0, "ok": 0, "failed": defaultdict(int), "cost": 0.0, "unknown_cost": 0, "ok_ms": 0})
    with open(path, "rb") as f:   # decoded line by line: a line cut inside a character must not stop the reading
        for number, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                provider, model, outcome, cost, ms = _read(json.loads(line.decode("utf-8")))
            except (ValueError, RecursionError) as e:   # RecursionError: JSON nested too deep
                log.warning("%s line %d cannot be read, left out of the summary: %s", path, number, e)
                continue
            r = rows[(provider, model)]
            r["attempts"] += 1
            if outcome == "ok":
                r["ok"] += 1
                r["ok_ms"] = min(r["ok_ms"] + ms, sys.float_info.max)   # an endless sum has no average
            elif outcome != "retry_more_room":
                r["failed"][outcome] += 1
            if cost is None:
                r["unknown_cost"] += 1
            else:
                r["cost"] += cost
    out = []
    for (provider, model), r in sorted(rows.items()):
        out.append({
            "provider": provider, "model": model, "attempts": r["attempts"], "ok": r["ok"],
            "failed": dict(r["failed"]), "cost_usd": round(r["cost"], 6), "unknown_cost": r["unknown_cost"],
            "avg_ok_ms": round(r["ok_ms"] / r["ok"]) if r["ok"] else None,
        })
    return out


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 1:
        print("usage: python -m llm_router.ledger ATTEMPTS.jsonl", file=sys.stderr)
        return 2
    rows = summarize(argv[0])
    names = [f"{r['provider']}/{r['model']}" for r in rows]
    width = max([34, *map(len, names)])   # names are never cut: two models must not print as one
    print(f"{'provider/model':{width}} {'tries':>5} {'ok':>4} {'known $':>10} {'unknown':>7} {'avg ok ms':>9}"
          "  failures")
    for name, r in zip(names, rows):
        fails = ", ".join(f"{k} {v}" for k, v in sorted(r["failed"].items())) or "-"
        ms = "-" if r["avg_ok_ms"] is None else str(r["avg_ok_ms"])
        print(f"{name:{width}} {r['attempts']:>5} {r['ok']:>4} {r['cost_usd']:>10.6f} {r['unknown_cost']:>7}"
              f" {ms:>9}  {fails}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
