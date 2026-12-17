"""Append-only, hash-chained event logs.

Each line of a ledger file is one JSON event::

    {"seq": 12, "ts": ..., "type": "action.set", "actor": "agent:claude",
     "data": {...}, "prev": "<hash of event 11>", "hash": "<sha256 of this event>"}

Changing, inserting, or deleting any event breaks the chain, which
:meth:`Ledger.verify` detects. Appends take an exclusive file lock, so several
processes (say ``labframe serve`` and ``labframe mcp``) can share one store.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

try:  # POSIX advisory locks; on other platforms appends are unlocked
    import fcntl
except ImportError:  # pragma: no cover
    fcntl = None  # type: ignore[assignment]

GENESIS = "0" * 64
_FIELDS = ("seq", "ts", "type", "actor", "data", "prev")


def canonical(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str)


def event_hash(event: dict[str, Any]) -> str:
    return hashlib.sha256(canonical({k: event[k] for k in _FIELDS}).encode()).hexdigest()


@contextlib.contextmanager
def _locked(path: Path) -> Iterator[None]:
    if fcntl is None:
        yield
        return
    lock_path = path.with_suffix(path.suffix + ".lock")
    with open(lock_path, "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


def _last_line(path: Path) -> str | None:
    """Read the last non-empty line without scanning the whole file."""
    if not path.exists():
        return None
    with path.open("rb") as f:
        f.seek(0, os.SEEK_END)
        end = f.tell()
        if end == 0:
            return None
        block = 4096
        data = b""
        pos = end
        while pos > 0:
            step = min(block, pos)
            pos -= step
            f.seek(pos)
            data = f.read(step) + data
            lines = [ln for ln in data.split(b"\n") if ln.strip()]
            if len(lines) >= 2 or (pos == 0 and lines):
                return lines[-1].decode()
        return None


class Ledger:
    def __init__(self, path: str | os.PathLike[str]):
        self.path = Path(path)

    def last(self) -> dict[str, Any] | None:
        line = _last_line(self.path)
        return json.loads(line) if line else None

    def append(self, type: str, data: dict[str, Any] | None = None, *, actor: str = "system", ts: float | None = None) -> dict[str, Any]:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with _locked(self.path):
            prev = self.last()
            event = {
                "seq": (prev["seq"] + 1) if prev else 0,
                "ts": ts if ts is not None else time.time(),
                "type": type,
                "actor": actor,
                "data": data or {},
                "prev": prev["hash"] if prev else GENESIS,
            }
            event["hash"] = event_hash(event)
            with self.path.open("a") as f:
                f.write(canonical(event) + "\n")
        return event

    def events(self, type_prefix: str | None = None, start: int = 0) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        out = []
        with self.path.open() as f:
            for line in f:
                if not line.strip():
                    continue
                e = json.loads(line)
                if e["seq"] < start:
                    continue
                if type_prefix is None or e["type"].startswith(type_prefix):
                    out.append(e)
        return out

    def read_from(self, offset: int) -> tuple[list[dict[str, Any]], int]:
        """Events appended after byte ``offset``; returns them and the new offset."""
        if not self.path.exists():
            return [], offset
        # Serialize with append: a partial line after the writer released the
        # lock is a torn record. Never ignore a potentially lost stop.
        with _locked(self.path), self.path.open("rb") as f:
            f.seek(offset)
            chunk = f.read()
        if chunk and not chunk.endswith(b"\n"):
            raise ValueError("incomplete final ledger record")
        events = [json.loads(ln) for ln in chunk.split(b"\n") if ln.strip()]
        return events, offset + len(chunk)

    def verify(self) -> dict[str, Any]:
        events = self.events()
        prev_hash = GENESIS
        for i, e in enumerate(events):
            if e.get("seq") != i:
                return {"ok": False, "events": len(events), "error": f"event {i} has seq {e.get('seq')}"}
            if e.get("prev") != prev_hash:
                return {"ok": False, "events": len(events), "error": f"event {i} does not link to event {i - 1}"}
            if event_hash(e) != e.get("hash"):
                return {"ok": False, "events": len(events), "error": f"event {i} was modified after it was written"}
            prev_hash = e["hash"]
        return {"ok": True, "events": len(events), "head": prev_hash, "error": None}
