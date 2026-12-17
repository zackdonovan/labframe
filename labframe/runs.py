"""Runs and the run ledger.

A run is one attempt at an experiment. On disk it is a plain folder that any
tool can read::

    <store>/runs/<run_id>/
        run.json          metadata: experiment, params, results, status, lineage
        ledger.ndjson     append-only, hash-chained log of every event
        telemetry.ndjson  every instrument reading taken during the run
        data/*.csv        tabular results written by protocols

The ledger records who did what and when: each setting change (accepted,
refused, or awaiting approval) with the actor that asked for it (an agent, a
script, a person), each reading, alert, note, and protocol step. Every entry
carries the SHA-256 of the one before it, so ``labframe verify`` can show that a
run's history hasn't been edited after the fact.
"""

from __future__ import annotations

import csv
import json
import os
import re
import secrets
import socket
import time
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

from labframe.ledger import GENESIS, Ledger, canonical

SCHEMA_VERSION = "2"

RUN_STATUSES = ("running", "completed", "flagged", "failed", "aborted", "interrupted")

# Run ids and table names are single path components: no separators, no "..", nothing hidden.
_SAFE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_SAFE_TABLE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._ +=@-]{0,127}$")


def _check_table_name(name: str) -> str:
    """A protocol's table name must be one file inside the run's data/ folder."""
    if not isinstance(name, str) or not _SAFE_TABLE.match(name) or ".." in name:
        raise ValueError(f"invalid table name {name!r}: use letters, digits, and ._-+=@ (one file name, no folders)")
    return name

__all__ = ["GENESIS", "Run", "RunNotFound", "RunStore", "canonical", "compare_runs", "new_run_id"]


def new_run_id(now: float | None = None) -> str:
    stamp = time.strftime("%Y%m%d-%H%M%S", time.localtime(now or time.time()))
    return f"run-{stamp}-{secrets.token_hex(2)}"


@dataclass
class Run:
    run_id: str
    experiment: str
    status: str = "running"
    created_at: float = field(default_factory=time.time)
    ended_at: float | None = None
    project: str | None = None
    params: dict[str, Any] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)
    tags: list[str] = field(default_factory=list)
    results: dict[str, Any] = field(default_factory=dict)
    parent_run_id: str | None = None
    rerun_of: str | None = None
    bench: dict[str, Any] = field(default_factory=dict)
    protocols: list[dict[str, Any]] = field(default_factory=list)
    files: list[str] = field(default_factory=list)
    alerts: int = 0
    owner: dict[str, Any] = field(default_factory=dict)
    schema_version: str = SCHEMA_VERSION

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Run:
        """Load a run, tolerating unknown keys and the legacy workbench format."""
        data = dict(data)
        if "experiment" not in data and "experiment_type" in data:
            data["experiment"] = data.pop("experiment_type")
        if "created_at" not in data and "timestamp" in data:
            data["created_at"] = data.pop("timestamp")
        if isinstance(data.get("notes"), str):
            data["notes"] = [data["notes"]] if data["notes"] else []
        known = {f.name for f in fields(cls)}
        extra = {k: v for k, v in data.items() if k not in known}
        run = cls(**{k: v for k, v in data.items() if k in known})
        if extra:
            run.params.setdefault("_legacy", extra)
        return run

    def summary(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "experiment": self.experiment,
            "status": self.status,
            "created_at": self.created_at,
            "ended_at": self.ended_at,
            "project": self.project,
            "params": self.params,
            "results": self.results,
            "alerts": self.alerts,
            "parent_run_id": self.parent_run_id,
            "rerun_of": self.rerun_of,
        }


class RunNotFound(KeyError):
    pass


class RunStore:
    """Filesystem-backed store of runs. Safe to read while a bench writes."""

    def __init__(self, root: str | os.PathLike[str] = ".labframe"):
        self.root = Path(root)
        self.runs_dir = self.root / "runs"
        self.runs_dir.mkdir(parents=True, exist_ok=True)

    # --- runs ------------------------------------------------------------------
    def run_dir(self, run_id: str) -> Path:
        return self.runs_dir / run_id

    def create(
        self,
        experiment: str,
        *,
        params: dict[str, Any] | None = None,
        project: str | None = None,
        notes: Iterable[str] = (),
        tags: Iterable[str] = (),
        parent_run_id: str | None = None,
        rerun_of: str | None = None,
        bench: dict[str, Any] | None = None,
        now: float | None = None,
    ) -> Run:
        run = Run(
            run_id=new_run_id(now),
            experiment=experiment,
            created_at=now or time.time(),
            project=project,
            params=dict(params or {}),
            notes=list(notes),
            tags=list(tags),
            parent_run_id=parent_run_id,
            rerun_of=rerun_of,
            bench=dict(bench or {}),
            owner={"host": socket.gethostname(), "pid": os.getpid()},
        )
        d = self.run_dir(run.run_id)
        (d / "data").mkdir(parents=True, exist_ok=False)
        self.save(run)
        return run

    def save(self, run: Run) -> None:
        path = self.run_dir(run.run_id) / "run.json"
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(run.to_dict(), indent=2, default=str))
        tmp.replace(path)

    def resolve(self, run_id: str) -> str:
        """Accept a full id or any unambiguous prefix/suffix of one.

        Ids are single folder names under ``runs/`` (no ``/``, ``..``, or leading dot), so
        a caller can't point the store at another folder (``../../etc``).
        """
        if not isinstance(run_id, str) or not run_id or not _SAFE_ID.match(run_id) or ".." in run_id:
            raise RunNotFound(f"no run matches {run_id!r}")
        if self.run_dir(run_id).is_dir():
            return run_id
        matches = [p.name for p in self.runs_dir.iterdir() if p.is_dir() and (p.name.startswith(run_id) or p.name.endswith(run_id))]
        if len(matches) == 1:
            return matches[0]
        if not matches:
            raise RunNotFound(f"no run matches {run_id!r}")
        raise RunNotFound(f"{run_id!r} is ambiguous: {', '.join(sorted(matches)[:5])}")

    def get(self, run_id: str) -> Run:
        run_id = self.resolve(run_id)
        data = json.loads((self.run_dir(run_id) / "run.json").read_text())
        return Run.from_dict(data)

    def list(self, experiment: str | None = None, project: str | None = None) -> list[Run]:
        runs = []
        for d in self.runs_dir.iterdir():
            meta = d / "run.json"
            if not meta.is_file():
                continue
            try:
                run = Run.from_dict(json.loads(meta.read_text()))
            except (json.JSONDecodeError, TypeError):
                continue
            if experiment and run.experiment != experiment:
                continue
            if project and run.project != project:
                continue
            runs.append(run)
        runs.sort(key=lambda r: r.created_at, reverse=True)
        return runs

    def recover_interrupted(self) -> list[str]:
        """Mark runs left 'running' by a process that no longer exists as 'interrupted'.

        A crash mid-run must not leave a run that looks live forever. Only runs
        owned by a dead process on this host are touched.
        """
        recovered = []
        host = socket.gethostname()
        for run in self.list():
            if run.status != "running" or run.owner.get("host") != host:
                continue
            pid = run.owner.get("pid")
            if pid == os.getpid() or (pid and _pid_alive(pid)):
                continue
            run.status = "interrupted"
            self.save(run)
            self.append_event(run.run_id, "run.interrupted", {"owner": run.owner, "reason": "owning process exited without ending the run"})
            recovered.append(run.run_id)
        return recovered

    # --- ledger --------------------------------------------------------------------
    def ledger(self, run_id: str) -> Ledger:
        return Ledger(self.run_dir(run_id) / "ledger.ndjson")

    def append_event(
        self,
        run_id: str,
        type: str,
        data: dict[str, Any] | None = None,
        *,
        actor: str = "system",
        ts: float | None = None,
    ) -> dict[str, Any]:
        return self.ledger(run_id).append(type, data, actor=actor, ts=ts)

    def events(self, run_id: str, type_prefix: str | None = None) -> list[dict[str, Any]]:
        return self.ledger(self.resolve(run_id)).events(type_prefix)

    def verify(self, run_id: str) -> dict[str, Any]:
        """Check the hash chain (and the signature, if the run was signed)."""
        run_id = self.resolve(run_id)
        result = self.ledger(run_id).verify()
        sig_path = self.run_dir(run_id) / "signature.json"
        if not sig_path.exists() and result["ok"]:
            events = self.ledger(run_id).events()
            signer = events[0]["data"].get("signer") if events and events[0]["type"] == "run.started" else None
            if signer and any(e["type"] == "run.ended" for e in events):
                result["ok"] = False
                result["error"] = f"run was ended by a bench that signs runs ({signer}) but has no signature.json (deleted?)"
        if sig_path.exists():
            from labframe.signing import verify_run_signature

            result["signature"] = verify_run_signature(self, run_id)
            if not result["signature"]["valid"]:
                result["ok"] = False
                result["error"] = result["error"] or f"signature: {result['signature']['error']}"
        return result

    # --- telemetry and data ----------------------------------------------------------
    def append_telemetry(self, run_id: str, record: dict[str, Any]) -> None:
        with (self.run_dir(run_id) / "telemetry.ndjson").open("a") as f:
            f.write(json.dumps(record, default=str) + "\n")

    def telemetry(self, run_id: str, device: str | None = None, limit: int | None = None) -> list[dict[str, Any]]:
        path = self.run_dir(self.resolve(run_id)) / "telemetry.ndjson"
        if not path.exists():
            return []
        out = []
        with path.open() as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    if device is None or rec.get("device") == device:
                        out.append(rec)
        return out[-limit:] if limit else out

    def write_table(self, run_id: str, name: str, rows: list[dict[str, Any]]) -> str:
        _check_table_name(name)
        if not name.endswith(".csv"):
            name += ".csv"
        rel = f"data/{name}"
        path = self.run_dir(run_id) / rel
        if path.is_symlink():
            raise ValueError(f"refusing to write through a symlink: {rel}")
        columns: list[str] = []
        for row in rows:
            for k in row:
                if k not in columns:
                    columns.append(k)
        with path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=columns)
            writer.writeheader()
            writer.writerows(rows)
        run = self.get(run_id)
        if rel not in run.files:
            run.files.append(rel)
            self.save(run)
        return rel

    def read_table(self, run_id: str, name: str) -> list[dict[str, Any]]:
        run_id = self.resolve(run_id)
        if not name.startswith("data/"):
            name = f"data/{name}"
        if not name.endswith(".csv"):
            name += ".csv"
        path = (self.run_dir(run_id) / name).resolve()
        if (self.run_dir(run_id) / "data").resolve() not in path.parents:
            raise ValueError("path escapes the run's data folder")
        with path.open() as f:
            rows = list(csv.DictReader(f))
        out = []
        for row in rows:
            parsed = {}
            for k, v in row.items():
                try:
                    parsed[k] = float(v)
                except (TypeError, ValueError):
                    parsed[k] = v
            out.append(parsed)
        return out


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(int(pid), 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except (OSError, ValueError):
        return False
    return True


def compare_runs(a: Run, b: Run) -> dict[str, Any]:
    """Structured differences between two runs: what changed, and by how much."""

    def diff(x: dict[str, Any], y: dict[str, Any]) -> dict[str, Any]:
        out = {}
        for key in sorted(set(x) | set(y)):
            va, vb = x.get(key), y.get(key)
            if key.startswith("_") or va == vb or isinstance(va, (dict, list)) or isinstance(vb, (dict, list)):
                continue
            entry: dict[str, Any] = {"a": va, "b": vb}
            if isinstance(va, (int, float)) and isinstance(vb, (int, float)) and not isinstance(va, bool):
                entry["delta"] = vb - va
                if va:
                    entry["relative"] = (vb - va) / abs(va)
            out[key] = entry
        return out

    return {
        "a": a.run_id,
        "b": b.run_id,
        "same_experiment": a.experiment == b.experiment,
        "params": diff(a.params, b.params),
        "results": diff(a.results, b.results),
        "status": {"a": a.status, "b": b.status},
        "alerts": {"a": a.alerts, "b": b.alerts},
        "seconds_apart": b.created_at - a.created_at,
    }
