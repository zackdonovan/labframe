"""Bench state that survives restarts: approvals, leases, and emergency stops.

Safety decisions must not live only in a process's memory. A bench that was
emergency-stopped has to come back stopped after a crash; an approval a person
granted shouldn't vanish when the server restarts; and two processes sharing a
store (say ``labframe serve`` and ``labframe mcp``) must see the same approvals.

All of it is kept in ``<store>/bench/ledger.ndjson``, a hash-chained ledger of
its own. The in-memory view is rebuilt by replaying it, and re-synced before
every safety decision, so a person can approve from any process (including
``labframe approve --store``) and the bench serving the agent sees it at once.

The chain is verified as it is replayed. An event that doesn't link to the one
before it, was edited, or can't be parsed, and a ledger that shrank or vanished
under a running bench, mark the state ``tampered``; the bench then refuses every
change until a person restores the file. Decisions are only honoured from
``human:`` actors, only for pending requests (the first decision wins), and leases
are capped at :data:`MAX_LEASE_S`.

What this does *not* stop: someone who can write the store can rewrite the
whole file with recomputed hashes, or delete it before a bench starts. File
permissions (run the bench as its own user) are the boundary there; see
docs/threat-model.md.
"""

from __future__ import annotations

import threading
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

from labframe.ledger import GENESIS, Ledger, event_hash

MAX_LEASE_S = 24 * 3600.0


def _is_person(actor: Any) -> bool:
    return actor == "human" or (isinstance(actor, str) and actor.startswith("human:"))


@dataclass
class Approval:
    id: str
    instrument: str
    setting: str
    value: float
    actor: str
    reason: str | None
    created_at: float
    status: str = "pending"  # pending | approved | denied
    decided_by: str | None = None
    decided_at: float | None = None
    expires_at: float | None = None
    run_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Approval:
        names = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in names})


class BenchState:
    def __init__(self, root: str | Path):
        self.ledger = Ledger(Path(root) / "bench" / "ledger.ndjson")
        self.approvals: dict[str, Approval] = {}
        self.stopped: dict[str, Any] | None = None
        self.tampered: str | None = None
        self._sync_lock = threading.RLock()
        self._offset = 0
        self._head = GENESIS
        self._seq = 0
        self.sync()

    def sync(self) -> None:
        with self._sync_lock:
            self._sync()

    def _sync(self) -> None:
        if self.tampered:
            return
        path = self.ledger.path
        if self._offset and (not path.exists() or path.stat().st_size < self._offset):
            self.tampered = "the bench ledger was deleted or truncated while in use"
            return
        try:
            events, offset = self.ledger.read_from(self._offset)
        except (ValueError, UnicodeDecodeError) as exc:  # json.JSONDecodeError is a ValueError
            self.tampered = f"unreadable event after byte {self._offset}: {exc}"
            return
        for e in events:
            problem = self._verify(e)
            if problem:
                self.tampered = problem
                return
            self._apply(e)
            self._head, self._seq = e["hash"], e["seq"] + 1
        self._offset = offset

    def _verify(self, e: Any) -> str | None:
        if not isinstance(e, dict) or not all(k in e for k in ("seq", "ts", "type", "actor", "data", "prev", "hash")):
            return f"malformed event at seq {self._seq}"
        if e["seq"] != self._seq:
            return f"event {self._seq} has seq {e['seq']}"
        if e["prev"] != self._head:
            return f"event {self._seq} does not link to the one before it"
        try:
            if event_hash(e) != e["hash"]:
                return f"event {self._seq} was modified after it was written"
        except (TypeError, ValueError):
            return f"event {self._seq} can't be hashed"
        if not isinstance(e["data"], dict):
            return f"event {self._seq} has malformed data"
        return None

    def record(self, type: str, data: dict[str, Any], actor: str, ts: float) -> dict[str, Any]:
        with self._sync_lock:
            self._sync()
            if self.tampered:
                raise ValueError(f"bench ledger failed verification: {self.tampered}")
            event = self.ledger.append(type, data, actor=actor, ts=ts)
            self._sync()
            if self.tampered:
                raise ValueError(f"bench ledger failed verification: {self.tampered}")
            return event

    def _apply(self, e: dict[str, Any]) -> None:
        t, d, actor = e["type"], e["data"], e["actor"]
        if t == "approval.requested":
            if d.get("id") not in self.approvals:  # an id is never reissued
                try:
                    a = Approval.from_dict({**d, "status": "pending", "decided_by": None, "decided_at": None, "expires_at": None})
                    a.value = float(a.value)
                except (TypeError, ValueError):
                    return
                self.approvals[a.id] = a
        elif t in ("approval.granted", "approval.denied") and d.get("id") in self.approvals:
            a = self.approvals[d["id"]]
            if a.status != "pending" or not _is_person(actor):  # first decision wins; only people decide
                return
            a.status = "approved" if t == "approval.granted" else "denied"
            a.decided_by, a.decided_at, a.expires_at = actor, d.get("decided_at"), d.get("expires_at")
            if a.status == "approved":
                try:
                    a.expires_at = min(float(a.expires_at), float(a.decided_at) + MAX_LEASE_S)  # type: ignore[arg-type]
                except (TypeError, ValueError):
                    a.expires_at = None  # no valid lease
        elif t == "bench.emergency_stop":
            self.stopped = {k: d.get(k) for k in ("by", "reason", "at")}
        elif t == "bench.reset" and _is_person(actor):
            self.stopped = None

    def lease_allows(self, instrument: str, setting: str, value: float, now: float) -> bool:
        if self.tampered:
            return False
        return any(
            a.status == "approved"
            and (a.instrument, a.setting) == (instrument, setting)
            and value <= a.value + 1e-12
            and a.expires_at is not None
            and now < a.expires_at
            for a in self.approvals.values()
        )


def decide_offline(root: str | Path, approval_id: str, by: str, approve: bool, lease_s: float = 15 * 60, reason: str | None = None) -> dict[str, Any]:
    """Approve or deny a request straight in the store, with no server running.

    The bench serving the agent picks the decision up on its next safety check.
    Lease times use the wall clock.
    """
    import time

    if not _is_person(by):
        raise PermissionError(f"only a person (actor 'human:<name>') can decide approvals; got {by!r}")
    if not 0 < lease_s <= MAX_LEASE_S:
        raise ValueError(f"lease_s must be in (0, {MAX_LEASE_S:g}]")
    state = BenchState(root)
    if state.tampered:
        raise ValueError(f"the bench ledger failed verification ({state.tampered}); refusing to decide on it")
    a = state.approvals.get(approval_id)
    if a is None:
        raise KeyError(f"no approval {approval_id!r}")
    if a.status != "pending":
        raise ValueError(f"approval {approval_id} is already {a.status}")
    now = time.time()
    if approve:
        data = {**a.to_dict(), "status": "approved", "decided_by": by, "decided_at": now, "expires_at": now + lease_s}
        state.record("approval.granted", data, actor=by, ts=now)
    else:
        data = {**a.to_dict(), "status": "denied", "decided_by": by, "decided_at": now, "why": reason}
        state.record("approval.denied", data, actor=by, ts=now)
    out = state.approvals[approval_id]
    if out.status != ("approved" if approve else "denied"):
        raise ValueError(f"approval {approval_id} was already {out.status} (decided elsewhere first)")
    return out.to_dict()
