"""Rehearse before you run, and rerun to check you can reproduce.

``rehearse`` runs a protocol on the bench's simulated twin and reports what
would happen on the real bench: which steps the safety envelope would refuse,
which would need a person's approval, which alerts fire, how long it takes, and
the predicted results. Nothing touches the real instruments.

``rerun`` reproduces a past run: it replays the protocols the run recorded,
with the same arguments, as a new linked run, and reports how closely the new
results match the original.
"""

from __future__ import annotations

import shutil
import tempfile
from typing import TYPE_CHECKING, Any

from labframe.instruments import SafetyError
from labframe.runs import compare_runs

if TYPE_CHECKING:
    from labframe.bench import Bench


def rehearse(bench: Bench, protocol: str, args: dict[str, Any] | None = None, actor: str = "script") -> dict[str, Any]:
    scratch = tempfile.mkdtemp(prefix="labframe-rehearsal-")
    try:
        return _rehearse(bench, bench.twin(store=scratch), protocol, args, actor)
    finally:
        shutil.rmtree(scratch, ignore_errors=True)


def _rehearse(bench: Bench, twin: Bench, protocol: str, args: dict[str, Any] | None, actor: str) -> dict[str, Any]:
    twin.approval_mode = "record"
    start = twin.clock.now()
    outcome: dict[str, Any] = {"protocol": protocol, "args": args or {}, "on": twin.name}
    try:
        result = twin.run_protocol(protocol, args, actor=actor)
        outcome["would_succeed"] = True
        outcome["predicted_results"] = result.get("results", {})
        run_id = result["run_id"]
    except SafetyError as exc:
        outcome["would_succeed"] = False
        outcome["blocked_by"] = {"rule": exc.rule, "message": str(exc)}
        run_id = twin.store.list()[0].run_id if twin.store.list() else None
    except Exception as exc:  # protocol-level failure (timeout, bad bracket, ...)
        outcome["would_succeed"] = False
        outcome["error"] = f"{type(exc).__name__}: {exc}"
        run_id = twin.store.list()[0].run_id if twin.store.list() else None
    events = twin.store.events(run_id) if run_id else []
    outcome["simulated_duration_s"] = round(twin.clock.now() - start, 1)
    outcome["actions"] = sum(1 for e in events if e["type"] == "action.set")
    gated: dict[tuple[str, str], dict[str, Any]] = {}
    for e in events:
        if e["type"] == "approval.would_require":
            d = e["data"]
            g = gated.setdefault((d["instrument"], d["setting"]), {"instrument": d["instrument"], "setting": d["setting"], "steps": 0, "max_value": d["value"]})
            g["steps"] += 1
            g["max_value"] = max(g["max_value"], d["value"])
    outcome["needs_approval"] = list(gated.values())
    outcome["refusals"] = [e["data"]["message"] for e in events if e["type"] == "action.refused"]
    outcome["alerts"] = [e["data"]["message"] for e in events if e["type"] == "alert"]
    if bench.active_run is not None:
        bench._log("rehearsal", outcome, actor=actor)
    return outcome


def rerun(bench: Bench, run_id: str, actor: str = "script", tolerance: float = 0.02) -> dict[str, Any]:
    original = bench.store.get(run_id)
    if not original.protocols:
        raise ValueError(f"{original.run_id} recorded no protocols, so there is nothing to replay")
    bench.start_run(
        original.experiment,
        params=original.params,
        project=original.project,
        parent_run_id=original.run_id,
        rerun_of=original.run_id,
        notes=[f"Rerun of {original.run_id}"],
        actor=actor,
    )
    try:
        for p in original.protocols:
            bench.run_protocol(p["name"], p.get("args", {}), actor=actor)
    except Exception:
        bench.end_run(status="failed", actor=actor)
        raise
    new = bench.end_run(actor=actor)
    cmp = compare_runs(original, new)
    drifted = {
        k: v for k, v in cmp["results"].items() if "relative" in v and abs(v["relative"]) > tolerance
    }
    return {
        "original": original.run_id,
        "rerun": new.run_id,
        "reproduced": not drifted and new.status == "completed",
        "tolerance": tolerance,
        "out_of_tolerance": drifted,
        "comparison": cmp,
    }
