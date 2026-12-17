"""Context packages: a run, summarized for a person or a language model.

A context package carries what a measurement file alone doesn't: the
parameters and protocol that produced it, who changed what during the run,
the alerts raised, previews of the data, a comparison to a baseline run, and
the ledger's head hash so the package can be traced back to an unedited record.
"""

from __future__ import annotations

from collections import Counter
from typing import Any

from labframe.runs import RunStore, compare_runs


def export_context(store: RunStore, run_id: str, compare_to: str | None = None, preview_rows: int = 5) -> dict[str, Any]:
    run = store.get(run_id)
    events = store.events(run.run_id)
    verification = store.verify(run.run_id)
    actions = [e for e in events if e["type"].startswith("action.")]
    package: dict[str, Any] = {
        "run": run.summary(),
        "notes": run.notes,
        "protocols": run.protocols,
        "bench": {
            name: {"model": i.get("model"), "simulated": i.get("simulated"), "settings_at_start": i.get("current_settings")}
            for name, i in run.bench.get("instruments", {}).items()
        },
        "activity": {
            "events": len(events),
            "actions_by_actor": dict(Counter(e["actor"] for e in actions)),
            "refused": [e["data"].get("message") for e in events if e["type"] == "action.refused"],
            "approvals": [
                {"type": e["type"], **{k: e["data"].get(k) for k in ("instrument", "setting", "value", "decided_by")}}
                for e in events
                if e["type"].startswith("approval.")
            ],
        },
        "alerts": [e["data"] for e in events if e["type"] == "alert"],
        "data": [],
        "provenance": {"ledger_verified": verification["ok"], "ledger_head": verification.get("head"), "events": verification["events"]},
    }
    for rel in run.files:
        rows = store.read_table(run.run_id, rel)
        package["data"].append(
            {"file": rel, "rows": len(rows), "columns": list(rows[0].keys()) if rows else [], "preview": rows[:preview_rows]}
        )
    if compare_to:
        package["comparison"] = compare_runs(store.get(compare_to), run)
    return package
