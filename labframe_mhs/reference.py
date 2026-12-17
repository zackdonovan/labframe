"""MHS-style device reference files generated from a LabFrame bench.

Anthropic describes an MHS device by natural-language tags that its driver turns into a
reference file covering what the device can measure, what can be adjusted, and which safety
limits apply. The preview's file format is not public, so this module writes a provisional
format with exactly those three parts, plus what LabFrame adds (approvals, interlocks, alerts,
emergency stop). Every number comes from the live envelope the bench enforces, so the file an
agent reads can't drift from the limits that actually hold. When the official schema is
available, only :func:`reference_file` needs to change.
"""

from __future__ import annotations

from typing import Any

FORMAT = "labframe-mhs-reference/0.1 (provisional; the MHS preview schema is not public)"


def _limits(setting: dict[str, Any]) -> list[dict[str, Any]]:
    out = []
    name, unit = setting["name"], setting.get("unit", "")
    if "minimum" in setting or "maximum" in setting:
        out.append({"setting": name, "rule": "range", "minimum": setting.get("minimum"), "maximum": setting.get("maximum"), "unit": unit})
    if "max_step" in setting:
        out.append({"setting": name, "rule": "max_step", "value": setting["max_step"], "unit": unit,
                    "note": "largest change one request may make; ramp in steps" +
                    ("; moves back toward the safe default are exempt" if setting.get("free_toward_default") else "")})
    if "approval_above" in setting:
        out.append({"setting": name, "rule": "approval_above", "value": setting["approval_above"], "unit": unit,
                    "note": "a person must approve values above this; approval grants a time-limited lease up to the approved value"})
    if "min_interval_s" in setting:
        out.append({"setting": name, "rule": "rate_limit", "value": setting["min_interval_s"], "unit": "s"})
    return out


def reference_file(bench: Any, name: str, device_id: str | None = None) -> dict[str, Any]:
    """The reference file for one instrument on ``bench``."""
    d = bench.describe(name)
    cfg = bench.config or {}
    tags = list((cfg.get("tags") or {}).get(name, []))
    interlocks = [i for i in bench.interlocks if name in (i.block_device, i.device)]
    rules = [r for r in getattr(bench.analyzer, "rules", []) if r.device == name]
    return {
        "format": FORMAT,
        "device": {
            "id": device_id or name,
            "labframe_name": name,
            "type": d["kind"],
            "model": d["model"],
            "description": d["description"],
            "simulated": d["simulated"],
            "bench": bench.name,
        },
        "tags": tags,
        "measures": [{"name": c["name"], "unit": c.get("unit", ""), "description": c.get("description", "")} for c in d["channels"]],
        "adjustable": [
            {"name": s["name"], "unit": s.get("unit", ""), "description": s.get("description", ""),
             "minimum": s.get("minimum"), "maximum": s.get("maximum"), "safe_default": s.get("default"),
             "current": d["current_settings"].get(s["name"])}
            for s in d["settings"]
        ],
        "safety_limits": [lim for s in d["settings"] for lim in _limits(s)],
        "interlocks": [{"blocks": i.describe().split(" requires ", 1)[0], "requires": i.describe().split(" requires ", 1)[-1],
                        "why": i.message} for i in interlocks],
        "alerts": [{"when": f"{r.device}.{r.describe()}", "for_samples": r.for_samples, "severity": r.severity, "message": r.message} for r in rules],
        "enforcement": {
            "where": "LabFrame bench on the device side, below the agent: limits hold whatever the agent requests",
            "refusals": "out-of-limit writes are refused before reaching the instrument, with the rule and limit, and logged",
            "approvals": "agents can request approval but never grant it; only an operator token (never given to agents) can",
            "emergency_stop": "any caller may stop the bench; it drives every setting to its safe default and only a person can reset it",
            "audit": "writes and refusals go to a hash-chained ledger; run telemetry is stored separately",
        },
        "primitives": {
            "read": "read(samples) -> one reading of every measured quantity",
            "write": "set(setting, value, reason) -> applied, or a structured refusal / approval_required",
        },
    }


def bench_reference(bench: Any, device_ids: dict[str, str] | None = None) -> dict[str, Any]:
    device_ids = device_ids or {}
    return {name: reference_file(bench, name, device_ids.get(name)) for name in bench.instruments}
