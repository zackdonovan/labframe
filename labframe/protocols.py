"""Protocols: reusable, parameterized experiment procedures.

A protocol is a plain Python function that drives a :class:`~labframe.bench.Bench`.
Because it only acts through the bench, every step it takes is checked against
safety envelopes and written to the run ledger under the caller's name, whether
that caller is a person, a script, or an agent. Each protocol declares a JSON
schema for its arguments, so agents can discover and call it as a tool, and a
run records which protocols ran with which arguments, so ``labframe rerun`` can
reproduce it.

Built in, for the simulated diode bench (and any bench with the same roles):

* ``settle_temperature``  ramp the stage within its step limit and wait for it to hold
* ``iv_curve``            sweep the SMU, fit the Shockley equation
* ``temperature_series``  IV curves at several temperatures, fit dV/dT
* ``calibrate_temperature`` closed loop: find the stage temperature at which the
  diode's forward voltage at a reference current hits a target
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np

from labframe.instruments import as_finite

if TYPE_CHECKING:
    from labframe.bench import Bench

K_B = 1.380649e-23
Q_E = 1.602176634e-19


@dataclass
class Protocol:
    name: str
    experiment: str
    description: str
    fn: Callable[..., dict[str, Any]]
    schema: dict[str, Any] = field(default_factory=dict)


_REGISTRY: dict[str, Protocol] = {}


def protocol(name: str, experiment: str, description: str, schema: dict[str, Any]):
    def deco(fn: Callable[..., dict[str, Any]]):
        _REGISTRY[name] = Protocol(name, experiment, description, fn, {"type": "object", "additionalProperties": False, **schema})
        return fn

    return deco


# --- argument validation ---------------------------------------------------------------

MAX_STRING = 10_000  # default cap on any string an agent sends (reasons, notes, names)
MAX_ITEMS = 10_000  # default cap on any array
MAX_DEPTH = 20


class SchemaError(ValueError):
    """Arguments don't match a tool's or protocol's declared JSON schema."""


def validate(schema: dict[str, Any], value: Any, path: str = "arguments", _depth: int = 0) -> Any:
    """Check ``value`` against a JSON-schema subset and return it with integers normalized.

    Supports ``type`` (string, number, integer, boolean, object, array, null, or a list),
    ``properties``, ``required``, ``additionalProperties`` (bool), ``items``, ``enum``,
    ``minimum``/``maximum``, ``maxLength``, ``minItems``/``maxItems``. Numbers must be
    finite and never booleans. Strings and arrays have default size caps, so a call can't
    smuggle megabytes into the ledger. This is how agent-supplied arguments are held to
    what a tool or protocol declares, including its bounds (``steps <= 2001``).
    """
    if _depth > MAX_DEPTH:
        raise SchemaError(f"{path}: nested too deeply")
    types = schema.get("type")
    if types is not None:
        allowed = types if isinstance(types, list) else [types]
        if not any(_is_type(value, t) for t in allowed):
            raise SchemaError(f"{path}: expected {' or '.join(allowed)}, got {type(value).__name__}")
    if "enum" in schema and value not in schema["enum"]:
        raise SchemaError(f"{path}: must be one of {schema['enum']}")
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        if as_finite(value) is None:
            raise SchemaError(f"{path}: must be a finite number")
        if "minimum" in schema and value < schema["minimum"]:
            raise SchemaError(f"{path}: must be >= {schema['minimum']}")
        if "maximum" in schema and value > schema["maximum"]:
            raise SchemaError(f"{path}: must be <= {schema['maximum']}")
        if types == "integer" and isinstance(value, float):
            return int(value)
        return value
    if isinstance(value, str):
        if len(value) > schema.get("maxLength", MAX_STRING):
            raise SchemaError(f"{path}: longer than {schema.get('maxLength', MAX_STRING)} characters")
        return value
    if isinstance(value, list):
        if len(value) > schema.get("maxItems", MAX_ITEMS):
            raise SchemaError(f"{path}: more than {schema.get('maxItems', MAX_ITEMS)} items")
        if len(value) < schema.get("minItems", 0):
            raise SchemaError(f"{path}: fewer than {schema['minItems']} items")
        items = schema.get("items") or {}
        return [validate(items, v, f"{path}[{i}]", _depth + 1) for i, v in enumerate(value)]
    if isinstance(value, dict):
        if len(value) > MAX_ITEMS:
            raise SchemaError(f"{path}: too many keys")
        props = schema.get("properties") or {}
        missing = [k for k in schema.get("required", []) if k not in value]
        if missing:
            raise SchemaError(f"{path}: missing required {', '.join(missing)}")
        extra = [k for k in value if k not in props]
        if extra and schema.get("additionalProperties", True) is False:
            raise SchemaError(f"{path}: unexpected {', '.join(map(str, extra))} (allowed: {', '.join(props) or 'none'})")
        out = {}
        for k, v in value.items():
            if not isinstance(k, str) or len(k) > 200:
                raise SchemaError(f"{path}: invalid key {str(k)[:40]!r}")
            out[k] = validate(props.get(k, {}), v, f"{path}.{k}", _depth + 1)
        return out
    if value is None:
        return value
    raise SchemaError(f"{path}: unsupported value of type {type(value).__name__}")


def _is_type(value: Any, t: str) -> bool:
    if t == "string":
        return isinstance(value, str)
    if t == "boolean":
        return isinstance(value, bool)
    if t == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if t == "integer":
        return (isinstance(value, int) and not isinstance(value, bool)) or (isinstance(value, float) and value.is_integer())
    if t == "object":
        return isinstance(value, dict)
    if t == "array":
        return isinstance(value, list)
    if t == "null":
        return value is None
    return True


def validate_protocol_args(name: str, args: dict[str, Any] | None) -> dict[str, Any]:
    """Hold an untrusted caller's protocol arguments to the protocol's schema.

    Rejects arguments the schema doesn't declare (a protocol function's hidden keyword
    arguments such as ``table``, ``dwell_s``, or ``poll_s`` are for trusted Python callers
    only) and values outside declared bounds. Raises :class:`SchemaError`.
    """
    proto = get_protocol(name)
    return validate(proto.schema, dict(args or {}), path=f"{name} args")


def get_protocol(name: str) -> Protocol:
    try:
        return _REGISTRY[name]
    except KeyError:
        raise KeyError(f"unknown protocol {name!r} (protocols: {', '.join(_REGISTRY)})") from None


def list_protocols() -> list[dict[str, Any]]:
    return [{"name": p.name, "experiment": p.experiment, "description": p.description, "args": p.schema} for p in _REGISTRY.values()]


def _num(desc: str, default: float | None = None, **extra: Any) -> dict[str, Any]:
    d: dict[str, Any] = {"type": "number", "description": desc, **extra}
    if default is not None:
        d["default"] = default
    return d


# --- temperature ---------------------------------------------------------------------


@protocol(
    "settle_temperature",
    "thermal_settle",
    "Ramp the thermal stage to a setpoint (respecting its max step) and wait until it holds within tolerance.",
    {
        "properties": {
            "setpoint_c": _num("Target temperature in C"),
            "tolerance_c": _num("How close counts as settled", 0.05, minimum=0.001, maximum=10),
            "timeout_s": _num("Give up after this long", 600, minimum=1, maximum=7200),
            "stage": {"type": "string", "default": "stage", "maxLength": 100},
        },
        "required": ["setpoint_c"],
    },
)
def settle_temperature(
    bench: Bench,
    setpoint_c: float,
    tolerance_c: float = 0.05,
    timeout_s: float = 600,
    poll_s: float = 2.0,
    consecutive: int = 3,
    stage: str = "stage",
    actor: str = "script",
) -> dict[str, Any]:
    inst = bench.instrument(stage)
    spec = inst.setting("setpoint_c")
    start = bench.clock.now()
    current = inst.current_settings().get("setpoint_c", setpoint_c)
    # Ramp in steps the envelope allows.
    while spec.max_step is not None and abs(setpoint_c - current) > spec.max_step:
        current = current + math.copysign(spec.max_step, setpoint_c - current)
        bench.set(stage, "setpoint_c", round(current, 6), actor=actor, reason=f"ramp toward {setpoint_c} C")
        bench.wait(3 * getattr(inst, "tau_s", 5.0), actor=actor, reason="ramp step")
    bench.set(stage, "setpoint_c", setpoint_c, actor=actor, reason="settle")
    ok = 0
    last: dict[str, float] = {}
    while bench.clock.now() - start < timeout_s:
        bench.clock.sleep(poll_s)
        last = bench.read(stage, actor=actor)
        ok = ok + 1 if abs(last["error_c"]) <= tolerance_c else 0
        if ok >= consecutive:
            return {
                "results": {"settled": True, "temperature_c": last["temperature_c"], "settle_time_s": round(bench.clock.now() - start, 1)}
            }
    raise TimeoutError(
        f"{stage} did not settle within {tolerance_c} C of {setpoint_c} C in {timeout_s}s (last reading {last.get('temperature_c')} C)"
    )


# --- IV curves ---------------------------------------------------------------------


def fit_diode(rows: list[dict[str, float]], temp_c: float, i_min: float = 1e-6, i_max: float = 1e-3) -> dict[str, Any]:
    """Fit ln(I) = ln(Is) + V/(n*Vt) on the exponential region of an IV curve."""
    v = np.array([r["voltage_v"] for r in rows if i_min <= r["current_a"] <= i_max and not r.get("in_compliance")])
    i = np.array([r["current_a"] for r in rows if i_min <= r["current_a"] <= i_max and not r.get("in_compliance")])
    out: dict[str, Any] = {"temperature_c": round(temp_c, 3), "fit_points": int(len(v))}
    if len(v) >= 3:
        slope, intercept = np.polyfit(v, np.log(i), 1)
        vt = K_B * (temp_c + 273.15) / Q_E
        out["ideality_n"] = round(float(1.0 / (slope * vt)), 4)
        out["saturation_current_a"] = float(math.exp(intercept))
        pred = slope * v + intercept
        ss_res = float(np.sum((np.log(i) - pred) ** 2))
        ss_tot = float(np.sum((np.log(i) - np.log(i).mean()) ** 2)) or 1.0
        out["fit_r2"] = round(1 - ss_res / ss_tot, 6)
    # forward voltage at 1 mA, interpolated in log-current
    pts = sorted((r["current_a"], r["voltage_v"]) for r in rows if r["current_a"] > 0 and not r.get("in_compliance"))
    for (i0, v0), (i1, v1) in zip(pts, pts[1:]):
        if i0 <= 1e-3 <= i1 and i1 > i0:
            frac = (math.log(1e-3) - math.log(i0)) / (math.log(i1) - math.log(i0))
            out["v_at_1ma"] = round(v0 + frac * (v1 - v0), 5)
            break
    return out


@protocol(
    "iv_curve",
    "diode_iv",
    "Sweep the source-measure unit's voltage, record current at each step, and fit the diode's ideality factor, "
    "saturation current, and forward voltage at 1 mA. Optionally settles the stage temperature first.",
    {
        "properties": {
            "start_v": _num("Sweep start (V)", 0.0),
            "stop_v": _num("Sweep stop (V)", 0.8),
            "steps": {"type": "integer", "default": 33, "minimum": 2, "maximum": 2001},
            "samples": {"type": "integer", "default": 3, "minimum": 1, "maximum": 50, "description": "Readings averaged per step"},
            "temperature_c": _num("Settle the stage here first (omit to use the current temperature)"),
            "compliance_a": _num("SMU current limit (A)", 0.02, minimum=0),
        }
    },
)
def iv_curve(
    bench: Bench,
    start_v: float = 0.0,
    stop_v: float = 0.8,
    steps: int = 33,
    samples: int = 3,
    temperature_c: float | None = None,
    compliance_a: float = 0.02,
    dwell_s: float = 0.05,
    smu: str = "smu",
    stage: str = "stage",
    table: str | None = None,
    actor: str = "script",
) -> dict[str, Any]:
    if temperature_c is not None:
        settle_temperature(bench, temperature_c, stage=stage, actor=actor)
    bench.set(smu, "compliance_a", compliance_a, actor=actor, reason="iv_curve current limit")
    rows: list[dict[str, float]] = []
    try:
        for v in np.linspace(start_v, stop_v, int(steps)):
            bench.set(smu, "voltage_v", round(float(v), 6), actor=actor, reason="iv_curve step")
            bench.clock.sleep(dwell_s)
            reads = bench.sample(smu, n=samples, interval_s=0.01, actor=actor)
            currents = sorted(r["current_a"] for r in reads)
            rows.append(
                {
                    "voltage_v": round(float(np.mean([r["voltage_v"] for r in reads])), 6),
                    "current_a": float(currents[len(currents) // 2]),
                    "in_compliance": max(r["in_compliance"] for r in reads),
                }
            )
    finally:
        bench.set(smu, "voltage_v", 0.0, actor=actor, reason="iv_curve: return output to 0 V")
    temp = bench.read(stage, actor=actor)["temperature_c"] if stage in bench.instruments else 25.0
    for r in rows:
        r["temperature_c"] = temp
    name = table or f"iv_{temp:.1f}C".replace(".", "p")
    rel = bench.record_table(name, rows, actor=actor)
    results = fit_diode(rows, temp)
    results["file"] = rel
    if table is None:  # standalone sweep; series protocols record their own summary
        bench.record_results(results, actor=actor)
    return {"results": results, "rows": len(rows), "file": rel}


@protocol(
    "temperature_series",
    "temperature_series",
    "Measure IV curves at several stage temperatures and fit how the diode's forward voltage at 1 mA changes "
    "with temperature (mV per kelvin).",
    {
        "properties": {
            "temperatures_c": {"type": "array", "items": {"type": "number"}, "default": [15, 25, 35, 45], "minItems": 1, "maxItems": 20},
            "stop_v": _num("Sweep stop (V)", 0.8),
            "steps": {"type": "integer", "default": 33, "minimum": 2, "maximum": 2001},
        }
    },
)
def temperature_series(
    bench: Bench,
    temperatures_c: list[float] | None = None,
    stop_v: float = 0.8,
    steps: int = 33,
    actor: str = "script",
) -> dict[str, Any]:
    temperatures_c = list(temperatures_c or [15, 25, 35, 45])
    points = []
    for t in temperatures_c:
        r = iv_curve(bench, stop_v=stop_v, steps=steps, temperature_c=t, table=f"iv_{t:g}C".replace(".", "p"), actor=actor)["results"]
        points.append(r)
    summary = [{"temperature_c": p["temperature_c"], "v_at_1ma": p.get("v_at_1ma"), "ideality_n": p.get("ideality_n")} for p in points]
    bench.record_table("summary", summary, actor=actor)
    good = [p for p in points if p.get("v_at_1ma") is not None]
    results: dict[str, Any] = {"temperatures_c": temperatures_c, "points": len(good)}
    if len(good) >= 2:
        slope, intercept = np.polyfit([p["temperature_c"] for p in good], [p["v_at_1ma"] for p in good], 1)
        results["dv_dt_mv_per_k"] = round(float(slope) * 1000, 3)
        results["v_at_1ma_25c"] = round(float(slope * 25 + intercept), 5)
        results["mean_ideality_n"] = round(float(np.mean([p["ideality_n"] for p in good if "ideality_n" in p])), 4)
    bench.record_results(results, actor=actor)
    return {"results": results, "per_temperature": points}


# --- closed loop -------------------------------------------------------------------


def voltage_for_current(bench: Bench, target_a: float, smu: str = "smu", v_max: float = 0.8, tol_a_frac: float = 0.01, actor: str = "script") -> float:
    """Inner loop: bisect the SMU voltage until the measured current hits ``target_a``."""
    lo, hi = 0.0, v_max
    try:
        for _ in range(30):
            mid = round(0.5 * (lo + hi), 6)
            bench.set(smu, "voltage_v", mid, actor=actor, reason=f"seek {target_a} A")
            reads = bench.sample(smu, n=3, interval_s=0.01, actor=actor)
            i = sorted(r["current_a"] for r in reads)[1]
            if abs(i - target_a) <= tol_a_frac * target_a:
                return mid
            if i < target_a:
                lo = mid
            else:
                hi = mid
        return round(0.5 * (lo + hi), 6)
    finally:
        bench.set(smu, "voltage_v", 0.0, actor=actor, reason="return output to 0 V")


@protocol(
    "calibrate_temperature",
    "temperature_calibration",
    "Closed loop: find the stage temperature at which the diode needs exactly target_v volts to pass 1 mA "
    "(secant search on temperature, bisection on voltage). Useful for using the diode as a thermometer.",
    {
        "properties": {
            "target_v": _num("Forward voltage at 1 mA to hit (V)", 0.62),
            "t_low": _num("Lower bracket (C)", 15),
            "t_high": _num("Upper bracket (C)", 45),
            "tolerance_v": _num("Stop when within this (V)", 0.0005, minimum=1e-6),
            "max_iterations": {"type": "integer", "default": 8, "minimum": 1, "maximum": 50},
        }
    },
)
def calibrate_temperature(
    bench: Bench,
    target_v: float = 0.62,
    t_low: float = 15,
    t_high: float = 45,
    tolerance_v: float = 0.0005,
    max_iterations: int = 8,
    actor: str = "script",
) -> dict[str, Any]:
    history = []

    def measure(t: float) -> float:
        settle_temperature(bench, t, actor=actor)
        v = voltage_for_current(bench, 1e-3, actor=actor)
        history.append({"iteration": len(history), "temperature_c": round(t, 4), "v_at_1ma": v, "error_v": round(v - target_v, 6)})
        bench._log("protocol.step", {"protocol": "calibrate_temperature", **history[-1]}, actor=actor)
        return v - target_v

    t0, t1 = t_low, t_high
    f0, f1 = measure(t0), measure(t1)
    if f0 * f1 > 0:
        raise ValueError(f"target {target_v} V is not bracketed by {t_low}-{t_high} C (errors {f0:+.4f}, {f1:+.4f} V)")
    converged = False
    for _ in range(max_iterations):
        t2 = t1 - f1 * (t1 - t0) / (f1 - f0) if f1 != f0 else 0.5 * (t0 + t1)
        t2 = min(max(t2, min(t_low, t_high)), max(t_low, t_high))
        f2 = measure(t2)
        t0, f0, t1, f1 = t1, f1, t2, f2
        if abs(f2) <= tolerance_v:
            converged = True
            break
    bench.record_table("calibration", history, actor=actor)
    results = {
        "converged": converged,
        "target_v": target_v,
        "calibrated_temperature_c": round(t1, 3),
        "achieved_v": round(f1 + target_v, 6),
        "iterations": len(history),
    }
    bench.record_results(results, actor=actor)
    return {"results": results, "history": history}


# --- generic scans (Bluesky-style) --------------------------------------------------------


@protocol(
    "line_scan",
    "line_scan",
    "Step one setting of one instrument from start to stop in num points, reading detectors at each point "
    "(like Bluesky's scan plan). Every step goes through the bench's envelope. Returns the table and the "
    "point with the largest value of peak_channel, if given.",
    {
        "properties": {
            "instrument": {"type": "string", "description": "Instrument to move, e.g. motor", "maxLength": 100},
            "setting": {"type": "string", "description": "Setting to step, e.g. position_mm", "maxLength": 100},
            "start": _num("First value"),
            "stop": _num("Last value"),
            "num": {"type": "integer", "minimum": 2, "maximum": 501},
            "detectors": {"type": "array", "items": {"type": "string"}, "maxItems": 20, "description": "Instruments to read at each point"},
            "peak_channel": {"type": "string", "description": "Optional detector channel whose maximum to report, e.g. counts"},
            "settle_s": _num("Wait after each move (s)", 0.0, minimum=0, maximum=600),
        },
        "required": ["instrument", "setting", "start", "stop", "num", "detectors"],
    },
)
def line_scan(
    bench: Bench,
    instrument: str,
    setting: str,
    start: float,
    stop: float,
    num: int,
    detectors: list[str],
    peak_channel: str | None = None,
    settle_s: float = 0.0,
    actor: str = "script",
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for x in np.linspace(start, stop, int(num)):
        bench.set(instrument, setting, round(float(x), 6), actor=actor, reason="line_scan")
        if settle_s:
            bench.clock.sleep(settle_s)
        row: dict[str, Any] = {setting: round(float(x), 6)}
        for det in detectors:
            row.update(bench.read(det, actor=actor))
        rows.append(row)
    rel = bench.record_table(f"scan_{instrument}_{setting}", rows, actor=actor)
    results: dict[str, Any] = {"points": len(rows), "file": rel}
    if peak_channel and rows and peak_channel in rows[0]:
        best = max(rows, key=lambda r: r[peak_channel])
        results.update({"peak_at": best[setting], "peak_value": best[peak_channel]})
        # centroid of the top of the peak, a better estimate than the best point alone
        top = [r for r in rows if r[peak_channel] >= 0.5 * best[peak_channel]]
        w = sum(r[peak_channel] for r in top)
        if w > 0:
            results["centroid"] = round(sum(r[setting] * r[peak_channel] for r in top) / w, 6)
    bench.record_results({f"line_scan[{instrument}.{setting}]": results}, actor=actor)
    return {"results": results, "rows": rows}
