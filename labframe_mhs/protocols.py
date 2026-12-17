"""Magnetometer protocols, registered with LabFrame so agents can rehearse and run them.

* ``zeeman_scan``       set the coil current, sweep the laser across the line, fit the Zeeman
                        splitting, and report the field magnitude |B|
* ``coil_calibration``  Zeeman scans at several coil currents, then fit
                        |B|(I) = sqrt((B_par + k I)^2 + B_perp^2) for the coil constant k,
                        the residual axial field B_par, the transverse field B_perp, and the
                        current that nulls the axial field

Both act only through the Bench, so every step is checked against the envelopes, interlocks and
approvals, and recorded in the run ledger under the caller's name. They are the "code file" half
of an MHS workflow: an agent works out the procedure step by step, then hands the repetitive part
to a deterministic protocol that it (or a person) can rehearse, rerun, and audit.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import numpy as np

from labframe.protocols import _num, protocol
from labframe_mhs.sim import MU_B_MHZ_PER_G

if TYPE_CHECKING:
    from labframe.bench import Bench


# --- fitting (numpy only) --------------------------------------------------------------------


def levenberg_marquardt(f, p0, x, y, sigma=None, iters: int = 200):
    """Minimise sum(((f(x, p) - y) / sigma)^2). Returns (params, covariance, reduced chi^2)."""
    p = np.asarray(p0, dtype=float)
    w = 1.0 / (np.asarray(sigma, dtype=float) if sigma is not None else np.ones_like(y))
    lam = 1e-3

    def resid(q):
        return (f(x, q) - y) * w

    r = resid(p)
    cost = float(r @ r)
    for _ in range(iters):
        jac = np.empty((len(y), len(p)))
        for j in range(len(p)):
            h = 1e-6 * max(1.0, abs(p[j]))
            q = p.copy()
            q[j] += h
            jac[:, j] = (resid(q) - r) / h
        a = jac.T @ jac
        g = jac.T @ r
        improved = False
        for _ in range(20):
            try:
                step = np.linalg.solve(a + lam * np.diag(np.diag(a) + 1e-12), -g)
            except np.linalg.LinAlgError:
                lam *= 10
                continue
            q = p + step
            rq = resid(q)
            cq = float(rq @ rq)
            if cq < cost:
                p, r, cost, lam, improved = q, rq, cq, max(lam / 10, 1e-12), True
                break
            lam *= 10
        if not improved or float(np.max(np.abs(step))) < 1e-10:
            break
    dof = max(1, len(y) - len(p))
    red = cost / dof
    try:
        cov = np.linalg.inv(jac.T @ jac) * red
    except np.linalg.LinAlgError:
        cov = np.full((len(p), len(p)), np.nan)
    return p, cov, red


def _triplet(x, p):
    c, h, g, a_s, a_p, off = p
    hw2 = (g / 2.0) ** 2
    lor = lambda d: hw2 / (d * d + hw2)  # noqa: E731
    return a_s * (lor(x - c - h) + lor(x - c + h)) + a_p * lor(x - c) + off


def fit_zeeman(detuning: np.ndarray, signal: np.ndarray, g_factor: float = 1.4927) -> dict[str, Any]:
    """Fit two sigma Lorentzians at c +/- h and a pi Lorentzian at c (shared width)."""
    x, y = np.asarray(detuning, float), np.asarray(signal, float)
    off0 = float(np.percentile(y, 10))
    peak = float(np.max(y) - off0)
    c0 = float(np.sum(x * (y - off0).clip(0)) / max(np.sum((y - off0).clip(0)), 1e-12))
    best = None
    for h0 in (0.5, 1.5, 3.0, 5.0, 7.0, 9.0):  # a few starts: the cost has local minima at small h
        p, cov, red = levenberg_marquardt(_triplet, [c0, h0, 1.5, peak, 0.2 * peak, off0], x, y)
        if best is None or red < best[2]:
            best = (p, cov, red)
    p, cov, red = best
    c, h, g, a_s, a_p, off = p
    h = abs(h)
    err = np.sqrt(np.abs(np.diag(cov)))
    shift_per_g = g_factor * MU_B_MHZ_PER_G
    resolved = h > 0.5 * abs(g)  # sigma peaks separated by more than one half width each
    return {
        "center_mhz": round(float(c), 4),
        "splitting_mhz": round(float(2 * h), 4),
        "splitting_err_mhz": round(float(2 * err[1]), 4),
        "width_mhz": round(float(abs(g)), 4),
        "field_g": round(float(h / shift_per_g), 5),
        "field_err_g": round(float(err[1] / shift_per_g), 5),
        "resolved": bool(resolved),
        "reduced_chi2": round(float(red), 3),
    }


def field_model(i, p):
    k, b_par, b_perp = p
    return np.sqrt((b_par + k * i) ** 2 + b_perp**2)


def fit_coil(currents, fields, errors=None) -> dict[str, Any]:
    i, b = np.asarray(currents, float), np.asarray(fields, float)
    sig = np.asarray(errors, float) if errors is not None else None
    if sig is not None:
        sig = np.where(sig > 0, sig, np.median(sig[sig > 0]) if np.any(sig > 0) else 1.0)
    best = None
    for bp0 in (-0.5, 0.0, 0.5):
        p, cov, red = levenberg_marquardt(field_model, [1.0, bp0, 0.1], i, b, sig)
        if best is None or red < best[2]:
            best = (p, cov, red)
    p, cov, red = best
    k, b_par, b_perp = p
    if k < 0:  # the model is symmetric under (k, B_par) -> (-k, -B_par)
        k, b_par = -k, -b_par
    err = np.sqrt(np.abs(np.diag(cov)))
    null_i = -b_par / k if k else float("nan")
    null_err = abs(null_i) * math.hypot(err[1] / b_par if b_par else 0.0, err[0] / k if k else 0.0)
    return {
        "coil_constant_g_per_a": round(float(k), 5),
        "coil_constant_err_g_per_a": round(float(err[0]), 5),
        "background_parallel_g": round(float(b_par), 5),
        "background_parallel_err_g": round(float(err[1]), 5),
        "background_perp_g": round(float(abs(b_perp)), 5),
        "background_perp_err_g": round(float(err[2]), 5),
        "null_current_a": round(float(null_i), 5),
        "null_current_err_a": round(float(null_err), 5),
        "reduced_chi2": round(float(red), 3),
    }


# --- helpers ------------------------------------------------------------------------------------


def ramp(bench: Bench, device: str, setting: str, target: float, actor: str, reason: str, dwell_s: float = 0.0) -> None:
    """Move a setting to ``target`` in steps its envelope allows."""
    inst = bench.instrument(device)
    spec = inst.setting(setting)
    current = inst.current_settings().get(setting, target)
    while spec.max_step is not None and abs(target - current) > spec.max_step + 1e-12:
        if spec.free_toward_default and spec.moves_toward_default(target, current):
            break
        current = round(current + math.copysign(spec.max_step, target - current), 9)
        bench.set(device, setting, current, actor=actor, reason=f"{reason} (ramp step)")
        if dwell_s:
            bench.wait(dwell_s, actor=actor, reason="ramp dwell")
    bench.set(device, setting, target, actor=actor, reason=reason)


# --- protocols ----------------------------------------------------------------------------------


@protocol(
    "zeeman_scan",
    "zeeman_scan",
    "Set the coil current, sweep the laser detuning across the line while the camera records fluorescence, "
    "and fit the Zeeman splitting to get the field magnitude |B| in gauss. Leaves the laser at 0 MHz detuning.",
    {
        "properties": {
            "current_a": _num("Coil current during the scan (A)"),
            "span_mhz": _num("Total detuning span, centred on 0 (MHz)", 24.0, minimum=1, maximum=60),
            "step_mhz": _num("Detuning step (MHz)", 0.4, minimum=0.02, maximum=5),
            "table": {"type": "string", "maxLength": 100, "description": "Name for the recorded data table"},
        },
        "required": ["current_a"],
    },
)
def zeeman_scan(
    bench: Bench,
    current_a: float,
    span_mhz: float = 24.0,
    step_mhz: float = 0.4,
    table: str | None = None,
    laser: str = "laser",
    coils: str = "coils",
    camera: str = "camera",
    gate: str = "fg",
    actor: str = "script",
) -> dict[str, Any]:
    ramp(bench, coils, "current_a", current_a, actor, f"zeeman_scan at {current_a} A")
    pts = np.round(np.arange(-span_mhz / 2, span_mhz / 2 + 1e-9, step_mhz), 6)
    rows: list[dict[str, float]] = []
    g_inst = bench.instrument(gate) if gate in bench.instruments else None
    frames = bench.instrument(camera).current_settings().get("frames", 4.0)
    try:
        ramp(bench, laser, "detuning_mhz", float(pts[0]), actor, "zeeman_scan: go to scan start")
        for d in pts:
            bench.set(laser, "detuning_mhz", float(d), actor=actor, reason="zeeman_scan step")
            r = bench.read(camera, actor=actor)
            rows.append({"detuning_mhz": float(d), "current_a": current_a, **r})
            rate = g_inst.current_settings().get("rep_rate_hz", 5.0) if g_inst is not None else 10.0
            bench.clock.sleep(frames / max(rate, 0.1))  # one triggered frame per gate pulse
    finally:
        ramp(bench, laser, "detuning_mhz", 0.0, actor, "zeeman_scan: back to line centre")
    name = table or f"zeeman_{current_a:.3f}A".replace(".", "p")
    rel = bench.record_table(name, rows, actor=actor)
    saturated = sum(1 for r in rows if r["saturated"])
    if saturated:
        raise ValueError(
            f"camera clipped on {saturated}/{len(rows)} points, so the fit would be biased; "
            "lower camera exposure_ms or gain_db (or laser current) and scan again"
        )
    g_factor = getattr(bench.instrument(camera), "g", 1.4927)
    fit = fit_zeeman(np.array([r["detuning_mhz"] for r in rows]), np.array([r["roi_signal"] for r in rows]), g_factor)
    fit.update(current_a=current_a, file=rel, points=len(rows), peak_adu=max(r["peak_adu"] for r in rows))
    return {"results": fit, "rows": len(rows), "file": rel}


@protocol(
    "coil_calibration",
    "coil_calibration",
    "Calibrate the bias coils: Zeeman scans at several coil currents, then fit |B|(I) = sqrt((B_par + k I)^2 + B_perp^2) "
    "for the coil constant k (G/A), residual axial field B_par, transverse field B_perp, and the current that nulls the "
    "axial field. Uses only points where the Zeeman components are resolved. Returns the coils to 0 A.",
    {
        "properties": {
            "currents_a": {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 40,
                           "default": [0.6, 0.9, 1.2, 1.5, 1.8, 2.1, 2.4]},
            "span_mhz": _num("Detuning span per scan (MHz)", 28.0, minimum=1, maximum=60),
            "step_mhz": _num("Detuning step (MHz)", 0.4, minimum=0.02, maximum=5),
        }
    },
)
def coil_calibration(
    bench: Bench,
    currents_a: list[float] | None = None,
    span_mhz: float = 28.0,
    step_mhz: float = 0.4,
    coils: str = "coils",
    actor: str = "script",
) -> dict[str, Any]:
    currents = list(currents_a or [0.6, 0.9, 1.2, 1.5, 1.8, 2.1, 2.4])
    scans: list[dict[str, Any]] = []
    try:
        for i in sorted(currents):
            res = zeeman_scan(bench, current_a=float(i), span_mhz=span_mhz, step_mhz=step_mhz, coils=coils, actor=actor)["results"]
            scans.append(res)
    finally:
        ramp(bench, coils, "current_a", 0.0, actor, "coil_calibration: coils back to 0 A")
    used = [s for s in scans if s["resolved"]]
    rows = [{k: s[k] for k in ("current_a", "splitting_mhz", "splitting_err_mhz", "field_g", "field_err_g", "width_mhz", "center_mhz", "resolved")} for s in scans]
    rel = bench.record_table("coil_calibration", rows, actor=actor)
    if len(used) < 3:
        raise ValueError(f"only {len(used)} scans resolved the Zeeman components; use larger currents or a narrower line (lower laser power)")
    fit = fit_coil([s["current_a"] for s in used], [s["field_g"] for s in used], [s["field_err_g"] for s in used])
    fit.update(scans=len(scans), scans_used=len(used), file=rel,
               line_center_mhz=round(float(np.mean([s["center_mhz"] for s in used])), 4))
    bench.record_results(fit, actor=actor)
    return {"results": fit, "scans": rows, "file": rel}
