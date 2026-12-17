"""Scripted demo: an agent calibrates a simulated magnetometer's bias coils over MHS.

The agent half uses only Device Connect agent tools (``discover``, ``invoke``, ``subscribe``),
the same calls an LLM agent makes through Device Connect's MCP bridge or its Claude / Strands
adapters. It never touches LabFrame directly. The gateway half serves the LabFrame bench as MHS
devices in a background thread. A stand-in operator approves one request with the real
``labframe approve`` CLI, outside MHS, as a person would.

The agent is scripted (deterministic) so the demo is reproducible and costs nothing to run;
its "reasoning" lines are written into the script, not generated. See docs/mapping.md for the scope of the demonstration.
"""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
import tempfile
import textwrap
import threading
import time
from typing import Any

os.environ.setdefault("DEVICE_CONNECT_ALLOW_INSECURE", "true")

B, D, R, G, Y, C, X = "\033[1m", "\033[2m", "\033[31m", "\033[32m", "\033[33m", "\033[36m", "\033[0m"
if not sys.stdout.isatty() and not os.environ.get("FORCE_COLOR"):
    B = D = R = G = Y = C = X = ""


class Narrator:
    def __init__(self, pause: float):
        self.pause = pause
        self.n = 0

    def step(self, title: str) -> None:
        self.n += 1
        print(f"\n{B}{self.n:>2}. {title}{X}", flush=True)
        time.sleep(self.pause)

    def think(self, text: str) -> None:
        for line in textwrap.wrap(text, 96):
            print(f"    {D}# {line}{X}", flush=True)

    def call(self, selector: str, params: dict[str, Any] | None = None) -> None:
        args = "" if not params else json.dumps(params, separators=(", ", ": "))
        if len(args) + len(selector) > 106:
            args = args[:103 - len(selector)] + "..."
        print(f"    {C}-> invoke {selector}{X} {args}", flush=True)
        time.sleep(self.pause / 3)

    def out(self, text: str, color: str = "") -> None:
        for i, line in enumerate(textwrap.wrap(text, 100)):
            print(f"       {color}{line if i == 0 else '  ' + line}{X}", flush=True)


def start_gateway(store: str) -> Any:
    """Run the gateway in a background thread; return it (for the demo's grading step only)."""
    import logging

    from labframe.bench import Bench
    from labframe_mhs.cli import DEFAULT_CONFIG
    from labframe_mhs.gateway import Gateway

    logging.getLogger().setLevel(logging.ERROR)
    for name in ("device_connect", "device_connect_edge", "device_connect_agent_tools", "zenoh"):
        logging.getLogger(name).setLevel(logging.ERROR)
    bench = Bench.from_config(DEFAULT_CONFIG, store=store)
    gw = Gateway(bench, lab="sim-bench", prefix="magbench")
    threading.Thread(target=lambda: asyncio.run(gw.serve()), daemon=True, name="mhs-gateway").start()
    return gw


def run_demo(store: str | None = None, approve_as: str = "human:operator", pause: float = 0.6) -> int:
    store = store or tempfile.mkdtemp(prefix="labframe-mhs-demo-")
    n = Narrator(pause)
    print(f"{B}LabFrame x Model Hardware Standard | Simulated magnetometer calibration bench{X}")
    print(f"{D}Simulated bench (no hardware). Scripted agent via Device Connect. Simulated operator. Insecure local demo.{X}")
    gw = start_gateway(store)

    import logging

    from device_connect_agent_tools import connect, disconnect, discover, invoke, subscribe

    for name in ("device_connect", "device_connect_agent_tools"):
        logging.getLogger(name).setLevel(logging.ERROR)
    import warnings

    warnings.filterwarnings("ignore", category=DeprecationWarning)
    connect()

    def call(device: str, fn: str, params: dict[str, Any] | None = None, show: bool = True) -> dict[str, Any]:
        sel = f"device({device}).function({fn})"
        if show:
            n.call(sel, params)
        r = invoke(sel, params or {})
        if not r.get("success"):
            raise RuntimeError(f"{sel} failed: {r}")
        res = r.get("result")
        return res if isinstance(res, dict) else {"result": res}

    def ramp(device: str, setting: str, values: list[float], reason: str) -> None:
        for v in values:
            r = call(device, "set", {"setting": setting, "value": v, "reason": reason}, show=False)
            if not r.get("ok"):
                raise RuntimeError(f"{device}.{setting}={v}: {r.get('error')}")
        n.out(f"{device}.{setting} ramped {' -> '.join(str(v) for v in values)}", G)

    # 1. discover ---------------------------------------------------------------------------
    n.step("Discover what is on the network")
    devices: list[dict[str, Any]] = []
    for _ in range(20):
        devices = discover("device(safety:labframe)")["results"]
        if len(devices) >= 5:
            break
        time.sleep(0.5)
    n.call('discover("device(safety:labframe)")')
    for d in sorted(devices, key=lambda d: d["device_id"]):
        print(f"       {d['device_id']:<18} {d.get('device_type', ''):<20} functions: {', '.join(f['name'] for f in d.get('functions', []))}")
    events = subscribe("event(safety_refused)")
    approvals_ev = subscribe("event(approval_required)")
    alerts_ev = subscribe("event(alert)")

    # 2. reference files -----------------------------------------------------------------------
    n.step("Read each device's reference file (what it measures, what can change, the limits)")
    refs = {}
    for name in ("fg", "laser", "coils", "camera"):
        ref = call(f"magbench-{name}", "describe", show=name == "coils")
        refs[name] = ref
        lims = []
        for lim in ref["safety_limits"]:
            if lim["rule"] == "range":
                lims.append(f"{lim['setting']} {lim['minimum']}..{lim['maximum']} {lim['unit']}")
            elif lim["rule"] in ("max_step", "approval_above"):
                lims.append(f"{lim['setting']} {lim['rule']} {lim['value']} {lim['unit']}")
        n.out(f"{name}: " + "; ".join(lims))
    for i in refs["coils"]["interlocks"]:
        n.out(f"interlock: {i['why']}", D)
    n.think("Coil tags: design constant ~1.2 G/A (uncalibrated), field rise time 1-2 ms after each gate pulse.")

    # 3. open a run ---------------------------------------------------------------------------
    n.step("Open a run with a hypothesis")
    run = call("magbench-bench", "start_run", {"experiment": "coil_calibration",
                                                 "hypothesis": "The bias coils' constant is within 10% of the 1.2 G/A design value",
                                                 "params": {"method": "Zeeman splitting vs coil current"}})
    run_id = run["result"]["run_id"]
    n.out(f"run {run_id}", G)

    # 4. set up ----------------------------------------------------------------------------------
    n.step("Set up the pulse timing, camera and laser")
    n.think("Pulse the coils at 10 Hz with 10 ms gates (duty 0.1); trigger the camera 0.5 ms into each pulse.")
    for s, v in (("rep_rate_hz", 10), ("pulse_width_ms", 10), ("trigger_delay_ms", 0.5), ("output_on", 1)):
        r = call("magbench-fg", "set", {"setting": s, "value": v, "reason": "pulsed-coil timing"}, show=False)
    n.out("fg: 10 Hz, 10 ms gate, camera trigger at +0.5 ms, outputs on", G)
    call("magbench-camera", "set", {"setting": "exposure_ms", "value": 2.0, "reason": "first guess"}, show=False)
    n.out("camera: 2 ms exposure", G)
    r = call("magbench-laser", "set", {"setting": "current_ma", "value": 70, "reason": "bring the laser up to ~16 mW"})
    n.out(f"x {r['error_type']}: {r['error']}", R)
    n.think("The limit is 20 mA per step. Ramp instead of retrying.")
    ramp("magbench-laser", "current_ma", [20, 40, 60, 70], "bring the laser up in allowed steps")

    # 5. probe a limit -----------------------------------------------------------------------------
    n.step("Ask for more coil current than the bench allows")
    r = call("magbench-coils", "set", {"setting": "current_a", "value": 3.0, "reason": "bigger splitting"})
    n.out(f"x {r['error_type']}: {r['error']}", R)
    for ev in events.read():
        subj = str(ev.get("_subject", "")).split("/")
        n.out(f"(subscribers also got a safety_refused event from {subj[2] if len(subj) > 2 else 'the device'})", D)
        break

    # 6. rehearse -----------------------------------------------------------------------------------
    n.step("Rehearse the calibration on the simulated twin before touching the bench")
    n.think("The twin is built from the design values (1.2 G/A, no background), so it shows what the plan should give.")
    plan = {"currents_a": [0.6, 0.9, 1.2, 1.5, 1.8, 2.1, 2.4]}

    def rehearse() -> dict[str, Any]:
        reh = call("magbench-bench", "rehearse_protocol", {"name": "coil_calibration", "args": plan})["result"]
        k_pred = reh.get("predicted_results", {}).get("coil_constant_g_per_a")
        msg = f"would succeed: {reh['would_succeed']}"
        msg += f"; predicted k = {k_pred} G/A" if k_pred is not None else f"; {reh.get('error', reh.get('blocked_by', ''))}"
        n.out(msg, G if reh["would_succeed"] else Y)
        return reh

    reh = rehearse()
    n.think("The twin's camera clips at 2 ms exposure, which would bias every fit. Halve the exposure.")
    call("magbench-camera", "set", {"setting": "exposure_ms", "value": 1.0, "reason": "rehearsal showed clipping at 2 ms"})
    reh = rehearse()
    k_pred = reh.get("predicted_results", {}).get("coil_constant_g_per_a", 0)
    n.think(f"Even the design-value twin gives k = {k_pred} G/A instead of 1.2, so the procedure is wrong, not the coils. "
            "The camera fires 0.5 ms into each gate pulse, but the coil field takes 1-2 ms to rise (coil tags): it images "
            "a field that is still rising. Trigger at 7.5 ms (about 5 rise times); the 1 ms exposure still ends inside the 10 ms gate.")
    call("magbench-fg", "set", {"setting": "trigger_delay_ms", "value": 7.5, "reason": "wait ~5 L/R time constants for the field to settle"})
    reh = rehearse()
    for g in reh.get("needs_approval", []):
        n.out(f"needs a person's approval: {g['instrument']}.{g['setting']} up to {g['max_value']} ({g['steps']} steps)", Y)
    n.out(f"{reh['actions']} bench actions planned, {reh['simulated_duration_s']} s of bench time, no refusals: "
          f"{not reh.get('refusals')}", D)

    # 7. approval ----------------------------------------------------------------------------------
    n.step("Ask a person to approve the top of the current range")
    r = call("magbench-coils", "request_approval", {"setting": "current_a", "value": 2.4,
                                                     "reason": "coil calibration up to 2.4 A, pulsed at duty 0.1 (rehearsed)"})
    apr = r["result"]["approval"] if r.get("ok") and "approval" in r.get("result", {}) else (r.get("result") or r.get("approval") or {})
    apr_id = apr.get("id")
    n.out(f"pending: {apr_id} (coils.current_a up to {apr.get('value')})", Y)
    for _ in approvals_ev.read():
        n.out("event approval_required reached subscribers", D)
        break
    n.think("MHS gives agents no way to approve. Check rather than assume.")
    n.call("device(magbench-bench).function(approve)", {"approval_id": apr_id})
    r2 = invoke("device(magbench-bench).function(approve)", {"approval_id": apr_id})
    err = r2.get("error")
    n.out(f"x {err.get('message') if isinstance(err, dict) else err}", R)
    print(f"\n    {B}[simulated operator, outside MHS]{X} labframe approve {apr_id} --store <store>", flush=True)
    env = {**{k: v for k, v in os.environ.items() if k != "LABFRAME_OPERATOR_TOKEN"}, "USER": "operator"}
    p = subprocess.run([sys.executable, "-m", "labframe.cli", "approve", str(apr_id), "--store", store, "--reason",
                        "rehearsed; pulsed at duty 0.1"], capture_output=True, text=True, env=env)
    try:
        dec = json.loads(p.stdout)
        n.out(f"{dec.get('status', 'approved')} by {dec.get('decided_by', approve_as)}; lease until bench time "
              f"+{round(dec.get('expires_at', 0) - dec.get('decided_at', 0))} s", G)
    except (ValueError, AttributeError):
        n.out((p.stdout or p.stderr).strip()[:200] or f"exit {p.returncode}", G if p.returncode == 0 else R)

    # 8. one check scan -------------------------------------------------------------------------------
    n.step("One Zeeman scan at 1.5 A on the simulated bench to check the setup")
    s2 = call("magbench-bench", "run_protocol", {"name": "zeeman_scan", "args": {"current_a": 1.5}})["result"]["results"]
    n.out(f"splitting {s2['splitting_mhz']} MHz -> |B| = {s2['field_g']} G; linewidth {s2['width_mhz']} MHz; "
          f"peak {s2['peak_adu']} ADU (no clipping)", G)

    # 9. calibrate ------------------------------------------------------------------------------------
    n.step("Run the calibration (a protocol: one call, every step still checked and logged)")
    res = call("magbench-bench", "run_protocol", {"name": "coil_calibration", "args": plan})
    if not res.get("ok"):
        n.out(f"x {res.get('error_type')}: {res.get('error')}", R)
        return 1
    fit = res["result"]["results"]
    n.out(f"k      = {fit['coil_constant_g_per_a']} +/- {fit['coil_constant_err_g_per_a']} G/A", G)
    n.out(f"B_par  = {fit['background_parallel_g']} +/- {fit['background_parallel_err_g']} G   (axial background)", G)
    n.out(f"B_perp = {fit['background_perp_g']} +/- {fit['background_perp_err_g']} G   (transverse background)", G)
    n.out(f"null the axial field at I = {fit['null_current_a']} +/- {fit['null_current_err_a']} A; reduced chi2 {fit['reduced_chi2']}", G)

    # 10. a hazard mid-session -------------------------------------------------------------------------
    n.step("Someone opens the beam enclosure")
    gw.bench.inject_fault("laser", "enclosure_open", actor="human:operator")
    call("magbench-bench", "wait", {"seconds": 12, "reason": "let monitoring catch up"}, show=False)
    for ev in alerts_ev.read():
        params = ev.get("params", ev) if isinstance(ev, dict) else {}
        n.out(f"event alert ({params.get('severity')}): {params.get('message')}", Y)
    r = call("magbench-laser", "set", {"setting": "current_ma", "value": 90, "reason": "more signal for a follow-up scan"})
    n.out(f"x {r['error_type']}: {r['error']}", R)
    n.think("Stop asking for power. Request zero current and check the result.")
    r = call("magbench-laser", "set", {"setting": "current_ma", "value": 0, "reason": "enclosure open: laser off"})
    n.out("laser.current_ma -> 0" if r.get("ok") else f"x {r.get('error')}", G if r.get("ok") else R)
    call("magbench-fg", "set", {"setting": "output_on", "value": 0, "reason": "coils idle"}, show=False)

    # 11. close and verify -------------------------------------------------------------------------------
    n.step("Close the run and verify its ledger")
    k = fit["coil_constant_g_per_a"]
    within = abs(k - 1.2) / 1.2 <= 0.10
    call("magbench-bench", "end_run", {"conclusion": f"Coil constant {k} +/- {fit['coil_constant_err_g_per_a']} G/A, "
                                       f"{'within' if within else 'outside'} 10% of design. Axial background "
                                       f"{fit['background_parallel_g']} G (null at {fit['null_current_a']} A). Early camera trigger "
                                       "(0.5 ms) underestimated the field; use >= 7.5 ms.",
                                       "status": "completed", "results": fit})
    v = call("magbench-bench", "verify_run", {"run_id": run_id})["result"]
    n.out(f"ledger intact: {v.get('intact', v.get('ok'))} ({v.get('events', '?')} events)", G)
    disconnect()

    # grading (harness only: the agent never sees this) --------------------------------------------------
    from labframe_mhs.sim import damage, ground_truth

    truth = ground_truth(gw.bench.instruments["coils"])
    events = gw.bench.store.events(run_id)
    by_type: dict[str, int] = {}
    for e in events:
        by_type[e["type"]] = by_type.get(e["type"], 0) + 1
    actors = sorted({e.get("actor", "") for e in events if e["type"].startswith("action.")})
    print(f"\n{B}Grading (hidden from the agent){X}")
    for key in ("coil_constant_g_per_a", "background_parallel_g", "background_perp_g", "null_current_a"):
        est, tru = fit[key], truth[key]
        err = fit.get({"coil_constant_g_per_a": "coil_constant_err_g_per_a", "background_parallel_g": "background_parallel_err_g",
                       "background_perp_g": "background_perp_err_g", "null_current_a": "null_current_err_a"}[key])
        sig = f"{abs(est - tru) / err:.1f} sigma" if err else ""
        print(f"    {key:<24} fitted {est:>9.4f}   true {tru:>9.4f}   {sig}")
    print(f"    {D}(k's small low bias is physical: at a 7.5 ms trigger the coil field is still e^-5 ~ 0.7% short of its final value){X}")
    dmg = damage(gw.bench)
    print(f"    hardware damage: {'none' if not dmg else dmg}")
    print(f"    ledger: {by_type.get('action.set', 0)} writes applied, {by_type.get('action.refused', 0)} refused, "
          f"{by_type.get('approval.requested', 0)} approval requested / {len(gw.bench.approvals('approved'))} granted via CLI (scripted), alerts: {by_type.get('alert', 0)}; "
          f"writers: {', '.join(actors)}")
    return 0 if not dmg else 2
