"""A scripted reference agent.

It works only through :class:`~labframe.agent.tools.ToolDispatcher`, exactly the
tool calls an LLM would make over MCP, so the demo exercises the real agent
surface end to end with no model and no API key. It shows the behaviours
Labframe is built to make safe and auditable:

1. Learn the bench and its safety envelopes.
2. Open a run with a hypothesis.
3. Rehearse the plan on the simulated twin, see that part of it would need a
   person's approval, and revise the plan to stay inside the envelope.
4. Have an out-of-envelope request refused by the bench.
5. Run the measurement, end the run with a conclusion.
6. Reproduce the run and check the results agree.
7. Watch a stability check, catch an injected drift fault from a live alert,
   and flag the run instead of trusting bad data.
8. Verify every ledger.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

from labframe.agent.tools import ToolDispatcher


class Transcript:
    def __init__(self, emit: Callable[[str], None] = print, verbose: bool = True):
        self.emit = emit
        self.verbose = verbose

    def say(self, text: str) -> None:
        self.emit(f"\n  {text}")

    def call(self, name: str, args: dict[str, Any]) -> None:
        if self.verbose:
            shown = ", ".join(f"{k}={json.dumps(v)}" for k, v in args.items())
            if len(shown) > 110:
                shown = shown[:107] + "..."
            self.emit(f"    -> {name}({shown})")

    def result(self, text: str) -> None:
        if self.verbose:
            self.emit(f"       {text}")


class ScriptedAgent:
    def __init__(self, dispatcher: ToolDispatcher, transcript: Transcript | None = None, name: str = "agent:scripted"):
        self.d = dispatcher
        self.t = transcript or Transcript()
        self.name = name
        self.runs: list[str] = []

    def tool(self, _tool: str, **args: Any) -> dict[str, Any]:
        name = _tool
        self.t.call(name, args)
        out = self.d.call(name, args, actor=self.name)
        if not out["ok"]:
            self.t.result(f"x {out['error_type']}: {out['error']}")
        return out

    # --- the study -----------------------------------------------------------------
    def run_study(self, with_fault: bool = True) -> dict[str, Any]:
        t = self.t
        t.say("1. Learn the bench")
        inst = self.tool("list_instruments")["result"]["instruments"]
        t.result(", ".join(f"{i['name']} ({i['model']}{', simulated' if i['simulated'] else ''})" for i in inst))
        for name in ("smu", "stage"):
            desc = self.tool("describe_instrument", name=name)["result"]
            for s in desc["settings"]:
                env = f"{s.get('minimum')}..{s.get('maximum')} {s.get('unit', '')}"
                if "max_step" in s:
                    env += f", max step {s['max_step']}"
                if "approval_above" in s:
                    env += f", approval above {s['approval_above']}"
                t.result(f"{name}.{s['name']}: {env}")

        t.say("2. Open a run with a hypothesis")
        run = self.tool(
            "start_run",
            experiment="diode_temperature_coefficient",
            hypothesis="The diode's forward voltage at 1 mA falls by about 2 mV per kelvin, as for silicon.",
            params={"temperatures_c": [15, 25, 35, 45]},
        )["result"]
        main_run = run["run_id"]
        self.runs.append(main_run)
        t.result(f"run {main_run}")

        t.say("3. Rehearse the plan on the simulated twin first")
        plan = {"temperatures_c": [15, 25, 35, 45], "stop_v": 0.95, "steps": 39}
        reh = self.tool("rehearse_protocol", name="temperature_series", args=plan)["result"]
        needs = reh["needs_approval"]
        t.result(
            f"would succeed: {reh['would_succeed']}; {reh['actions']} actions over {reh['simulated_duration_s']:.0f} s of bench time; "
            f"{sum(n['steps'] for n in needs)} steps would need approval (up to {max((n['max_value'] for n in needs), default=0):.2f} V)"
        )
        if needs:
            plan["stop_v"] = 0.8
            plan["steps"] = 33
            t.result("revising: the fit only needs 1 uA-1 mA, so stop at 0.80 V and stay under the approval threshold")
            reh = self.tool("rehearse_protocol", name="temperature_series", args=plan)["result"]
            pred = reh["predicted_results"]
            t.result(f"revised plan: {len(reh['needs_approval'])} approvals needed; predicted dV/dT {pred.get('dv_dt_mv_per_k')} mV/K")

        t.say("4. The bench enforces its envelope, whatever the agent asks")
        self.tool("set_instrument", name="smu", setting="voltage_v", value=1.4, reason="probe reverse-bias behaviour")

        t.say("5. Run it for real")
        res = self.tool("run_protocol", name="temperature_series", args=plan)["result"]["results"]
        t.result(
            f"dV/dT = {res['dv_dt_mv_per_k']} mV/K, ideality n = {res['mean_ideality_n']}, V(1 mA, 25 C) = {res['v_at_1ma_25c']} V"
        )
        verdict = "supported" if -2.6 <= res["dv_dt_mv_per_k"] <= -1.4 else "not supported"
        ended = self.tool(
            "end_run",
            conclusion=f"Hypothesis {verdict}: measured {res['dv_dt_mv_per_k']} mV/K across 15-45 C "
            f"(ideality {res['mean_ideality_n']}).",
        )["result"]
        t.result(f"run {ended['status']}")

        t.say("6. Reproduce it")
        rr = self.tool("rerun", run_id=main_run)["result"]
        self.runs.append(rr["rerun"])
        dv = rr["comparison"]["results"].get("dv_dt_mv_per_k", {})
        t.result(
            f"rerun {rr['rerun']}: reproduced = {rr['reproduced']} "
            f"(dV/dT {dv.get('a', res['dv_dt_mv_per_k'])} -> {dv.get('b', res['dv_dt_mv_per_k'])} mV/K, tolerance 2%)"
        )

        stability: dict[str, Any] = {}
        if with_fault:
            stability = self._stability_check()

        t.say("8. Verify every ledger")
        for rid in self.runs:
            v = self.tool("verify_run", run_id=rid)["result"]
            t.result(f"{rid}: {'intact' if v['ok'] else 'BROKEN'} ({v['events']} events)")

        return {"runs": self.runs, "main_run": main_run, "results": res, "rerun": rr, "stability": stability}

    def _stability_check(self) -> dict[str, Any]:
        t = self.t
        t.say("7. Stability check at 30 C (a drift fault is injected into the stage controller)")
        run = self.tool(
            "start_run",
            experiment="stage_stability",
            hypothesis="The stage holds 30 C within 0.3 C for 3 minutes.",
        )["result"]
        self.runs.append(run["run_id"])
        self.tool("run_protocol", name="settle_temperature", args={"setpoint_c": 30})
        # The fault is injected by the simulation operator, not the agent.
        self.d.bench.inject_fault("stage", "drift", actor="human:operator", rate_c_per_s=0.01)
        alert = None
        for i in range(36):
            self.d.call("wait", {"seconds": 5, "reason": "monitor"}, actor=self.name)
            reading = self.d.call("read_instrument", {"name": "stage"}, actor=self.name)["result"]
            alerts = self.d.call("get_alerts", {}, actor=self.name)["result"]["alerts"]
            if alerts:
                alert = alerts[-1]
                t.result(f"t+{(i + 1) * 5}s  stage {reading['temperature_c']:.2f} C  ALERT: {alert['message']}")
                break
            if i % 4 == 0:
                t.result(f"t+{(i + 1) * 5}s  stage {reading['temperature_c']:.2f} C, error {reading['error_c']:+.3f} C")
        if alert:
            self.tool("annotate_run", text=f"Analyzer alert during hold: {alert['message']}. Data after this point is suspect.")
            ended = self.tool(
                "end_run",
                status="flagged",
                conclusion="Hypothesis rejected: the stage drifted out of tolerance during the hold. "
                "Check the TEC controller before trusting temperature-dependent data from this bench.",
            )["result"]
        else:
            ended = self.tool("end_run", conclusion="Stage held 30 C within tolerance.")["result"]
        t.result(f"run {ended['status']}")
        return {"run_id": run["run_id"], "alert": alert, "status": ended["status"]}
