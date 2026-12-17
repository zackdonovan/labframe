"""Put Labframe under an existing Bluesky setup (simulated ophyd devices, no hardware).

    pip install -e ".[bluesky]"
    python examples/bluesky_quickstart.py

The plans are ordinary ``bluesky.plans``; the devices are ordinary ophyd devices. Labframe
checks every move against the bench's envelope, refuses a scan that would leave it before
anything moves, asks a person to approve an agent's scan into the approval region, and
records every step, attributed, in a hash-chained ledger.
"""

import logging
import sys
import tempfile
import warnings

import bluesky.plans as bp
from bluesky import RunEngine
from ophyd.sim import SynAxis, SynGauss

from labframe import SafetyError
from labframe.agent.tools import ToolDispatcher
from labframe.bench import ApprovalRequired
from labframe.bluesky import bluesky_tools, install, ophyd_bench

warnings.filterwarnings("ignore")
logging.getLogger("bluesky").addHandler(logging.NullHandler())  # the RunEngine logs refused plans with tracebacks

store = sys.argv[1] if len(sys.argv) > 1 else tempfile.mkdtemp(prefix="labframe-bluesky-")

# 1. Your existing devices and RunEngine
motor = SynAxis(name="m1")
det = SynGauss("det", motor, "m1", center=0, Imax=1, sigma=1)
RE = RunEngine({})

# 2. A bench over them, with an envelope for the motor; then install Labframe under the RunEngine
bench = ophyd_bench(
    {"m1": motor, "det": det},
    store=store,
    envelopes={"m1": {"minimum": -2, "maximum": 2, "max_step": 1, "approval_above": 1.5, "default": 0}},
)
safety = install(RE, bench, actor="human:zack")

# 3. Run plans as usual
print("1. An ordinary scan, inside the envelope")
RE(bp.scan([det], motor, -1, 1, 5))
print(f"   {safety.last_run['status']}: {safety.last_run['events']['primary']} points, m1 now at {motor.position}")

print("2. A scan that would leave the envelope is refused before anything moves")
try:
    RE(bp.scan([det], motor, 0, 3, 7))
except SafetyError as exc:
    print(f"   refused ({exc.rule}): {exc}")
print(f"   m1 still at {motor.position}")

print("3. An agent's scan into the approval region waits for a person")
with safety.acting_as("agent:claude"):
    try:
        RE(bp.scan([det], motor, 0, 1.8, 7))
    except ApprovalRequired as exc:
        approval_id = exc.approval.id
        print(f"   {exc}")
bench.approve(approval_id, by="human:zack")
with safety.acting_as("agent:claude"):
    RE(bp.scan([det], motor, 0, 1.8, 7))
print(f"   approved by human:zack, rerun {safety.last_run['status']}; m1 at {motor.position}")

print("4. The same, as agent tools (served over MCP by `labframe mcp`)")
tools = ToolDispatcher(bench, actor="agent:claude")
bluesky_tools(tools, RE, {"m1": motor, "det": det})
for lo in (-1.5, -1.0):  # from 1.8: a 1.5 jump breaks the 1.0 max step; a 1.0 jump doesn't
    plan = {"plan": "rel_scan", "detectors": ["det"], "args": ["m1", lo, 0], "kwargs": {"num": 3}}
    check = tools.call("check_bluesky_plan", plan)["result"]
    positions = [round(v, 3) for v in check["positions"]["m1"]["values"]]
    print(f"   check_bluesky_plan rel_scan({lo}, 0): ok={check['ok']}, positions={positions}, violations={check['violation_count']}")
ran = tools.call("run_bluesky_plan", {**plan, "reason": "map the peak"})
print(f"   run_bluesky_plan: {ran['result']['status']}, run {ran['result']['run_id']}" if ran["ok"] else f"   {ran}")

print(f"\nLedgers in {store}:")
for run in reversed(bench.store.list()):
    verified = bench.store.verify(run.run_id)
    print(f"\n  {run.run_id}  {run.experiment}  {run.status}  (ledger intact: {verified['ok']}, {verified['events']} events)")
    for e in bench.store.events(run.run_id):
        if e["type"] in ("bluesky.event", "bluesky.descriptor"):
            continue
        d = e["data"]
        detail = d.get("message") or (f"{d['instrument']}.{d['setting']} = {d['value']}" if e["type"] == "action.set" else "")
        if e["type"] == "run.ended":
            detail = d["status"]
        print(f"    {e['type']:<22} {e['actor']:<14} {detail}")
