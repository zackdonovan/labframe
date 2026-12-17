"""Put Labframe under a Bluesky setup built on ophyd-async (simulated devices, no hardware).

    pip install -e ".[bluesky]"
    python examples/bluesky_async_quickstart.py

The devices are ordinary ``ophyd_async.sim`` devices connected with ``init_devices()`` in
the RunEngine's event loop; the plans are ordinary ``bluesky.plans``. Labframe checks every
move against the bench's envelope (intersected with the motor's own soft limits), refuses
a scan that would leave it before anything moves, asks a person to approve an agent's scan
into the approval region, drives the devices to their defaults on an emergency stop, and
records every step, attributed, in a hash-chained ledger.
"""

import asyncio
import logging
import sys
import tempfile
import threading
import warnings

import bluesky.plans as bp
from bluesky import RunEngine
from bluesky.utils import RunEngineInterrupted
from ophyd_async.core import init_devices, soft_signal_rw
from ophyd_async.sim import PatternGenerator, SimMotor, SimPointDetector

from labframe import SafetyError
from labframe.bench import ApprovalRequired
from labframe.bluesky import install, ophyd_bench

warnings.filterwarnings("ignore")
logging.getLogger("bluesky").addHandler(logging.NullHandler())  # the RunEngine logs refused plans with tracebacks

store = sys.argv[1] if len(sys.argv) > 1 else tempfile.mkdtemp(prefix="labframe-bluesky-async-")


class LimitedMotor(SimMotor):
    """A simulated motor with EPICS-style soft limits, like ophyd_async.epics.motor.Motor."""

    def __init__(self, name: str = "", low: float = -3.0, high: float = 1.9, **kwargs):
        self.low_limit_travel = soft_signal_rw(float, low)
        self.high_limit_travel = soft_signal_rw(float, high)
        super().__init__(name=name, **kwargs)


# 1. Your RunEngine first: ophyd-async devices live in its event loop. Then connect the devices there.
RE = RunEngine({})
with init_devices():
    m1 = LimitedMotor(name="m1", instant=False)
    det = SimPointDetector(PatternGenerator(), num_channels=1, name="det")


def in_loop(fn):
    """Await an ophyd-async call in the RunEngine's loop from this thread (for printing and setup)."""

    async def run():
        return await fn()

    return asyncio.run_coroutine_threadsafe(run(), RE.loop).result(10)


in_loop(lambda: det.acquire_time.set(0.01))
in_loop(lambda: m1.velocity.set(10.0))
in_loop(lambda: m1.acceleration_time.set(0.01))


def where() -> float:
    return round(in_loop(m1.locate)["readback"], 3)


# 2. A bench over them (envelope maximum 2, but the motor's own high limit is 1.9: the tighter one wins)
bench = ophyd_bench(
    {"m1": m1, "det": det},
    store=store,
    envelopes={"m1": {"minimum": -2, "maximum": 2, "max_step": 1, "approval_above": 1.5, "default": 0}},
)
env = bench.instrument("m1").setting("position")
print(f"m1 envelope: {env.minimum} .. {env.maximum} {env.unit} (config said -2 .. 2; the motor's soft limits are tighter)")
safety = install(RE, bench, actor="human:zack")

# 3. Run plans as usual
print("1. An ordinary scan, inside the envelope")
RE(bp.scan([det], m1, -1, 1, 5))
print(f"   {safety.last_run['status']}: {safety.last_run['events']['primary']} points, m1 now at {where()}")

print("2. A scan past the motor's soft limit is refused before anything moves")
try:
    RE(bp.scan([det], m1, 0, 1.95, 5))
except SafetyError as exc:
    print(f"   refused ({exc.rule}): {exc}")
print(f"   m1 still at {where()}")

print("3. An agent's scan into the approval region waits for a person")
with safety.acting_as("agent:claude"):
    try:
        RE(bp.scan([det], m1, 0, 1.8, 7))
    except ApprovalRequired as exc:
        approval_id = exc.approval.id
        print(f"   {exc}")
bench.approve(approval_id, by="human:zack")
with safety.acting_as("agent:claude"):
    RE(bp.scan([det], m1, 0, 1.8, 7))
print(f"   approved by human:zack, rerun {safety.last_run['status']}; m1 at {where()}")

print("4. An emergency stop mid-scan aborts the plan and drives m1 to its default")


def on_event(name, doc):
    if name == "event" and doc["seq_num"] == 4:
        threading.Thread(target=bench.emergency_stop, kwargs={"actor": "human:pi", "reason": "smell of smoke"}).start()


token = RE.subscribe(on_event)
try:
    RE(bp.scan([det], m1, 1.0, -1.0, 30))
except (RunEngineInterrupted, SafetyError) as exc:
    print(f"   plan stopped: {type(exc).__name__}")
RE.unsubscribe(token)
for _ in range(100):
    if where() == 0.0:
        break
    threading.Event().wait(0.05)
print(f"   {safety.last_run['status']}; m1 at {where()}; the bench refuses moves until a person resets it")
bench.reset(by="human:pi")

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
        elif e["type"] == "action.safe_state":
            detail = f"{d['reason']}: {d['applied']}"
        print(f"    {e['type']:<22} {e['actor']:<14} {detail}")
