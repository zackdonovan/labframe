"""Labframe under Bluesky with ophyd-async devices: the RunEngine's loop, guarded async moves, approvals, e-stop, faults."""

import asyncio
import faulthandler
import threading
import time
import warnings

import pytest

pytest.importorskip("bluesky")
pytest.importorskip("ophyd_async")

import bluesky.plan_stubs as bps  # noqa: E402
import bluesky.plans as bp  # noqa: E402
from bluesky import RunEngine  # noqa: E402
from bluesky.utils import FailedStatus, RunEngineInterrupted  # noqa: E402
from ophyd_async.core import init_devices, soft_signal_rw  # noqa: E402
from ophyd_async.sim import PatternGenerator, SimMotor, SimPointDetector  # noqa: E402

from labframe.bench import ApprovalRequired, Bench  # noqa: E402
from labframe.bluesky import GuardedDevice, OphydInstrument, check_plan, guard, install, ophyd_bench  # noqa: E402
from labframe.instruments import SafetyError  # noqa: E402

warnings.filterwarnings("ignore", category=DeprecationWarning)

ENVELOPE = {"minimum": -2.0, "maximum": 2.0, "max_step": 1.0, "approval_above": 1.5, "default": 0.0}


@pytest.fixture(autouse=True)
def no_hangs():
    faulthandler.dump_traceback_later(60, exit=True)
    yield
    faulthandler.cancel_dump_traceback_later()


def in_loop(RE, fn, timeout=10):
    """Await ``fn()`` in the RunEngine's loop (ophyd-async calls must start there) from this thread."""

    async def run():
        return await fn()

    return asyncio.run_coroutine_threadsafe(run(), RE.loop).result(timeout)


def position(RE, motor):
    return in_loop(RE, lambda: motor.locate())["readback"]


def events(bench, run_id, prefix=None):
    return bench.store.events(run_id, prefix)


def wait_for(cond, timeout=5.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if cond():
            return True
        time.sleep(0.01)
    return cond()


def stop_doc(docs):
    stops = [d for n, d in docs if n == "stop"]
    return stops[-1] if stops else None


class LimitedMotor(SimMotor):
    """A SimMotor with EPICS-motor-style soft limits (ophyd_async.epics.motor.Motor has the same signals)."""

    def __init__(self, name="", low=-0.5, high=0.75, **kwargs):
        self.low_limit_travel = soft_signal_rw(float, low)
        self.high_limit_travel = soft_signal_rw(float, high)
        super().__init__(name=name, **kwargs)


def make_devices(RE, instant=True):
    """The RunEngine first, then devices connected in its loop (init_devices uses the bluesky loop)."""
    with init_devices():
        motor = SimMotor(name="am1", instant=instant)
        det = SimPointDetector(PatternGenerator(), num_channels=1, name="adet")
    in_loop(RE, lambda: det.acquire_time.set(0.005))
    if not instant:
        in_loop(RE, lambda: motor.velocity.set(20.0))
    return motor, det


@pytest.fixture
def rig(tmp_path):
    RE = RunEngine({})
    motor, det = make_devices(RE)
    bench = ophyd_bench({"am1": motor, "adet": det}, store=tmp_path / "store", envelopes={"am1": dict(ENVELOPE)})
    docs = []
    RE.subscribe(lambda name, doc: docs.append((name, doc)))
    safety = install(RE, bench, actor="human:zack", poll_s=0.02)
    yield {"motor": motor, "det": det, "bench": bench, "RE": RE, "safety": safety, "docs": docs}
    safety.uninstall()
    bench.close()


# --- the instrument ----------------------------------------------------------------------


def test_async_devices_become_instruments(rig):
    bench, RE = rig["bench"], rig["RE"]
    m, d = bench.instrument("am1"), bench.instrument("adet")
    assert isinstance(m, OphydInstrument) and m.is_async and m.loop is RE.loop
    assert m.kind == "positioner" and m.simulated and d.kind == "detector"
    assert [c.name for c in m.channels()] == ["am1"] and m.channels()[0].unit == "mm"
    assert [c.name for c in d.channels()] == ["adet-channel-1-value"]
    assert m.setting("position").unit == "mm" and m.setting("position").maximum == 2.0
    # The bench drives async devices from this (non-loop) thread through the RunEngine's loop.
    bench.set("am1", "position", 0.5, actor="human:zack")
    assert position(RE, rig["motor"]) == pytest.approx(0.5)
    assert bench.instrument("am1").current_settings()["position"] == pytest.approx(0.5)
    assert bench.read("am1")["am1"] == pytest.approx(0.5)
    assert "adet-channel-1-value" in bench.read("adet")
    with pytest.raises(SafetyError):
        bench.set("am1", "position", 2.5)


def test_a_signal_is_a_value_setting(tmp_path):
    RE = RunEngine({})
    with init_devices():
        volts = soft_signal_rw(float, 1.0, units="V")
    volts.set_name("volts")
    bench = ophyd_bench({"volts": volts}, store=tmp_path, envelopes={"volts": {"minimum": 0, "maximum": 5, "default": 0}})
    safety = install(RE, bench, actor="human:zack", poll_s=None)
    try:
        inst = bench.instrument("volts")
        assert inst.kind == "signal" and inst.setting("value").unit == "V"
        RE(bps.mv(volts, 3.0))
        assert in_loop(RE, lambda: volts.get_value()) == 3.0
        with pytest.raises(SafetyError):
            RE(bps.mv(volts, 6.0))
        assert in_loop(RE, lambda: volts.get_value()) == 3.0
    finally:
        safety.uninstall()


# --- end to end -----------------------------------------------------------------------------


def test_in_envelope_scan_is_applied_and_audited(rig):
    bench, RE, motor, det = rig["bench"], rig["RE"], rig["motor"], rig["det"]
    RE(bp.scan([det], motor, -1, 1, 5))
    last = rig["safety"].last_run
    assert last["status"] == "completed" and last["events"] == {"primary": 5}
    sets = events(bench, last["run_id"], "action.set")
    assert [e["data"]["value"] for e in sets] == [-1.0, -0.5, 0.0, 0.5, 1.0]
    assert {e["actor"] for e in sets} == {"human:zack"}
    assert [e["data"]["previous"] for e in sets][1:] == pytest.approx([-1.0, -0.5, 0.0, 0.5])  # live readbacks, refreshed per step
    assert len(events(bench, last["run_id"], "bluesky.event")) == 5
    assert bench.store.verify(last["run_id"])["ok"]
    assert position(RE, motor) == pytest.approx(1.0)
    assert stop_doc(rig["docs"])["exit_status"] == "success"
    start = next(d for n, d in rig["docs"] if n == "start")
    assert start["labframe_run_id"] == last["run_id"]


def test_guarded_async_device_in_a_plan_and_from_a_script(rig):
    bench, RE, motor, det = rig["bench"], rig["RE"], rig["motor"], rig["det"]
    gm = guard(motor, bench, actor="agent:claude")
    assert isinstance(gm, GuardedDevice) and gm.name == "am1"
    with pytest.raises(AttributeError):
        gm.kickoff  # noqa: B018  (SimMotor is flyable; not through the guard)
    RE(bp.rel_scan([det], gm, -0.5, 0.5, 3))
    values = [e["data"]["value"] for e in events(bench, rig["safety"].last_run["run_id"], "action.set")]
    assert values == [-0.5, 0.0, 0.5, 0.0]
    gm.move(0.8)  # outside a plan: waits for the move through the RunEngine's loop
    assert position(RE, motor) == pytest.approx(0.8)
    with pytest.raises(SafetyError):
        gm.move(-0.9)  # a 1.7 step
    assert position(RE, motor) == pytest.approx(0.8)
    with pytest.raises(SafetyError):
        gm.check_value(3)


def test_out_of_envelope_scan_is_refused_before_motion(rig):
    bench, RE, motor, det = rig["bench"], rig["RE"], rig["motor"], rig["det"]
    with pytest.raises(SafetyError) as err:
        RE(bp.scan([det], motor, 0, 3, 7))
    assert err.value.rule == "maximum" and "before any motion" in str(err.value)
    assert position(RE, motor) == 0.0
    last = rig["safety"].last_run
    assert last["status"] == "failed" and stop_doc(rig["docs"])["exit_status"] == "fail"
    refused = events(bench, last["run_id"], "action.refused")
    assert len(refused) == 1 and refused[0]["data"]["value"] == 2.5 and refused[0]["actor"] == "human:zack"
    assert events(bench, last["run_id"], "action.set") == []

    in_loop(RE, lambda: motor.set(1.0))  # moved behind Labframe's back: the dry run starts from the live readback
    with pytest.raises(SafetyError) as err:
        RE(bp.scan([det], motor, -0.5, 0.5, 3))  # 1.0 -> -0.5 is over the max step
    assert err.value.rule == "max_step" and position(RE, motor) == pytest.approx(1.0)


def test_check_plan_from_a_script_reads_async_devices(rig):
    bench, motor, det, RE = rig["bench"], rig["motor"], rig["det"], rig["RE"]
    report = check_plan(bench, bp.scan([det], motor, -1, 3, 5), actor="agent:claude")
    assert report["complete"] and report["points"] == 5 and not report["ok"]
    assert report["violations"][0]["rule"] == "maximum"
    in_loop(RE, lambda: motor.set(0.5))
    rel = check_plan(bench, bp.rel_scan([det], motor, -0.5, 0.5, 3))
    assert rel["positions"]["am1"]["values"] == [0.0, 0.5, 1.0, 0.5]


def test_device_limits_are_intersected_and_reread(tmp_path):
    RE = RunEngine({})
    with init_devices():
        lim = LimitedMotor(name="lim")
        det = SimPointDetector(PatternGenerator(), num_channels=1, name="ldet")
    in_loop(RE, lambda: det.acquire_time.set(0.005))
    bench = ophyd_bench({"lim": lim, "ldet": det}, store=tmp_path, envelopes={"lim": {"minimum": -5, "maximum": 5, "default": 0}})
    inst = bench.instrument("lim")
    env = inst.setting("position")
    assert (env.minimum, env.maximum) == (-0.5, 0.75)
    inst.set_envelope_overrides({"position": {"maximum": 100}})  # config can't loosen the device
    assert inst.setting("position").maximum == 0.75
    in_loop(RE, lambda: lim.high_limit_travel.set(0.5))  # limits are re-read live
    assert inst.setting("position").maximum == 0.5
    safety = install(RE, bench, actor="human:zack", poll_s=None)
    try:
        with pytest.raises(SafetyError) as err:
            RE(bp.scan([det], lim, 0, 0.6, 3))
        assert err.value.rule == "maximum" and position(RE, lim) == 0.0
        in_loop(RE, lambda: lim.high_limit_travel.set(0.75))  # widened behind our back: the plan's refresh sees it
        RE(bp.scan([det], lim, 0, 0.6, 3))
        assert position(RE, lim) == pytest.approx(0.6)
    finally:
        safety.uninstall()


# --- approvals -------------------------------------------------------------------------------


def test_agent_scan_needs_approval_then_reruns(rig):
    bench, RE, motor, det, safety = rig["bench"], rig["RE"], rig["motor"], rig["det"], rig["safety"]
    with safety.acting_as("agent:claude"):
        with pytest.raises(ApprovalRequired) as err:
            RE(bp.scan([det], motor, 0, 1.8, 7))
    approval = err.value.approval
    assert approval.value == pytest.approx(1.8) and approval.actor == "agent:claude"
    assert position(RE, motor) == 0.0 and safety.last_run["status"] == "failed"
    with pytest.raises(PermissionError):
        bench.approve(approval.id, by="agent:claude")
    bench.approve(approval.id, by="human:zack")
    with safety.acting_as("agent:claude"):
        RE(bp.scan([det], motor, 0, 1.8, 7))
    assert safety.last_run["status"] == "completed"
    sets = events(bench, safety.last_run["run_id"], "action.set")
    assert len(sets) == 7 and {e["actor"] for e in sets} == {"agent:claude"}
    assert position(RE, motor) == pytest.approx(1.8)


# --- emergency stop -------------------------------------------------------------------------


def test_emergency_stop_mid_scan_halts_and_drives_async_devices_to_defaults(tmp_path):
    RE = RunEngine({})
    motor, det = make_devices(RE, instant=False)
    bench = ophyd_bench({"am1": motor, "adet": det}, store=tmp_path, envelopes={"am1": dict(ENVELOPE)})
    safety = install(RE, bench, actor="human:zack", poll_s=None)
    docs = []

    def on_doc(name, doc):
        docs.append((name, doc))
        if name == "event" and doc["seq_num"] == 3 and len(bench.store.list()) == 1:
            threading.Thread(target=bench.emergency_stop, kwargs={"actor": "human:pi", "reason": "smoke"}).start()

    RE.subscribe(on_doc)
    try:
        with pytest.raises((RunEngineInterrupted, SafetyError)):
            RE(bp.scan([det], motor, 0.5, 1.4, 40))
        assert wait_for(lambda: position(RE, motor) == pytest.approx(0.0))  # driven to its default through the async device
        n_events = sum(1 for n, _ in docs if n == "event")
        assert 3 <= n_events < 40
        last = safety.last_run
        assert last["status"] in ("aborted", "failed") and stop_doc(docs)["exit_status"] in ("abort", "fail")
        types = [e["type"] for e in events(bench, last["run_id"])]
        assert "bench.emergency_stop" in types and "action.safe_state" in types
        assert bench.store.verify(last["run_id"])["ok"]
        with pytest.raises(SafetyError) as err:
            RE(bp.scan([det], motor, 0, 1, 3))
        assert err.value.rule == "emergency_stop"
        bench.reset(by="human:pi")
        RE(bp.scan([det], motor, 0, 1, 3))
        assert position(RE, motor) == pytest.approx(1.0)
    finally:
        safety.uninstall()


def test_emergency_stop_from_another_process_drives_async_devices_to_defaults(tmp_path):
    RE = RunEngine({})
    motor, det = make_devices(RE, instant=False)
    bench = ophyd_bench({"am1": motor, "adet": det}, store=tmp_path, envelopes={"am1": dict(ENVELOPE)})
    other = Bench({}, tmp_path)  # e.g. `labframe serve` on the same store
    safety = install(RE, bench, actor="human:zack", poll_s=0.01)
    fired = []

    def on_doc(name, doc):
        if name == "event" and doc["seq_num"] == 3 and not fired:
            fired.append(1)
            threading.Thread(target=other.emergency_stop, kwargs={"actor": "human:pi", "reason": "remote"}).start()

    RE.subscribe(on_doc)
    try:
        with pytest.raises((RunEngineInterrupted, SafetyError)):
            RE(bp.scan([det], motor, 0.5, 1.4, 60))
        assert wait_for(lambda: position(RE, motor) == pytest.approx(0.0))
        safe = events(bench, safety.last_run["run_id"], "action.safe_state")
        assert len(safe) == 1 and "another process" in safe[0]["data"]["reason"]
        entry, = safe[0]["data"]["applied"]
        assert {k: v for k, v in entry.items() if k != "error"} == {"instrument": "am1", "setting": "position", "value": 0}
        if events(bench, safety.last_run["run_id"], "bluesky.move_unconfirmed"):
            assert "unconfirmed" in entry["error"]
        else:
            assert "error" not in entry
    finally:
        safety.uninstall()


# --- mixed classic + async ------------------------------------------------------------------


def test_mixed_plan_with_classic_ophyd_and_ophyd_async(tmp_path):
    pytest.importorskip("ophyd")
    from ophyd.sim import SynAxis, SynGauss

    RE = RunEngine({})
    amotor, adet = make_devices(RE)
    cmotor = SynAxis(name="cm1")
    cdet = SynGauss("cdet", cmotor, "cm1", center=0, Imax=1)
    bench = ophyd_bench(
        {"am1": amotor, "adet": adet, "cm1": cmotor, "cdet": cdet},
        store=tmp_path,
        envelopes={"am1": dict(ENVELOPE), "cm1": {"minimum": -1, "maximum": 1, "max_step": 0.6, "default": 0}},
    )
    safety = install(RE, bench, actor="human:zack", poll_s=None)
    try:
        RE(bp.scan([adet, cdet], cmotor, -0.5, 0.5, amotor, -1, 1, 3))
        last = safety.last_run
        assert last["status"] == "completed" and last["events"] == {"primary": 3}
        sets = events(bench, last["run_id"], "action.set")
        assert sorted({(e["data"]["instrument"], e["data"]["value"]) for e in sets}) == [
            ("am1", -1.0), ("am1", 0.0), ("am1", 1.0), ("cm1", -0.5), ("cm1", 0.0), ("cm1", 0.5)
        ]
        assert cmotor.position == pytest.approx(0.5) and position(RE, amotor) == pytest.approx(1.0)
        with pytest.raises(SafetyError) as err:  # the classic motor's max step refuses the whole plan
            RE(bp.scan([adet, cdet], cmotor, -1, 1, amotor, -1, 1, 3))
        assert err.value.rule == "max_step"
        assert cmotor.position == pytest.approx(0.5) and position(RE, amotor) == pytest.approx(1.0)
    finally:
        safety.uninstall()


# --- gaps: faults after a move started, refusals outside a run -----------------------------


def test_async_move_failing_after_it_started_is_an_instrument_fault(tmp_path):
    RE = RunEngine({})
    state = {"broken": False}

    async def drive(value):
        await asyncio.sleep(0.01)
        if state["broken"]:
            raise RuntimeError("amplifier tripped")
        return value

    with init_devices():
        stage = soft_signal_rw(float, 0.0, setter=drive)
        other = SimMotor(name="other")
        det = SimPointDetector(PatternGenerator(), num_channels=1, name="fdet")
    stage.set_name("stage")
    in_loop(RE, lambda: det.acquire_time.set(0.005))
    bench = ophyd_bench(
        {"stage": stage, "other": other, "fdet": det},
        store=tmp_path,
        envelopes={"stage": {"minimum": -1, "maximum": 1, "default": 0}, "other": {"minimum": -1, "maximum": 1, "default": 0}},
    )
    safety = install(RE, bench, actor="human:zack", poll_s=None)
    try:
        RE(bps.mv(other, 0.5))
        state["broken"] = True
        with pytest.raises(FailedStatus):
            RE(bp.scan([det], stage, 0.2, 0.4, 3))
        last = safety.last_run
        assert "stage" in bench.faults and last["fault"] and "amplifier tripped" in last["fault"]
        faults = events(bench, last["run_id"], "instrument.fault")
        assert len(faults) == 1 and faults[0]["data"]["instrument"] == "stage"
        safe = events(bench, last["run_id"], "action.safe_state")
        entry, = safe[0]["data"]["applied"]
        assert {k: v for k, v in entry.items() if k != "error"} == {"instrument": "other", "setting": "position", "value": 0}
        if events(bench, safety.last_run["run_id"], "bluesky.move_unconfirmed"):
            assert "unconfirmed" in entry["error"]
        else:
            assert "error" not in entry
        # The safe move may have been started while the RunEngine's loop was finishing (bluesky.move_unconfirmed),
        # and then completes just after RE() returns.
        assert wait_for(lambda: position(RE, other) == pytest.approx(0.0))
        assert bench.store.get(last["run_id"]).alerts >= 1 and last["status"] == "failed"
        with pytest.raises(SafetyError) as err:  # refused until a person reconnects it
            RE(bp.scan([det], stage, 0.2, 0.4, 3))
        assert err.value.rule == "instrument_fault"
    finally:
        safety.uninstall()


def test_classic_status_failing_after_it_started_is_an_instrument_fault(tmp_path):
    pytest.importorskip("ophyd")
    from ophyd.sim import SynAxis, SynGauss
    from ophyd.status import Status

    class Tripping(SynAxis):
        broken = False

        def set(self, value):
            if not self.broken:
                return super().set(value)
            st = Status(obj=self)
            threading.Timer(0.02, st.set_exception, args=(RuntimeError("limit switch hit"),)).start()
            return st

    motor = Tripping(name="tm")
    det = SynGauss("tdet", motor, "tm", center=0, Imax=1)
    bench = ophyd_bench({"tm": motor, "tdet": det}, store=tmp_path, envelopes={"tm": {"minimum": -1, "maximum": 1, "default": 0}})
    RE = RunEngine({})
    safety = install(RE, bench, actor="human:zack", poll_s=None)
    try:
        motor.broken = True
        with pytest.raises(FailedStatus):
            RE(bps.mv(motor, 0.5))
        assert "tm" in bench.faults
        assert len(events(bench, safety.last_run["run_id"], "instrument.fault")) == 1
    finally:
        safety.uninstall()


def test_refusals_outside_a_run_are_kept_in_the_bench_ledger(rig):
    bench, RE, motor = rig["bench"], rig["RE"], rig["motor"]
    assert bench.active_run is None
    with pytest.raises(SafetyError):
        guard(motor, bench, actor="agent:claude").set(5.0)
    with pytest.raises(SafetyError):
        guard(rig["det"], bench, actor="agent:claude").set(1.0)  # nothing settable on a detector
    ledger, _ = bench.state.ledger.read_from(0)
    refused = [e for e in ledger if e["type"] == "bluesky.refused"]
    assert [(e["data"]["rule"], e["actor"]) for e in refused] == [("maximum", "agent:claude"), ("not_settable", "agent:claude")]
    assert refused[0]["data"]["value"] == 5.0 and refused[0]["data"]["instrument"] == "am1"
    assert position(RE, motor) == 0.0


def test_agent_tools_drive_async_devices(rig):
    from labframe.agent.tools import ToolDispatcher
    from labframe.bluesky import bluesky_tools

    bench, RE, motor = rig["bench"], rig["RE"], rig["motor"]
    d = ToolDispatcher(bench, actor="agent:claude")
    bluesky_tools(d, RE, {"am1": motor, "adet": rig["det"]})
    listing = d.call("list_bluesky_plans")["result"]
    am1 = next(x for x in listing["devices"] if x["name"] == "am1")
    assert am1["envelope"]["maximum"] == 2.0 and am1["current"] == 0.0
    refused = d.call("run_bluesky_plan", {"plan": "scan", "detectors": ["adet"], "args": ["am1", -1, 3], "kwargs": {"num": 5}})
    assert refused["error_type"] == "safety_refused" and position(RE, motor) == 0.0
    ok = d.call("run_bluesky_plan", {"plan": "scan", "detectors": ["adet"], "args": ["am1", -1, 1], "kwargs": {"num": 3}})
    assert ok["ok"], ok
    assert ok["result"]["status"] == "completed" and ok["result"]["final_positions"]["am1"] == pytest.approx(1.0)
    assert {e["actor"] for e in events(bench, ok["result"]["run_id"], "action.set")} == {"agent:claude"}


def test_async_device_needs_the_runengine_loop(tmp_path, monkeypatch):
    import bluesky.run_engine

    RE = RunEngine({})
    motor, _ = make_devices(RE)
    monkeypatch.setattr(bluesky.run_engine, "_bluesky_event_loop", None)  # as if no RunEngine existed yet
    with pytest.raises(RuntimeError, match="create the RunEngine first"):
        OphydInstrument("am1", motor)
    assert OphydInstrument("am1", motor, loop=RE.loop).loop is RE.loop


# --- move bounds and arrival checks ---------------------------------------------------------


def test_async_guarded_move_that_takes_too_long_is_stopped_failed_and_faulted(tmp_path):
    RE = RunEngine({})
    with init_devices():
        motor = SimMotor(name="slow", instant=False)
        volts = soft_signal_rw(float, 1.0, units="V")
    volts.set_name("volts")
    in_loop(RE, lambda: motor.velocity.set(0.05))  # 10 s for the 0.5 move below
    bench = ophyd_bench(
        {"slow": motor, "volts": volts},
        store=tmp_path,
        envelopes={"slow": {"minimum": -1, "maximum": 1, "default": 0}, "volts": {"minimum": 0, "maximum": 5, "default": 0}},
    )
    safety = install(RE, bench, actor="human:zack", poll_s=None, move_timeout=0.5)
    try:
        assert bench.instrument("slow").move_timeout_for("position", 0.5, current=0.0) == pytest.approx(2 * (0.5 / 0.05 + 2 * 0.5) + 10)
        t0 = time.monotonic()
        with pytest.raises(FailedStatus) as err:
            RE(bps.mv(motor, 0.5))
        assert time.monotonic() - t0 < 3.0
        assert isinstance(err.value.__cause__, TimeoutError) and "within 0.5s" in str(err.value.__cause__)
        assert wait_for(lambda: "slow" in bench.faults)
        last = safety.last_run
        assert last["status"] == "failed" and "timed out" in last["fault"]
        assert wait_for(lambda: in_loop(RE, lambda: volts.get_value()) == 0.0)  # the rest went to its safe state
        stopped_at = position(RE, motor)
        time.sleep(0.3)
        assert 0.0 < stopped_at < 0.2 and position(RE, motor) == pytest.approx(stopped_at)  # stop() halted it
    finally:
        safety.uninstall()


def test_async_bench_move_that_takes_too_long_is_stopped_and_faulted(tmp_path):
    from labframe.bench import InstrumentFault

    RE = RunEngine({})
    with init_devices():
        motor = SimMotor(name="slow", instant=False)
    in_loop(RE, lambda: motor.velocity.set(0.05))
    bench = ophyd_bench({"slow": motor}, store=tmp_path, envelopes={"slow": {"minimum": -1, "maximum": 1, "default": 0}}, move_timeout=0.4)
    with pytest.raises(InstrumentFault) as err:
        bench.set("slow", "position", 0.5)
    assert "within 0.4s" in str(err.value) and "slow" in bench.faults
    time.sleep(0.2)
    stopped_at = position(RE, motor)
    time.sleep(0.3)
    assert stopped_at < 0.2 and position(RE, motor) == pytest.approx(stopped_at)


def test_async_safe_state_that_stops_short_is_an_error_not_applied(tmp_path):
    from ophyd_async.core import AsyncStatus, StandardReadable
    from ophyd_async.core import StandardReadableFormat as Format

    from labframe.bench import InstrumentFault

    class Sloppy(StandardReadable):
        """A positioner whose moves report done ``short_by`` short of the target."""

        def __init__(self, name=""):
            with self.add_children_as_readables(Format.HINTED_SIGNAL):
                self.readback = soft_signal_rw(float, 0.0, units="mm")
            self.short_by = 0.0
            super().__init__(name=name)

        @AsyncStatus.wrap
        async def set(self, value: float):
            current = await self.readback.get_value()
            await self.readback.set(value - self.short_by if value > current else value + self.short_by)

        async def locate(self):
            rb = await self.readback.get_value()
            return {"setpoint": rb, "readback": rb}

    RE = RunEngine({})
    with init_devices():
        sl = Sloppy(name="sl")
    bench = ophyd_bench({"sl": sl}, store=tmp_path, envelopes={"sl": {"minimum": -1, "maximum": 1, "default": 0}})
    assert bench.instrument("sl").kind == "positioner"
    bench.set("sl", "position", 0.8)
    sl.short_by = 0.3
    out = bench.emergency_stop(actor="human:pi", reason="test")
    assert "stopped short" in out["applied"][0]["error"] and position(RE, sl) == pytest.approx(0.3)
    bench.reset(by="human:pi")
    with pytest.raises(InstrumentFault) as err:
        bench.set("sl", "position", 0.9)
    assert "stopped short" in str(err.value)

    bench.reconnect("sl")
    safety = install(RE, bench, poll_s=None)
    try:
        with pytest.raises(FailedStatus) as failed:
            RE(bps.mv(sl, 0.0))
        assert "stopped short" in str(failed.value.__cause__)
        assert "sl" in bench.faults and safety.last_run["status"] == "failed"
    finally:
        safety.uninstall()
