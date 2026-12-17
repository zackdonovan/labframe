"""Labframe under Bluesky: guarded ophyd devices, a real RunEngine, approvals, e-stop, and the ledger."""

import faulthandler
import threading
import time
import warnings

import pytest

pytest.importorskip("bluesky")
pytest.importorskip("ophyd")

import bluesky.plan_stubs as bps  # noqa: E402
import bluesky.plans as bp  # noqa: E402
from bluesky import RunEngine  # noqa: E402
from bluesky.utils import Msg, RunEngineInterrupted  # noqa: E402
from ophyd import Component as Cpt  # noqa: E402
from ophyd import Signal, SoftPositioner  # noqa: E402
from ophyd.sim import SynAxis, SynGauss  # noqa: E402

from labframe.agent.tools import ToolDispatcher  # noqa: E402
from labframe.bench import ApprovalRequired, Bench, InstrumentFault  # noqa: E402
from labframe.bluesky import GuardedDevice, OphydInstrument, bluesky_tools, check_plan, guard, install, ophyd_bench, recreate_plan  # noqa: E402
from labframe.instruments import SafetyError  # noqa: E402

warnings.filterwarnings("ignore", category=DeprecationWarning)

ENVELOPE = {"minimum": -2.0, "maximum": 2.0, "max_step": 1.0, "approval_above": 1.5, "default": 0.0}


@pytest.fixture(autouse=True)
def no_hangs():
    faulthandler.dump_traceback_later(60, exit=True)
    yield
    faulthandler.cancel_dump_traceback_later()


@pytest.fixture
def rig(tmp_path):
    """A fresh motor and detector, a bench over them, and a RunEngine with Labframe installed (as a person)."""
    motor = SynAxis(name="m1")
    det = SynGauss("det", motor, "m1", center=0, Imax=1, sigma=1)
    bench = ophyd_bench({"m1": motor, "det": det}, store=tmp_path / "store", envelopes={"m1": dict(ENVELOPE)})
    RE = RunEngine({})
    docs = []
    RE.subscribe(lambda name, doc: docs.append((name, doc)))
    safety = install(RE, bench, actor="human:zack", poll_s=0.02)
    yield {"motor": motor, "det": det, "bench": bench, "RE": RE, "safety": safety, "docs": docs}
    safety.uninstall()
    bench.close()


def events(bench, run_id, prefix=None):
    return bench.store.events(run_id, prefix)


def wait_for(cond, timeout=3.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if cond():
            return True
        time.sleep(0.005)
    return cond()


def stop_doc(docs):
    stops = [d for n, d in docs if n == "stop"]
    return stops[-1] if stops else None


# --- end to end -------------------------------------------------------------------------


def test_in_envelope_scan_runs_through_guarded_device(rig):
    bench, RE, motor, det = rig["bench"], rig["RE"], rig["motor"], rig["det"]
    gm = guard(motor, bench)
    assert isinstance(gm, GuardedDevice) and gm.name == "m1" and gm.parent is None
    RE(bp.scan([det], gm, -1, 1, 5))
    last = rig["safety"].last_run
    assert last["status"] == "completed" and last["events"] == {"primary": 5}
    run = bench.store.get(last["run_id"])
    assert run.experiment == "scan" and run.params["plan_name"] == "scan" and run.params["num_points"] == 5
    sets = events(bench, run.run_id, "action.set")
    assert [e["data"]["value"] for e in sets] == [-1.0, -0.5, 0.0, 0.5, 1.0]
    assert {e["actor"] for e in sets} == {"human:zack"}
    assert len(events(bench, run.run_id, "bluesky.event")) == 5
    assert bench.store.verify(run.run_id)["ok"]
    assert motor.position == pytest.approx(1.0)
    start = next(d for n, d in rig["docs"] if n == "start")
    assert start["labframe_run_id"] == run.run_id and start["labframe_actor"] == "human:zack"
    assert stop_doc(rig["docs"])["exit_status"] == "success"


def test_raw_device_sets_are_rerouted_through_the_bench(rig):
    bench, RE, motor, det = rig["bench"], rig["RE"], rig["motor"], rig["det"]
    RE(bp.rel_scan([det], motor, -0.5, 0.5, 3))  # an unguarded device: Labframe reroutes its sets
    run_id = rig["safety"].last_run["run_id"]
    values = [e["data"]["value"] for e in events(bench, run_id, "action.set")]
    assert values == [-0.5, 0.0, 0.5, 0.0]  # rel_scan's reset back to the start goes through the bench too
    assert motor.position == pytest.approx(0.0)


def test_out_of_envelope_scan_is_refused_before_any_motion(rig):
    bench, RE, motor, det = rig["bench"], rig["RE"], rig["motor"], rig["det"]
    with pytest.raises(SafetyError) as err:
        RE(bp.scan([det], guard(motor, bench), 0, 3, 7))
    assert err.value.rule == "maximum" and "before any motion" in str(err.value)
    assert motor.position == 0.0 and motor.setpoint.get() == 0.0
    assert stop_doc(rig["docs"])["exit_status"] == "fail"
    last = rig["safety"].last_run
    assert last["status"] == "failed"
    refused = events(bench, last["run_id"], "action.refused")
    assert len(refused) == 1 and refused[0]["data"]["rule"] == "maximum" and refused[0]["data"]["value"] == 2.5
    assert refused[0]["actor"] == "human:zack"
    assert events(bench, last["run_id"], "action.set") == []
    assert bench.store.verify(last["run_id"])["ok"]


def test_max_step_violation_is_refused_from_the_simulated_position(rig):
    RE, motor, det = rig["RE"], rig["motor"], rig["det"]
    with pytest.raises(SafetyError) as err:  # 0 -> -1.5 is the first jump: over the 1.0 max step
        RE(bp.scan([det], motor, -1.5, 1.5, 3))
    assert err.value.rule == "max_step"
    assert motor.position == 0.0


def test_device_limits_narrower_than_config_win(tmp_path):
    class LimitedAxis(SynAxis):  # EpicsMotor-like soft limits
        low_limit_travel = Cpt(Signal, value=-0.5, kind="config")
        high_limit_travel = Cpt(Signal, value=0.75, kind="config")

    soft = SoftPositioner(name="sp", limits=(-1, 1), init_pos=0)
    lim = LimitedAxis(name="lim")
    det = SynGauss("det2", lim, "lim", center=0, Imax=1)
    wide = {"minimum": -5, "maximum": 5, "default": 0}
    bench = ophyd_bench({"sp": soft, "lim": lim, "det2": det}, store=tmp_path, envelopes={"sp": wide, "lim": wide})
    sp_env = bench.instrument("sp").setting("position")
    lim_env = bench.instrument("lim").setting("position")
    assert (sp_env.minimum, sp_env.maximum) == (-1, 1)
    assert (lim_env.minimum, lim_env.maximum) == (-0.5, 0.75)
    bench.instrument("lim").set_envelope_overrides({"position": {"maximum": 100}})  # config can't loosen the device
    assert bench.instrument("lim").setting("position").maximum == 0.75
    lim.high_limit_travel.put(0.5)  # limits are re-read live
    assert bench.instrument("lim").setting("position").maximum == 0.5

    RE = RunEngine({})
    safety = install(RE, bench, actor="human:zack", poll_s=None)
    try:
        with pytest.raises(SafetyError) as err:
            RE(bp.scan([det], soft, 0, 1.5, 4))
        assert err.value.rule == "maximum" and soft.position == 0
        RE(bp.scan([det], lim, -0.5, 0.5, 3))
        assert lim.position == pytest.approx(0.5)
    finally:
        safety.uninstall()


# --- approvals, arming, unguarded devices ------------------------------------------------


def test_agent_scan_needs_approval_then_succeeds_after_a_person_approves(rig):
    bench, RE, motor, det, safety = rig["bench"], rig["RE"], rig["motor"], rig["det"], rig["safety"]
    with safety.acting_as("agent:claude"):
        with pytest.raises(ApprovalRequired) as err:
            RE(bp.scan([det], motor, 0, 1.8, 7))
    approval = err.value.approval
    assert approval.id in str(err.value) and approval.value == pytest.approx(1.8) and approval.actor == "agent:claude"
    assert motor.position == 0.0
    assert [a["id"] for a in bench.approvals("pending")] == [approval.id]
    assert safety.last_run["status"] == "failed" and safety.last_run["actor"] == "agent:claude"

    with pytest.raises(PermissionError):
        bench.approve(approval.id, by="agent:claude")
    bench.approve(approval.id, by="human:zack")
    with safety.acting_as("agent:claude"):
        RE(bp.scan([det], motor, 0, 1.8, 7))
    run_id = safety.last_run["run_id"]
    assert safety.last_run["status"] == "completed"
    sets = events(bench, run_id, "action.set")
    assert len(sets) == 7 and {e["actor"] for e in sets} == {"agent:claude"}
    assert motor.position == pytest.approx(1.8)


def test_people_are_not_gated_by_approval_thresholds(rig):
    rig["RE"](bp.scan([rig["det"]], rig["motor"], 0, 1.8, 7))
    assert rig["motor"].position == pytest.approx(1.8)
    assert rig["bench"].approvals("pending") == []


def test_not_armed_bench_refuses(tmp_path):
    motor = SynAxis(name="m9")
    det = SynGauss("det9", motor, "m9", center=0, Imax=1)
    bench = ophyd_bench({"m9": motor, "det9": det}, store=tmp_path, envelopes={"m9": dict(ENVELOPE)}, armed=False)
    RE = RunEngine({})
    safety = install(RE, bench, actor="human:zack", poll_s=None)
    try:
        with pytest.raises(SafetyError) as err:
            RE(bp.scan([det], motor, -1, 1, 3))
        assert err.value.rule == "not_armed"
        assert motor.position == 0.0
        assert events(bench, safety.last_run["run_id"], "action.refused")[0]["data"]["rule"] == "not_armed"
        with pytest.raises(SafetyError):  # outside a RunEngine too
            guard(motor, bench).set(0.5)
        assert motor.position == 0.0
    finally:
        safety.uninstall()


def test_unguarded_devices_are_refused_or_logged(tmp_path, rig):
    stray = SynAxis(name="stray")
    with pytest.raises(SafetyError) as err:
        rig["RE"](bp.scan([rig["det"]], stray, 0, 1, 3))
    assert err.value.rule == "unguarded_device" and stray.position == 0.0

    bench2 = ophyd_bench({"m2": SynAxis(name="m2")}, store=tmp_path / "other")
    RE2 = RunEngine({})
    safety2 = install(RE2, bench2, actor="human:zack", unguarded="allow", poll_s=None)
    try:
        RE2(bps.mv(stray, 0.5))
        assert stray.position == pytest.approx(0.5)
        logged = events(bench2, safety2.last_run["run_id"], "action.unguarded")
        assert logged and logged[0]["data"]["device"] == "stray"
    finally:
        safety2.uninstall()


def test_agents_must_submit_plans_that_can_be_checked(rig):
    RE, motor, safety = rig["RE"], rig["motor"], rig["safety"]
    with safety.acting_as("agent:claude"):
        with pytest.raises(SafetyError) as err:
            RE([Msg("set", motor, 0.5), Msg("wait", None)])  # a list of messages can't be re-created for a dry run
    assert err.value.rule == "lookahead_unavailable"
    assert motor.position == 0.0
    RE([Msg("set", motor, 0.5, group="g"), Msg("wait", None, group="g")])  # a person may; each set is still checked
    assert motor.position == pytest.approx(0.5)


def test_move_and_put_through_guard_are_checked(rig):
    bench, motor = rig["bench"], rig["motor"]
    gm = guard(motor, bench, actor="agent:claude")
    gm.move(0.5, timeout=5)
    assert motor.position == pytest.approx(0.5)
    with pytest.raises(SafetyError):
        gm.move(1.9)  # max step
    with pytest.raises(AttributeError):
        gm.kickoff  # noqa: B018
    with pytest.raises(SafetyError):
        gm.check_value(5)


# --- emergency stop ---------------------------------------------------------------------


def _slow_rig(tmp_path, name="ms"):
    motor = SynAxis(name=name, delay=0.01)
    det = SynGauss(f"{name}_det", motor, name, center=0, Imax=1)
    bench = ophyd_bench({name: motor, f"{name}_det": det}, store=tmp_path, envelopes={name: dict(ENVELOPE)})
    return motor, det, bench


def test_emergency_stop_from_another_thread_halts_the_plan(tmp_path):
    motor, det, bench = _slow_rig(tmp_path)
    RE = RunEngine({})
    docs = []
    safety = install(RE, bench, actor="human:zack", poll_s=None)

    def on_doc(name, doc):
        docs.append((name, doc))
        if name == "event" and doc["seq_num"] == 3 and not bench.store.list()[1:]:  # first run only
            threading.Thread(target=bench.emergency_stop, kwargs={"actor": "human:pi", "reason": "smoke"}).start()

    RE.subscribe(on_doc)
    try:
        with pytest.raises((RunEngineInterrupted, SafetyError)):
            RE(bp.scan([det], motor, 0.5, 1.4, 40))
        assert wait_for(lambda: motor.position == 0.0)  # driven to its default
        n_events = sum(1 for n, _ in docs if n == "event")
        assert 3 <= n_events < 40
        assert stop_doc(docs)["exit_status"] in ("abort", "fail")
        last = safety.last_run
        assert last["status"] in ("aborted", "failed")
        types = [e["type"] for e in events(bench, last["run_id"])]
        assert "bench.emergency_stop" in types and "action.safe_state" in types
        assert bench.store.verify(last["run_id"])["ok"]
        with pytest.raises(SafetyError) as err:  # stopped until a person resets it
            RE(bp.scan([det], motor, 0, 1, 3))
        assert err.value.rule == "emergency_stop"
        bench.reset(by="human:pi")
        RE(bp.scan([det], motor, 0, 1, 3))
        assert wait_for(lambda: motor.position == pytest.approx(1.0))
    finally:
        safety.uninstall()


def test_emergency_stop_from_another_process_aborts_and_goes_safe(tmp_path):
    motor, det, bench = _slow_rig(tmp_path, "mx")
    other = Bench({}, tmp_path)  # e.g. `labframe serve` on the same store
    RE = RunEngine({})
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
        assert wait_for(lambda: motor.position == 0.0)  # this process drove its own devices to their defaults
        safe = events(bench, safety.last_run["run_id"], "action.safe_state")
        assert len(safe) == 1 and "another process" in safe[0]["data"]["reason"]
        assert safe[0]["data"]["applied"] == [{"instrument": "mx", "setting": "position", "value": 0.0}]
        assert safety.last_run["status"] in ("aborted", "failed")
    finally:
        safety.uninstall()


def test_remote_emergency_stop_aborts_a_plan_that_never_moves(tmp_path):
    motor, det, bench = _slow_rig(tmp_path, "mc")
    other = Bench({}, tmp_path)
    RE = RunEngine({})
    safety = install(RE, bench, actor="human:zack", poll_s=0.01)
    RE.subscribe(lambda n, d: n == "event" and d["seq_num"] == 3 and threading.Thread(target=other.emergency_stop, kwargs={"actor": "human:pi"}).start())
    try:
        with pytest.raises(RunEngineInterrupted):  # only the watcher can catch this one: there is no set to refuse
            RE(bp.count([det], num=200, delay=0.01))
        assert safety.last_run["status"] == "aborted"
        assert safety.last_run["events"]["primary"] < 200
        assert [e["data"]["reason"] for e in events(bench, safety.last_run["run_id"], "action.safe_state")][0].startswith("Labframe emergency stop by human:pi (another process)")
    finally:
        safety.uninstall()


# --- dry runs and agent tools -----------------------------------------------------------


def test_check_plan_dry_run_moves_nothing(rig):
    bench, motor, det = rig["bench"], rig["motor"], rig["det"]
    plan = bp.scan([det], motor, -1, 3, 5)
    report = check_plan(bench, plan, actor="agent:claude")
    assert report["points"] == 5 and report["sets"] == 5 and report["complete"]
    assert report["positions"]["m1"]["values"] == [-1.0, 0.0, 1.0, 2.0, 3.0]
    assert not report["ok"] and report["violations"][0]["rule"] == "maximum" and report["violations"][0]["value"] == 3.0
    assert report["needs_approval"][0]["max_value"] == 2.0
    assert motor.position == 0.0 and bench.store.list() == []
    assert len(list(plan)) > 0  # the original plan was re-created, not consumed

    motor.set(1.0).wait(2)
    rel = check_plan(bench, bp.rel_scan([det], motor, -0.5, 0.5, 3))
    assert rel["positions"]["m1"]["values"] == [0.5, 1.0, 1.5, 1.0]


def test_recreate_plan_handles_plan_objects_and_refuses_started_ones(rig):
    motor = rig["motor"]
    mv = bps.mv(motor, 1.0)
    fresh = recreate_plan(iter(mv))
    assert [m.command for m in fresh] == ["set", "wait"]
    assert [m.command for m in mv] == ["set", "wait"]  # the original is still whole
    started = bp.count([rig["det"]], 2)
    next(started)
    assert recreate_plan(started) is None


def test_bluesky_agent_tools(rig):
    bench, RE, motor = rig["bench"], rig["RE"], rig["motor"]
    d = ToolDispatcher(bench, actor="agent:claude")
    added = bluesky_tools(d, RE, {"m1": motor, "det": rig["det"]})
    assert set(added) == {"list_bluesky_plans", "check_bluesky_plan", "run_bluesky_plan"}
    assert "run_bluesky_plan" in [s["name"] for s in d.schemas()]

    listing = d.call("list_bluesky_plans")["result"]
    assert {"scan", "count", "rel_scan", "grid_scan"} <= {p["name"] for p in listing["plans"]}
    m1 = next(x for x in listing["devices"] if x["name"] == "m1")
    assert m1["envelope"]["maximum"] == 2.0 and m1["setting"] == "position"

    checked = d.call("check_bluesky_plan", {"plan": "scan", "detectors": ["det"], "args": ["m1", -1, 3], "kwargs": {"num": 5}})
    assert checked["ok"] and checked["result"]["violation_count"] == 1 and checked["result"]["points"] == 5
    assert motor.position == 0.0

    refused = d.call("run_bluesky_plan", {"plan": "scan", "detectors": ["det"], "args": ["m1", -1, 3], "kwargs": {"num": 5}})
    assert refused["error_type"] == "safety_refused" and refused["rule"] == "maximum" and motor.position == 0.0

    assert bench.activity.events("action.refused")[-1]["data"]["rule"] == "maximum"

    gated = d.call("run_bluesky_plan", {"plan": "scan", "detectors": ["det"], "args": ["m1", 0, 1.8], "kwargs": {"num": 7}})
    assert gated["error_type"] == "approval_required" and motor.position == 0.0

    ok = d.call("run_bluesky_plan", {"plan": "scan", "detectors": ["det"], "args": ["m1", -1, 1], "kwargs": {"num": 3}, "reason": "find the peak"})
    assert ok["ok"], ok
    assert ok["result"]["status"] == "completed" and ok["result"]["events"] == {"primary": 3}
    assert ok["result"]["final_positions"]["m1"] == pytest.approx(1.0)
    sets = events(bench, ok["result"]["run_id"], "action.set")
    assert {e["actor"] for e in sets} == {"agent:claude"}

    bad = d.call("run_bluesky_plan", {"plan": "scan", "detectors": ["nope"], "args": ["m1", 0, 1], "kwargs": {"num": 3}})
    assert not bad["ok"] and "nope" in bad["error"]


# --- OphydInstrument on a plain Bench -----------------------------------------------------


def test_ophyd_instrument_on_a_bench_from_config_with_a_twin(tmp_path):
    spec = {"minimum": -1, "maximum": 1, "max_step": 0.5, "default": 0}
    cfg = {
        "name": "ophyd-bench",
        "instruments": {
            "stage": {
                "driver": "labframe.bluesky:OphydInstrument",
                "options": {"device_class": "ophyd.sim:SynAxis", "settings": {"position": spec, "velocity": {"component": "velocity", "minimum": 0.1, "maximum": 2}}},
                "twin": {"driver": "labframe.bluesky:OphydInstrument", "options": {"device_class": "ophyd.sim:SynAxis", "device_kwargs": {"name": "stage_twin"}, "settings": {"position": spec}}},
            }
        },
    }
    bench = Bench.from_config(cfg, store=tmp_path / "s")
    inst = bench.instrument("stage")
    assert isinstance(inst, OphydInstrument) and inst.simulated and inst.kind == "positioner"
    assert [c.name for c in inst.channels()] == ["stage", "stage_setpoint"]
    assert {s.name for s in inst.settings()} == {"position", "velocity"}
    bench.set("stage", "position", 0.5, actor="human:zack")
    assert inst.device.position == pytest.approx(0.5)  # set() waited for the move
    assert bench.read("stage")["stage"] == pytest.approx(0.5)
    bench.set("stage", "velocity", 1.5)
    assert inst.device.velocity.get() == 1.5
    with pytest.raises(SafetyError):
        bench.set("stage", "position", 1.5)
    twin = bench.twin(store=tmp_path / "twin")
    twin.set("stage", "position", 0.5)  # twins of ophyd devices start from the twin device's own state
    twin.set("stage", "position", 1.0)
    assert twin.instrument("stage").device.position == pytest.approx(1.0)
    assert inst.device.position == pytest.approx(0.5)
    bench.close()
    twin.close()


def test_device_failure_is_an_instrument_fault(tmp_path):
    class Flaky(SynAxis):
        broken = False

        def set(self, value):
            if self.broken:
                raise RuntimeError("cable pulled")
            return super().set(value)

    flaky = Flaky(name="flaky")
    bench = ophyd_bench({"flaky": flaky}, store=tmp_path, envelopes={"flaky": {"minimum": -1, "maximum": 1, "default": 0}})
    bench.set("flaky", "position", 0.5)
    flaky.broken = True
    with pytest.raises(InstrumentFault):
        bench.set("flaky", "position", 0.2)
    assert "flaky" in bench.faults


# --- move bounds and arrival checks -------------------------------------------------------------


class StuckAxis(SynAxis):
    """Accepts a move and never finishes it (a stalled controller with no device-level timeout) until stopped."""

    stuck = False

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.stops = []
        self._pending = None

    def set(self, value):
        if not self.stuck:
            return super().set(value)
        from ophyd.status import DeviceStatus

        self._pending = DeviceStatus(self)
        return self._pending

    def stop(self, *, success=False):
        self.stops.append(success)
        st, self._pending = self._pending, None
        if st is not None and not st.done:
            st.set_exception(RuntimeError("stopped"))


def _stuck_rig(tmp_path, **bench_kwargs):
    motor = StuckAxis(name="sm")
    other = SynAxis(name="other")
    bench = ophyd_bench(
        {"sm": motor, "other": other},
        store=tmp_path,
        envelopes={"sm": {"minimum": -1, "maximum": 1, "default": 0}, "other": {"minimum": -1, "maximum": 1, "default": 0}},
        **bench_kwargs,
    )
    return motor, other, bench


def test_a_guarded_move_that_never_finishes_is_stopped_failed_and_faulted(tmp_path):
    from bluesky.utils import FailedStatus

    motor, other, bench = _stuck_rig(tmp_path, move_timeout=0.3)
    RE = RunEngine({})
    safety = install(RE, bench, actor="human:zack", poll_s=None)
    try:
        RE(bps.mv(other, 0.5))
        motor.stuck = True
        t0 = time.monotonic()
        with pytest.raises(FailedStatus) as err:
            RE(bps.mv(motor, 0.5))
        assert time.monotonic() - t0 < 2.0
        assert isinstance(err.value.__cause__, TimeoutError) and "within 0.3s" in str(err.value.__cause__)
        assert motor.stops  # Labframe commanded the device's stop()
        last = safety.last_run
        assert last["status"] == "failed" and "timed out" in last["fault"] and "sm" in bench.faults
        faults = events(bench, last["run_id"], "instrument.fault")
        assert len(faults) == 1 and faults[0]["data"]["instrument"] == "sm"
        safe = events(bench, last["run_id"], "action.safe_state")[0]["data"]["applied"]
        assert safe == [{"instrument": "other", "setting": "position", "value": 0}] and other.position == 0.0
    finally:
        safety.uninstall()


def test_move_bound_precedence_guard_then_instrument_then_install(tmp_path):
    from bluesky.utils import FailedStatus

    motor, other, bench = _stuck_rig(tmp_path)  # no bound on the instruments
    RE = RunEngine({})
    safety = install(RE, bench, actor="human:zack", poll_s=None, move_timeout=0.25)
    try:
        motor.stuck = True
        inst = bench.instrument("sm")
        assert inst.move_timeout is None and inst.move_timeout_for("position", 0.5, current=0.0) == pytest.approx(2 * (0.5 / 1 + 2) + 10)
        with pytest.raises(FailedStatus) as err:  # the install's bound
            RE(bps.mv(motor, 0.5))
        assert "within 0.25s" in str(err.value.__cause__)
        bench.reconnect("sm", by="human:zack")
        with pytest.raises(FailedStatus) as err:  # a guard's own bound beats it
            RE(bps.mv(guard(motor, bench, move_timeout=0.15), 0.5))
        assert "within 0.15s" in str(err.value.__cause__)
        bench.reconnect("sm", by="human:zack")
        inst.move_timeout = 0.2  # the instrument's own bound beats the install's
        with pytest.raises(FailedStatus) as err:
            RE(bps.mv(motor, 0.5))
        assert "within 0.2s" in str(err.value.__cause__)
    finally:
        safety.uninstall()


def test_a_plain_bench_move_that_never_finishes_is_stopped_and_faulted(tmp_path):
    motor, other, bench = _stuck_rig(tmp_path, timeout=0.3)
    motor.stuck = True
    with pytest.raises(InstrumentFault) as err:
        bench.set("sm", "position", 0.5)
    assert "within 0.3s" in str(err.value) and motor.stops and "sm" in bench.faults


class ShortAxis(SynAxis):
    """Its moves report done, but the axis ends ``short_by`` short of the target (stopped by something else)."""

    short_by = 0.0

    def set(self, value):
        return super().set(value - self.short_by if value > self.position else value + self.short_by)


def test_a_move_that_reports_done_short_of_its_target_is_not_applied(tmp_path):
    motor = ShortAxis(name="sh")
    other = SynAxis(name="other")
    bench = ophyd_bench(
        {"sh": motor, "other": other},
        store=tmp_path,
        envelopes={"sh": {"minimum": -1, "maximum": 1, "default": 0}, "other": {"minimum": -1, "maximum": 1, "default": 0}},
    )
    bench.set("sh", "position", 0.8)
    bench.set("other", "position", 0.5)
    motor.short_by = 0.3
    out = bench.emergency_stop(actor="human:pi", reason="test")
    sh = next(a for a in out["applied"] if a["instrument"] == "sh")
    assert motor.position == pytest.approx(0.3) and "stopped short" in sh["error"]  # not recorded as applied
    assert next(a for a in out["applied"] if a["instrument"] == "other") == {"instrument": "other", "setting": "position", "value": 0}
    bench.reset(by="human:pi")
    with pytest.raises(InstrumentFault) as err:  # on a plain bench.set it is a fault
        bench.set("sh", "position", 0.9)
    assert "stopped short" in str(err.value) and "sh" in bench.faults


def test_arrival_tolerance_is_configurable(tmp_path):
    motor = ShortAxis(name="sh")
    bench = ophyd_bench({"sh": motor}, store=tmp_path, envelopes={"sh": {"minimum": -1, "maximum": 1, "default": 0, "tolerance": 0.05}})
    inst = bench.instrument("sh")
    assert inst.tolerance_for("position", 0.5) == pytest.approx(0.05)
    motor.short_by = 0.04
    bench.set("sh", "position", 0.5)  # within tolerance: applied
    motor.short_by = 0.1
    with pytest.raises(InstrumentFault):
        bench.set("sh", "position", 0.9)
    with pytest.raises(ValueError, match="tolerance"):
        OphydInstrument("x", SynAxis(name="x"), settings={"position": {"tolerance": -1}})
    noverify = OphydInstrument("nv", ShortAxis(name="nv"), verify=False)
    noverify.device.short_by = 0.5
    noverify.apply("position", 0.9)  # verify=False: trusts the status
    assert noverify.device.position == pytest.approx(0.4)


@pytest.mark.parametrize("invalid", [0, -1, float("inf"), float("nan")])
def test_invalid_move_bounds_fail_before_motion(invalid):
    with pytest.raises(ValueError, match="move_timeout"):
        OphydInstrument("motor", SynAxis(name="motor"), move_timeout=invalid)


def test_guarded_short_move_fails_before_next_plan_step(tmp_path):
    from bluesky.utils import FailedStatus

    motor = ShortAxis(name="sh")
    motor.short_by = 0.2
    bench = ophyd_bench({"sh": motor}, store=tmp_path, envelopes={"sh": {"minimum": -1, "maximum": 1}})
    engine = RunEngine({})
    safety = install(engine, bench, poll_s=None)
    try:
        with pytest.raises(FailedStatus) as err:
            engine(bps.mv(motor, 0.8))
        assert "stopped short" in str(err.value.__cause__)
        assert "sh" in bench.faults and safety.last_run["status"] == "failed"
    finally:
        safety.uninstall()
