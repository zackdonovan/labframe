"""Labframe under Bluesky, driving EPICS IOCs over real Channel Access.

ophyd's ordinary ``EpicsMotor`` / ``EpicsSignal`` devices talk Channel Access (libca, through
pyepics, as on a beamline; caproto's client if libca can't load) to caproto IOCs that mimic
a motor record, a detector, and a temperature controller (labframe/testing/epics_iocs.py),
all on loopback-only private ports. Labframe sits under a real RunEngine running real
``bp.scan`` / ``bp.rel_scan`` plans, and each test checks what reached the IOC through the
IOC's own write log.
"""

import faulthandler
import os
import threading
import time
import warnings

import pytest

pytest.importorskip("caproto")
pytest.importorskip("bluesky")
pytest.importorskip("ophyd")

import bluesky.plans as bp  # noqa: E402
from bluesky import RunEngine  # noqa: E402
from bluesky.utils import FailedStatus, RunEngineInterrupted  # noqa: E402
from ophyd import Component as Cpt  # noqa: E402
from ophyd import Device, EpicsMotor, EpicsSignal, EpicsSignalRO  # noqa: E402

from labframe.bench import InstrumentFault  # noqa: E402
from labframe.bluesky import OphydInstrument, install, ophyd_bench  # noqa: E402
from labframe.instruments import SafetyError  # noqa: E402
from labframe.testing.epics_iocs import configure_ca_environment, select_ca_client, start_iocs  # noqa: E402

warnings.filterwarnings("ignore", category=DeprecationWarning)

MOVE_TIMEOUT = 2.0  # EpicsMotor's own move timeout (a beamline sets one per axis)
ENVELOPE = {"minimum": -2.0, "maximum": 2.0, "max_step": 2.0, "default": 0.0}
TC_ENVELOPE = {"component": "setpoint", "minimum": 10.0, "maximum": 60.0, "max_step": 30.0, "default": 25.0}


class Detector(Device):
    counts = Cpt(EpicsSignalRO, "counts", kind="hinted")
    gain = Cpt(EpicsSignal, "gain", kind="config")


class TempController(Device):
    setpoint = Cpt(EpicsSignal, "SP", kind="normal", limits=True)
    readback = Cpt(EpicsSignalRO, "RBV", kind="hinted")


@pytest.fixture(autouse=True)
def no_hangs():
    faulthandler.dump_traceback_later(90, exit=True)
    yield
    faulthandler.cancel_dump_traceback_later()


@pytest.fixture(scope="module")
def ca_client():
    configured = os.environ.get("LABFRAME_CA_PORTS")
    try:
        import epics.ca

        had_channels = any(epics.ca._cache.values())
    except Exception:
        had_channels = False
    if had_channels and not configured:  # libca read its address list already, pointing somewhere else
        pytest.skip("libca already created channels in this process with another CA configuration")
    env = configure_ca_environment()
    return {"layer": select_ca_client(), "env": env}


def caput(pv, value):
    """A write from another CA client (caproto's pure-Python one: independent of ophyd's libca)."""
    from caproto.sync.client import write

    write(pv, value, notify=True, timeout=5, repeater=False)


def wait_for(cond, timeout=5.0, every=0.01):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if cond():
            return True
        time.sleep(every)
    return cond()


def events(bench, run_id, prefix=None):
    return bench.store.events(run_id, prefix)


class Beamline:
    """IOCs + ophyd devices over CA + a Labframe bench + a RunEngine with Labframe installed."""

    def __init__(self, tmp_path, *, envelope=ENVELOPE, soft_limits=(-3.0, 3.0), velocity=4.0, motor_timeout=MOVE_TIMEOUT, bench_timeout=10.0):
        self.iocs = start_iocs(
            motors=("m1",), soft_limits=soft_limits, hard_limits=(-4.0, 4.0), velocity=velocity, beam={"center": 0.3, "sigma": 0.5, "peak": 1000.0}, tc_tau_s=0.3
        )
        self.m1 = EpicsMotor("LF:m1", name="m1", timeout=motor_timeout)
        self.det = Detector("LF:det:", name="det")
        self.tc = TempController("LF:tc:", name="tc")
        for d in (self.m1, self.det, self.tc):
            d.wait_for_connection(timeout=10)
        # ophyd gets the soft limits as the setpoint's control limits on connect; make sure they're in
        assert wait_for(lambda: self.m1.limits == tuple(soft_limits))
        devices = {"m1": self.m1, "det": self.det, "tc": OphydInstrument("tc", self.tc, settings={"setpoint": dict(TC_ENVELOPE)}, timeout=bench_timeout)}
        self.bench = ophyd_bench(devices, store=tmp_path / "store", envelopes={"m1": dict(envelope)}, timeout=bench_timeout)
        self.RE = RunEngine({})
        self.docs = []
        self.RE.subscribe(lambda name, doc: self.docs.append((name, doc)))
        self.safety = install(self.RE, self.bench, actor="human:operator", poll_s=0.05)
        self.log = self.iocs.write_log
        self.log.clear()

    def val_writes(self):
        return self.log.values("LF:m1.VAL")

    def close(self):
        self.safety.uninstall()
        self.bench.close()
        # A test may end right after a .STOP: let the DMOV transition reach ophyd and its callback (which reads PVs)
        # finish before the channels are destroyed. Destroying a channel under a running libca call can segfault.
        with_motor = self.m1.connected
        if with_motor:
            wait_for(lambda: self.iocs.get("LF:m1.DMOV") == 1, timeout=3)
            wait_for(lambda: self.m1.motor_done_move.get() == 1, timeout=3)
        drain_ophyd_callbacks()
        for d in (self.m1, self.det, self.tc):
            d.destroy()
        self.iocs.stop()


def drain_ophyd_callbacks(timeout=5.0):
    """Wait until ophyd's CA callback threads have run everything queued so far (a sentinel per thread)."""
    try:
        from ophyd import get_cl

        threads = list(getattr(get_cl().get_dispatcher(), "_threads", {}).values())
    except Exception:
        return
    done = []
    for th in threads:
        q = getattr(th, "queue", None)
        if q is not None and th.is_alive():
            ev = threading.Event()
            q.put((ev.set, (), {}))
            done.append(ev)
    for ev in done:
        ev.wait(timeout)


@pytest.fixture
def beamline(ca_client, tmp_path):
    bl = Beamline(tmp_path)
    yield bl
    bl.close()


def stop_doc(docs):
    stops = [d for n, d in docs if n == "stop"]
    return stops[-1] if stops else None


# --- the plumbing -----------------------------------------------------------------------------


def test_ophyd_talks_channel_access_to_the_iocs(beamline, ca_client):
    m1, iocs = beamline.m1, beamline.iocs
    assert ca_client["layer"] in ("pyepics", "caproto")
    assert m1.egu == "mm" and m1.low_limit_travel.get() == -3.0 and m1.high_limit_travel.get() == 3.0
    m1.set(0.5).wait(5)  # completes on DMOV
    assert m1.position == pytest.approx(0.5) and iocs.axes["m1"].position == pytest.approx(0.5)
    assert beamline.val_writes() == [0.5]
    assert beamline.det.counts.get() == pytest.approx(iocs.detector.expected(0.5), rel=1e-6)
    inst = beamline.bench.instrument("m1")
    pos = inst.setting("position")
    assert (pos.minimum, pos.maximum) == (-2.0, 2.0)  # Labframe's envelope, inside the IOC's +-3


# --- 1. in-envelope scan --------------------------------------------------------------------------


def test_in_envelope_scan_moves_the_ioc_and_ledgers_each_set_by_actor(beamline):
    bench, RE, iocs = beamline.bench, beamline.RE, beamline.iocs
    RE(bp.scan([beamline.det], beamline.m1, -1, 1, 5))
    last = beamline.safety.last_run
    assert last["status"] == "completed" and last["events"] == {"primary": 5}
    sets = events(bench, last["run_id"], "action.set")
    assert [e["data"]["value"] for e in sets] == [-1.0, -0.5, 0.0, 0.5, 1.0]
    assert {e["actor"] for e in sets} == {"human:operator"}
    assert beamline.val_writes() == [-1.0, -0.5, 0.0, 0.5, 1.0]  # what the IOC received, in order
    assert iocs.axes["m1"].position == pytest.approx(1.0) and iocs.get("LF:m1.DMOV") == 1
    counts = [d["data"]["det_counts"] for n, d in beamline.docs if n == "event"]
    assert counts == pytest.approx([iocs.detector.expected(x) for x in (-1.0, -0.5, 0.0, 0.5, 1.0)], rel=1e-6)
    assert max(range(5), key=counts.__getitem__) == 3  # the beam is at +0.3
    assert stop_doc(beamline.docs)["exit_status"] == "success"
    assert bench.store.verify(last["run_id"])["ok"]

    beamline.log.clear()
    with beamline.safety.acting_as("agent:claude"):  # an agent's plan: same checks, its own name in the ledger
        RE(bp.rel_scan([beamline.det], beamline.m1, -0.5, 0.5, 3))
    run_id = beamline.safety.last_run["run_id"]
    sets = events(bench, run_id, "action.set")
    assert [e["data"]["value"] for e in sets] == [0.5, 1.0, 1.5, 1.0] and {e["actor"] for e in sets} == {"agent:claude"}
    assert beamline.val_writes() == [0.5, 1.0, 1.5, 1.0]


# --- 2. out-of-envelope scan refused before motion -------------------------------------------------


def test_out_of_envelope_scan_is_refused_before_anything_reaches_the_ioc(beamline):
    bench, RE, iocs = beamline.bench, beamline.RE, beamline.iocs
    with pytest.raises(SafetyError) as err:
        RE(bp.scan([beamline.det], beamline.m1, 0, 2.5, 6))  # inside the IOC's +-3, outside Labframe's +-2
    assert err.value.rule == "maximum" and "before any motion" in str(err.value)
    assert beamline.val_writes() == []  # the IOC never saw a setpoint
    assert [w.pv for w in beamline.log if w.pv.startswith("LF:m1")] in ([], ["LF:m1.STOP"])  # at most the RunEngine's end-of-run stop()
    assert iocs.get("LF:m1.DMOV") == 1 and iocs.axes["m1"].position == 0.0
    last = beamline.safety.last_run
    assert last["status"] == "failed"
    refused = events(bench, last["run_id"], "action.refused")
    assert len(refused) == 1 and refused[0]["data"]["value"] == 2.5 and refused[0]["actor"] == "human:operator"
    assert events(bench, last["run_id"], "action.set") == []


# --- 3. the IOC's soft limits narrow Labframe's envelope, live --------------------------------------


def test_ioc_soft_limits_narrower_than_the_envelope_win_and_are_followed_live(ca_client, tmp_path):
    bl = Beamline(tmp_path, envelope={"minimum": -5.0, "maximum": 5.0, "max_step": 5.0, "default": 0.0})
    try:
        inst = bl.bench.instrument("m1")
        assert (inst.setting("position").minimum, inst.setting("position").maximum) == (-3.0, 3.0)  # IOC's HLM/LLM win
        inst.set_envelope_overrides({"position": {"maximum": 100}})  # a config can't loosen the IOC either
        assert inst.setting("position").maximum == 3.0
        with pytest.raises(SafetyError) as err:
            bl.RE(bp.scan([bl.det], bl.m1, 0, 3.5, 3))
        assert err.value.rule == "maximum" and bl.val_writes() == []

        # A beamline scientist narrows the soft limit from their own CA client while Labframe runs.
        caput("LF:m1.HLM", 1.0)
        assert wait_for(lambda: inst.setting("position").maximum == 1.0), inst.setting("position")
        with pytest.raises(SafetyError) as err:
            bl.RE(bp.scan([bl.det], bl.m1, 0, 1.5, 4))
        assert err.value.rule == "maximum" and "before any motion" in str(err.value)
        assert bl.val_writes() == [] and bl.iocs.axes["m1"].position == 0.0
        bl.RE(bp.scan([bl.det], bl.m1, 0, 1.0, 3))
        assert bl.val_writes() == [0.0, 0.5, 1.0] and bl.iocs.axes["m1"].position == pytest.approx(1.0)

        # Below Labframe, the IOC is still the authority: a raw put past HLM is refused by the record (LVIO).
        caput("LF:m1.VAL", 2.0)
        assert wait_for(lambda: bl.iocs.get("LF:m1.LVIO") == 1)
        assert bl.iocs.get("LF:m1.VAL") == pytest.approx(1.0) and bl.iocs.axes["m1"].position == pytest.approx(1.0)
        assert bl.log.entries("LF:m1.VAL")[-1].outcome.startswith("rejected: LVIO")
    finally:
        bl.close()


# --- 4. IOC killed mid-scan ---------------------------------------------------------------------------


def _kill_after_event(bl, seq_num, *, during_move):
    """Kill the motor IOC once event ``seq_num`` is out: between points, or as the next move starts."""
    fired = []

    def kill():
        if during_move:
            wait_for(lambda: bl.iocs.motor("m1").moving, timeout=3, every=0.002)
        bl.iocs.kill("motors")

    def on_doc(name, doc):
        if name == "event" and doc["seq_num"] == seq_num and not fired:
            fired.append(1)
            if during_move:
                threading.Thread(target=kill, daemon=True).start()
            else:  # between points: the next set finds the IOC gone
                kill()
                assert wait_for(lambda: not bl.m1.connected, timeout=3)

    bl.RE.subscribe(on_doc)


def test_ioc_killed_between_points_is_an_instrument_fault_and_the_rest_goes_safe(beamline):
    bench, RE = beamline.bench, beamline.RE
    bench.set("tc", "setpoint", 40.0, actor="human:operator")
    assert wait_for(lambda: beamline.iocs.get("LF:tc:SP") == 40.0)
    beamline.log.clear()
    _kill_after_event(beamline, 2, during_move=False)
    with pytest.raises(InstrumentFault) as err:
        RE(bp.scan([beamline.det], beamline.m1, -1, 1, 5))
    assert err.value.instrument == "m1"
    last = beamline.safety.last_run
    assert last["status"] == "failed" and stop_doc(beamline.docs)["exit_status"] == "fail"
    types = [e["type"] for e in events(bench, last["run_id"])]
    assert "instrument.fault" in types and "action.safe_state" in types
    safe = events(bench, last["run_id"], "action.safe_state")[0]["data"]["applied"]
    assert {"instrument": "tc", "setting": "setpoint", "value": 25.0} in safe  # the live IOC was driven safe over CA
    assert beamline.log.values("LF:tc:SP") == [25.0] and beamline.iocs.get("LF:tc:SP") == 25.0
    assert "m1" in bench.faults
    with pytest.raises(SafetyError) as refused:  # refused until a person reconnects it
        bench.set("m1", "position", 0.0, actor="human:operator")
    assert refused.value.rule == "instrument_fault"

    beamline.iocs.restart("motors")  # IOC reboots; the axis is where it physically stopped
    assert wait_for(lambda: beamline.m1.connected, timeout=15)
    out = bench.reconnect("m1", by="human:operator")
    assert out["reconnected"] and "m1" not in bench.faults
    assert beamline.m1.position == pytest.approx(-0.5)


def test_ioc_killed_mid_move_fails_the_plan_instead_of_hanging(beamline):
    RE = beamline.RE
    _kill_after_event(beamline, 2, during_move=True)
    t0 = time.monotonic()
    with pytest.raises(FailedStatus):
        RE(bp.scan([beamline.det], beamline.m1, -1, 1, 5))
    assert time.monotonic() - t0 < 2 * MOVE_TIMEOUT + 3  # bounded by the device's move timeout
    last = beamline.safety.last_run
    assert last["status"] == "failed" and stop_doc(beamline.docs)["exit_status"] == "fail"
    assert last["events"] == {"primary": 2}


def test_ioc_killed_mid_move_faults_the_instrument_and_the_rest_goes_safe(beamline):
    # Needs GuardedDevice's status watch (a move that fails after it started -> bench instrument fault).
    bench, RE = beamline.bench, beamline.RE
    bench.set("tc", "setpoint", 40.0, actor="human:operator")
    beamline.log.clear()
    _kill_after_event(beamline, 2, during_move=True)
    with pytest.raises(FailedStatus):
        RE(bp.scan([beamline.det], beamline.m1, -1, 1, 5))
    run_id = beamline.safety.last_run["run_id"]
    assert wait_for(lambda: "m1" in bench.faults)
    faults = events(bench, run_id, "instrument.fault")
    assert len(faults) == 1 and faults[0]["data"]["instrument"] == "m1" and "failed after it started" in faults[0]["data"]["error"]
    assert wait_for(lambda: beamline.iocs.get("LF:tc:SP") == 25.0)
    assert beamline.log.values("LF:tc:SP") == [25.0]
    assert beamline.safety.last_run["status"] == "failed"


# --- 5. emergency stop mid-move -----------------------------------------------------------------------


def _estop_during_move(bl, seq_num, reason="beam dump"):
    """E-stop from another thread (a person at the dashboard) while the move after event ``seq_num`` is under way."""
    fired = []

    def estop():
        wait_for(lambda: bl.iocs.motor("m1").moving, timeout=3, every=0.002)
        time.sleep(0.1)
        fired.append(bl.iocs.axes["m1"].position)  # where the axis was when the stop was pressed
        bl.bench.emergency_stop(actor="human:pi", reason=reason)

    def on_doc(name, doc):
        if name == "event" and doc["seq_num"] == seq_num and not fired:
            fired.append(1)
            threading.Thread(target=estop, daemon=True).start()

    bl.RE.subscribe(on_doc)
    return fired


def test_emergency_stop_mid_move_aborts_and_commands_the_safe_default_over_ca(ca_client, tmp_path):
    # 0.5 s per 0.5 step: the stop lands mid-move. The motor keeps a move timeout (its statuses then run their callbacks,
    # ophyd's stop-on-failure included, on a thread of their own: the race below), with room for a loaded machine.
    bl = Beamline(tmp_path, velocity=1.0, motor_timeout=5.0)
    try:
        bl.bench.set("tc", "setpoint", 40.0, actor="human:operator")
        bl.log.clear()
        fired = _estop_during_move(bl, 2)
        # The abort races the safe move: ophyd fails an in-flight move status when a new move is commanded,
        # so the plan may end with FailedStatus (the superseded move) instead of RunEngineInterrupted.
        with pytest.raises((RunEngineInterrupted, SafetyError, FailedStatus)):
            bl.RE(bp.scan([bl.det], bl.m1, 0.5, 1.5, 3))
        assert wait_for(lambda: bl.iocs.get("LF:m1.DMOV") == 1 and not bl.iocs.motor("m1").moving, timeout=10)
        assert 1.0 < fired[-1] < 1.5  # pressed mid-move from 1.0 to 1.5
        assert bl.val_writes() == [0.5, 1.0, 1.5, 0.0]  # the scan's moves, then the safe default, over CA
        # Commanding the safe default supersedes the scan's in-flight move, and ophyd fails that MoveStatus. Its
        # _handle_failure() would call m1.stop() from the status's callback thread (it has a timeout), which could
        # write .STOP just after the safe setpoint and halt the axis short of it. Labframe defuses that stop, and the
        # RunEngine's cleanup stop() is held back during the safe state, so the axis arrives and nothing stops it.
        writes = [(w.pv, w.value) for w in bl.log if w.pv.startswith("LF:m1")]
        assert ("LF:m1.STOP", 1) not in writes[writes.index(("LF:m1.VAL", 0.0)) :], writes
        assert bl.iocs.axes["m1"].position == pytest.approx(0.0, abs=1e-9)
        assert bl.log.values("LF:tc:SP")[-1] == 25.0 and bl.iocs.get("LF:tc:SP") == 25.0
        last = bl.safety.last_run
        assert last["status"] in ("aborted", "failed")
        types = [e["type"] for e in events(bl.bench, last["run_id"])]
        assert "bench.emergency_stop" in types and "action.safe_state" in types
        safe = events(bl.bench, last["run_id"], "action.safe_state")[0]["data"]["applied"]
        assert {"instrument": "m1", "setting": "position", "value": 0.0} in safe  # applied, and its readback verified
        assert not [a for a in safe if "error" in a], safe
        assert "instrument.fault" not in types  # a move cut short by the stop is not a fault
        assert bl.bench.store.verify(last["run_id"])["ok"]
        with pytest.raises(SafetyError) as err:  # nothing moves until a person resets
            bl.RE(bp.scan([bl.det], bl.m1, 0, 1, 3))
        assert err.value.rule == "emergency_stop"
    finally:
        bl.close()


def test_emergency_stop_with_no_safe_default_writes_stop_to_the_motor_record(ca_client, tmp_path):
    env = {k: v for k, v in ENVELOPE.items() if k != "default"}
    bl = Beamline(tmp_path, envelope=env, velocity=1.0, motor_timeout=5.0)  # room for a loaded machine
    try:
        _estop_during_move(bl, 2)
        with pytest.raises((RunEngineInterrupted, SafetyError)):
            bl.RE(bp.scan([bl.det], bl.m1, 0.5, 1.5, 3))
        assert wait_for(lambda: bl.iocs.get("LF:m1.DMOV") == 1, timeout=5)
        assert wait_for(lambda: 1 in bl.log.values("LF:m1.STOP"))  # RE.abort -> stop() -> .STOP=1 over CA
        pos = bl.iocs.axes["m1"].position
        assert 1.0 < pos < 1.5  # stopped where it was, short of the target
        assert bl.iocs.get("LF:m1.VAL") == pytest.approx(pos)  # the record synced VAL to RBV
    finally:
        bl.close()


def test_safe_state_stopped_short_is_not_recorded_as_applied(ca_client, tmp_path):
    # EpicsMotor's status succeeds on DMOV=1 wherever the axis stopped (here a STOP from another CA client), so
    # OphydInstrument.apply compares the final readback with the target before the safe state counts as applied.
    bl = Beamline(tmp_path, velocity=1.0, motor_timeout=5.0)
    try:
        bl.bench.set("m1", "position", 1.0, actor="human:operator")

        def operator_presses_stop():
            wait_for(lambda: bl.iocs.motor("m1").moving, timeout=3, every=0.002)
            time.sleep(0.3)
            caput("LF:m1.STOP", 1)

        t = threading.Thread(target=operator_presses_stop, daemon=True)
        t.start()
        out = bl.bench.emergency_stop(actor="human:pi", reason="test")
        t.join(5)
        pos = bl.iocs.axes["m1"].position
        assert 0.2 < pos < 1.0  # stopped short of the 0.0 default
        entry = next(a for a in out["applied"] if a["instrument"] == "m1")
        assert "error" in entry, f"safe state recorded m1 at {entry['value']} as applied; the axis is at {pos}"
        assert "stopped short" in entry["error"] and f"{pos!r}" in entry["error"]
        tc = next(a for a in out["applied"] if a["instrument"] == "tc")
        assert "error" not in tc  # the others still reached safety

        # The same check on a plain bench.set: a move that reports done short of its target is an instrument fault.
        bl.bench.reset(by="human:pi")
        t = threading.Thread(target=operator_presses_stop, daemon=True)
        t.start()
        with pytest.raises(InstrumentFault) as err:
            bl.bench.set("m1", "position", -1.0, actor="human:operator")  # 1.7 s of travel; stopped 0.3 s in
        t.join(5)
        assert "stopped short" in str(err.value) and "m1" in bl.bench.faults
        assert bl.iocs.axes["m1"].position > -0.9
    finally:
        bl.close()


# --- 6. a stuck motor is a bounded failure, not a hang ---------------------------------------------


def test_stuck_motor_times_out_as_a_failure(beamline):
    iocs, RE, bench = beamline.iocs, beamline.RE, beamline.bench
    bench.set("tc", "setpoint", 40.0, actor="human:operator")
    iocs.set_stuck("m1")
    t0 = time.monotonic()
    with pytest.raises(FailedStatus):
        RE(bp.scan([beamline.det], beamline.m1, 0.5, 1, 2))
    assert time.monotonic() - t0 < MOVE_TIMEOUT + 3
    assert beamline.safety.last_run["status"] == "failed"
    assert wait_for(lambda: 1 in beamline.log.values("LF:m1.STOP"))  # ophyd stops the axis when its move status times out
    assert wait_for(lambda: "m1" in bench.faults) and wait_for(lambda: iocs.get("LF:tc:SP") == 25.0)


def test_stuck_motor_on_a_plain_bench_is_an_instrument_fault(beamline):
    iocs, bench = beamline.iocs, beamline.bench
    bench.set("tc", "setpoint", 40.0, actor="human:operator")
    iocs.set_stuck("m1")
    t0 = time.monotonic()
    with pytest.raises(InstrumentFault):  # apply() waits for the move; the device's timeout fires first
        bench.set("m1", "position", 1.0, actor="human:operator")
    assert time.monotonic() - t0 < MOVE_TIMEOUT + 3
    assert iocs.get("LF:tc:SP") == 25.0 and "m1" in bench.faults


def test_stuck_motor_without_a_device_timeout_is_bounded_by_labframe(ca_client, tmp_path):
    # No EpicsMotor timeout: the status the RunEngine waits on is Labframe's, bounded by the instrument's timeout.
    bl = Beamline(tmp_path, motor_timeout=None, bench_timeout=1.5)
    watchdog = threading.Timer(4.0, lambda: bl.RE.abort(reason="test watchdog"))
    try:
        bl.bench.set("tc", "setpoint", 40.0, actor="human:operator")
        bl.log.clear()
        bl.iocs.set_stuck("m1")
        watchdog.start()
        t0 = time.monotonic()
        with pytest.raises(FailedStatus) as err:
            bl.RE(bp.scan([bl.det], bl.m1, 0.5, 1, 2))
        assert time.monotonic() - t0 < 3.5
        assert isinstance(err.value.__cause__, TimeoutError) and "within 1.5s" in str(err.value.__cause__)
        assert wait_for(lambda: 1 in bl.log.values("LF:m1.STOP"))  # Labframe commanded stop(): .STOP over CA (put, no wait)
        assert wait_for(lambda: bl.iocs.get("LF:m1.DMOV") == 1)  # the record stopped the (stalled) move
        last = bl.safety.last_run
        assert last["status"] == "failed" and "timed out" in last["fault"]
        faults = events(bl.bench, last["run_id"], "instrument.fault")
        assert len(faults) == 1 and faults[0]["data"]["instrument"] == "m1" and "within 1.5s" in faults[0]["data"]["error"]
        assert "m1" in bl.bench.faults and bl.iocs.get("LF:tc:SP") == 25.0  # the rest went to its safe state
        with pytest.raises(SafetyError) as refused:  # refused until a person reconnects it
            bl.RE(bp.scan([bl.det], bl.m1, 0, 1, 2))
        assert refused.value.rule == "instrument_fault"
    finally:
        watchdog.cancel()
        bl.close()


def test_move_bound_is_derived_from_velocity_and_settable_per_install(ca_client, tmp_path):
    bl = Beamline(tmp_path, motor_timeout=None, bench_timeout=None)  # no timeouts configured anywhere
    try:
        inst = bl.bench.instrument("m1")
        assert inst.move_timeout is None
        # 2 * (distance / VELO + 2 * ACCL) + 10 s, from the motor record's own fields (VELO 4, ACCL 0.2)
        assert inst.move_timeout_for("position", 2.0, current=0.0) == pytest.approx(2 * (2.0 / 4.0 + 0.4) + 10)
        assert bl.bench.instrument("tc").move_timeout_for("setpoint", 30.0) == 60.0  # no velocity: the default
        assert inst.tolerance_for("position", 1.0) == pytest.approx(max(10**-3, 1e-3 * 4.0), rel=1e-6)  # PREC 3, range 4

        bl.safety.uninstall()
        bl.safety = install(bl.RE, bl.bench, actor="human:operator", poll_s=0.05, move_timeout=1.0)
        bl.iocs.set_stuck("m1")
        t0 = time.monotonic()
        with pytest.raises(FailedStatus) as err:
            bl.RE(bp.scan([bl.det], bl.m1, 0.5, 1, 2))
        assert time.monotonic() - t0 < 3.0 and "within 1s" in str(err.value.__cause__)
        assert wait_for(lambda: 1 in bl.log.values("LF:m1.STOP")) and wait_for(lambda: "m1" in bl.bench.faults)
    finally:
        bl.close()


def test_stuck_motor_without_a_device_timeout_on_a_plain_bench_is_stopped_and_faulted(ca_client, tmp_path):
    bl = Beamline(tmp_path, motor_timeout=None, bench_timeout=1.0)
    try:
        bl.iocs.set_stuck("m1")
        t0 = time.monotonic()
        with pytest.raises(InstrumentFault) as err:
            bl.bench.set("m1", "position", 1.0, actor="human:operator")
        assert time.monotonic() - t0 < 3.0 and "within 1s" in str(err.value)
        assert wait_for(lambda: 1 in bl.log.values("LF:m1.STOP")) and "m1" in bl.bench.faults
    finally:
        bl.close()


# --- more faults: limit switch, hung IOC ---------------------------------------------------------


def test_limit_switch_hit_fails_the_move(beamline):
    iocs = beamline.iocs
    iocs.trip_limit_switch("m1", "high", at=0.7)  # the axis really ends at 0.7, inside every soft limit
    with pytest.raises(FailedStatus):
        beamline.RE(bp.scan([beamline.det], beamline.m1, 0.0, 1.0, 3))
    assert iocs.get("LF:m1.HLS") == 1 and iocs.axes["m1"].position == pytest.approx(0.7)
    assert beamline.safety.last_run["status"] == "failed"


def test_hung_ioc_is_an_instrument_fault_not_a_hang(beamline):
    bench, iocs = beamline.bench, beamline.iocs
    bench.set("tc", "setpoint", 40.0, actor="human:operator")
    iocs.pause("detector")  # TCP stays up, nothing answers
    try:
        t0 = time.monotonic()
        with pytest.raises(InstrumentFault):
            bench.read("det")
        assert time.monotonic() - t0 < 10
        assert "det" in bench.faults and iocs.get("LF:tc:SP") == 25.0
    finally:
        iocs.resume("detector")


def test_external_stop_during_plan_is_detected_before_next_point(beamline):
    def interrupt():
        if wait_for(lambda: beamline.iocs.motor("m1").moving, every=0.002):
            caput("LF:m1.STOP", 1)

    t = threading.Thread(target=interrupt, daemon=True)
    t.start()
    with pytest.raises(FailedStatus) as err:
        beamline.RE(bp.scan([beamline.det], beamline.m1, 1.8, 1.9, 2))
    t.join(5)
    assert "stopped short" in str(err.value.__cause__)
    assert beamline.val_writes() == [1.8]
    assert "m1" in beamline.bench.faults
