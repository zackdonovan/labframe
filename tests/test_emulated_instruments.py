"""The real `labframe connect` flow and Bench against manual-faithful instrument emulators.

Each emulator (labframe/testing/scpi_emulators.py) follows its instrument's programming
manual: command tree, reply formats, error queue, limits, CV/CC or compliance behaviour,
and quirks. Every test talks to it over a real socket or pseudo-terminal through
Labframe's own transports, and checks what reached the instrument through the emulator's
receive log.
"""

import copy
import faulthandler
import time

import pytest
import yaml

from labframe import Bench, SafetyError
from labframe.bench import InstrumentFault
from labframe.hardware import arm, connect, identify
from labframe.profiles import get_profile
from labframe.testing.scpi_emulators import EMULATORS, EmulatorServer, Keithley2400, Keysight34461A, RigolDP832, SiglentSPD3303X
from labframe.transport import SocketTransport


@pytest.fixture(autouse=True)
def no_hangs():
    faulthandler.dump_traceback_later(120, exit=True)
    yield
    faulthandler.cancel_dump_traceback_later()


@pytest.fixture
def serve():
    servers = []

    def _serve(emulator, pty=False):
        srv = EmulatorServer(emulator)
        servers.append(srv)
        return srv.serve_pty() if pty else srv.serve_tcp_resource()

    yield _serve
    for s in servers:
        s.stop()


def armed_bench(cfg_path, **options):
    """Arm a reviewed config (as a person would) and build its Bench, with option overrides (e.g. a shorter timeout)."""
    # A person reviews the config between `connect` and arming. Without that pause, the new Bench's first command
    # can reach a pacing-sensitive device (the SPD3303X) < 20 ms after connect's last one: Labframe paces per
    # transport object, not per device, so a fresh connection starts unpaced.
    time.sleep(0.06)
    arm(cfg_path, by="human:test")
    data = yaml.safe_load(cfg_path.read_text())
    for inst in data["instruments"].values():
        inst["options"].update(options)
    return Bench.from_config(data, store=data["store"])


def wait_for(cond, timeout=2.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if cond():
            return True
        time.sleep(0.005)
    return cond()


def run_connect(emu, resource, tmp_path, name, **kw):
    cfg = tmp_path / f"{name}.yaml"
    out = connect(resource, cfg, name=name, store=str(tmp_path / "store"), **kw)
    return cfg, out


def test_every_emulator_matches_its_profile():
    for profile_id, cls in EMULATORS.items():
        prof = get_profile(profile_id)
        from labframe.profiles import match_profile

        assert match_profile(cls.idn)["id"] == profile_id == prof["id"]


# --- connect: identify, match, probe read-only -----------------------------------------------------


@pytest.mark.parametrize(
    "make",
    [lambda: SiglentSPD3303X(load_ohm=10.0), lambda: RigolDP832(load_ohm=50.0), lambda: Keysight34461A(source=1.2345)],
    ids=["siglent", "rigol", "keysight"],
)
def test_connect_selects_the_profile_and_probes_with_queries_only(make, serve, tmp_path):
    emu = make()
    resource = serve(emu)
    cfg, out = run_connect(emu, resource, tmp_path, "dev")
    assert out["profile"] == emu.profile_id
    assert out["identity"]["idn"] == emu.idn
    assert not out["probe"]["errors"], out["probe"]
    assert out["probe"]["readings"]
    if emu.profile_id == "rigol-dp800":  # a DP832 powers up with a 3 A current limit (Table 2-1): flagged, not changed
        assert out["probe"]["outside_envelope"] == [{"setting": "current_limit_a", "current": 3.0, "minimum": 0.0, "maximum": 0.5}]
        assert emu.ch[1].iset == 3.0
    else:
        assert out["probe"]["outside_envelope"] == []
    assert emu.writes == [], f"connect must only query, but the instrument received {emu.writes}"
    assert emu.dropped == [] and emu.errors == []
    data = yaml.safe_load(cfg.read_text())
    assert data["armed"] is False
    if data["instruments"]["dev"].get("twin"):
        assert out["dry_run"]["ran"] and out["dry_run"]["ok"]


# --- Siglent SPD3303X --------------------------------------------------------------------------------


def test_siglent_set_and_read_through_the_bench_cv_and_cc(serve, tmp_path):
    emu = SiglentSPD3303X(load_ohm=10.0)
    cfg, _ = run_connect(emu, serve(emu), tmp_path, "psu")
    bench = armed_bench(cfg)
    try:
        bench.set("psu", "current_limit_a", 0.2, actor="human:test")
        bench.set("psu", "voltage_v", 1.0, actor="human:test")
        bench.set("psu", "output", 1, actor="human:test")
        assert bench.read("psu") == pytest.approx({"voltage_v": 1.0, "current_a": 0.1})  # CV: 1 V into 10 ohm
        bench.set("psu", "voltage_v", 3.0, actor="human:test")
        assert bench.read("psu") == pytest.approx({"voltage_v": 2.0, "current_a": 0.2})  # CC: the 0.2 A limit holds
        assert emu.ch[1].operating_point()[2] == "CC"
        assert emu.dropped == []  # the profile's 50 ms pacing keeps every command

        before = list(emu.log)
        with pytest.raises(SafetyError):
            bench.set("psu", "voltage_v", 6.0, actor="human:test")  # the profile's envelope stops at 5 V
        with pytest.raises(SafetyError):
            bench.set("psu", "current_limit_a", 0.9, actor="human:test")
        assert emu.log == before  # refusals never reach the instrument
        assert emu.ch[1].vset == 3.0
    finally:
        bench.close()


@pytest.mark.parametrize("mode,expected", [("ignore", 3.0), ("clamp", 32.0)])
def test_readback_catches_a_device_that_ignores_or_clamps_a_setpoint(mode, expected, serve, tmp_path):
    emu = SiglentSPD3303X(load_ohm=1000.0, out_of_range=mode)
    # A person widened the envelope past what the device can do (40 V > its 32 V maximum).
    cfg, _ = run_connect(emu, serve(emu), tmp_path, "psu", envelope={"voltage_v": {"maximum": 40.0, "max_step": 50.0, "approval_above": 39.0}})
    bench = armed_bench(cfg)
    try:
        bench.set("psu", "voltage_v", 3.0, actor="human:test")
        with pytest.raises(InstrumentFault) as err:
            bench.set("psu", "voltage_v", 35.0, actor="human:test")
        assert "device reports" in str(err.value)
        assert emu.ch[1].vset == expected  # what the device really did
        assert "psu" in bench.faults
    finally:
        bench.close()


def test_siglent_pacing_quirk_is_handled_by_the_profile_and_fails_without_it(serve, tmp_path):
    emu = SiglentSPD3303X(load_ohm=10.0)
    cfg, _ = run_connect(emu, serve(emu), tmp_path, "psu")
    assert yaml.safe_load(cfg.read_text())["instruments"]["psu"]["options"]["min_interval_s"] == 0.05

    # As shipped: back-to-back set, set, read; nothing is lost.
    bench = armed_bench(cfg, timeout_ms=300)
    try:
        bench.set("psu", "voltage_v", 1.0, actor="human:test")
        bench.set("psu", "output", 1, actor="human:test")
        bench.read("psu")
        assert emu.dropped == [] and emu.ch[1].output == 1
        bench.set("psu", "output", 0, actor="human:test")
    finally:
        bench.close()

    # Without the profile's pacing, the supply loses commands sent right after the previous one.
    emu.clear_log()
    bench = armed_bench(cfg, timeout_ms=300, min_interval_s=0.0)
    try:
        with pytest.raises(InstrumentFault) as err:  # the setpoint write is lost; the read-back catches it
            bench.set("psu", "voltage_v", 2.0, actor="human:test")
        assert "device reports '1.000'" in str(err.value)
        assert "CH1:VOLT 2.000" in emu.dropped and emu.ch[1].vset == 1.0

        # SYST:STAT? bit 4 catches a lost output command too.
        from labframe.scpi import WriteNotConfirmed

        inst = bench.instrument("psu")
        inst.apply("voltage_v", 1.0)
        with pytest.raises(WriteNotConfirmed):
            inst.apply("output", 1.0)
        assert wait_for(lambda: "OUTP CH1,ON" in [r.line for r in emu.log])  # writes are unacknowledged: give it a moment
        assert "OUTP CH1,ON" in emu.dropped
        assert emu.ch[1].output == 0
        assert inst.current_settings()["output"] == 0.0
    finally:
        bench.close()


# --- Rigol DP832 -----------------------------------------------------------------------------------


def test_rigol_set_read_and_device_side_refusal(serve, tmp_path):
    emu = RigolDP832(load_ohm=50.0)
    resource = serve(emu)
    cfg, _ = run_connect(emu, resource, tmp_path, "psu", envelope={"voltage_v": {"maximum": 40.0, "max_step": 50.0, "approval_above": 39.0}})
    bench = armed_bench(cfg)
    try:
        bench.set("psu", "current_limit_a", 0.05, actor="human:test")
        bench.set("psu", "voltage_v", 2.0, actor="human:test")
        bench.set("psu", "output", 1, actor="human:test")
        assert bench.read("psu") == pytest.approx({"voltage_v": 2.0, "current_a": 0.04})
        bench.set("psu", "voltage_v", 4.0, actor="human:test")  # 80 mA wanted, 50 mA limit: CC
        assert bench.read("psu") == pytest.approx({"voltage_v": 2.5, "current_a": 0.05})
        before = len(emu.log)
        with pytest.raises(SafetyError):
            bench.set("psu", "current_limit_a", 0.6, actor="human:test")
        assert len(emu.log) == before
        with pytest.raises(InstrumentFault):  # 35 V: the DP832 refuses (-222) and keeps 4 V; the read-back catches it
            bench.set("psu", "voltage_v", 35.0, actor="human:test")
        assert emu.ch[1].vset == 4.0 and emu.errors == [(-222, "Data out of range")]
    finally:
        bench.close()
    t = SocketTransport("127.0.0.1", int(resource.rsplit(":", 1)[1]), timeout_s=1.0)
    try:
        assert t.query(":APPL? CH1") == "CH1:30V/3A,4.000,0.050"
        assert t.query(":SYST:ERR?") == '-222,"Data out of range"'
        assert t.query(":SYST:ERR?") == '0,"No error"'
    finally:
        t.close()


def test_rigol_over_rs232(serve, tmp_path):
    pytest.importorskip("serial")
    emu = RigolDP832(load_ohm=50.0)
    port = serve(emu, pty=True)
    cfg, out = run_connect(emu, port, tmp_path, "psu", baudrate=9600)
    assert out["profile"] == "rigol-dp800" and not out["probe"]["errors"] and emu.writes == []
    assert yaml.safe_load(cfg.read_text())["instruments"]["psu"]["options"]["baudrate"] == 9600


# --- Keithley 2400 -----------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def keithley_connected(tmp_path_factory):
    """`labframe connect` against a 2400 as it powers up (output off), once for the module (the probe waits out its timeouts)."""
    tmp = tmp_path_factory.mktemp("k2400")
    emu = Keithley2400(load_ohm=1000.0)
    srv = EmulatorServer(emu)
    resource = srv.serve_tcp_resource()
    t0 = time.monotonic()
    try:
        cfg, out = run_connect(emu, resource, tmp, "smu")
    finally:
        srv.stop()
    return {"emu": emu, "cfg": cfg, "out": out, "elapsed": time.monotonic() - t0, "tmp": tmp}


def keithley_bench(keithley_connected, serve, tmp_path, emu, **options):
    data = yaml.safe_load(keithley_connected["cfg"].read_text())
    data["instruments"]["smu"]["options"]["resource"] = serve(emu)
    cfg = tmp_path / "smu.yaml"
    data["store"] = str(tmp_path / "store")
    cfg.write_text(yaml.safe_dump(data))
    return armed_bench(cfg, **options)


def test_keithley_connect_with_the_output_off(keithley_connected):
    emu, out = keithley_connected["emu"], keithley_connected["out"]
    assert out["profile"] == "keithley-2400"
    # Labframe gap: the probe sends the profile's init commands, which are writes (configuration, not output),
    # and sends them again after the timed-out :READ? (init is re-sent after any transport error).
    init = get_profile("keithley-2400")["init"]
    assert emu.writes[:3] == init and set(emu.writes) == set(init)
    assert not any(w.upper().startswith((":OUTP", ":SOUR:VOLT", ":SOUR:CURR", ":SENS:CURR:PROT")) for w in emu.writes)
    # The 2400 can't measure with its output off: :READ? -> +803 and no reply. Labframe asks the error queue
    # and reports the refusal (not a dead link).
    assert any("803" in e for e in out["probe"]["errors"]), out["probe"]
    assert ":READ?" in emu.queries and "SYST:ERR?" in emu.queries
    assert out["probe"]["current_settings"] == pytest.approx({"voltage_v": 0.0, "compliance_a": 105e-6, "output": 0.0})
    assert emu.output == 0 and emu.volt_level == 0.0


def test_keithley_source_measure_with_real_compliance(keithley_connected, serve, tmp_path):
    emu = Keithley2400(load_ohm=1000.0)
    bench = keithley_bench(keithley_connected, serve, tmp_path, emu)
    try:
        bench.set("smu", "compliance_a", 1e-3, actor="human:test")
        bench.set("smu", "voltage_v", 0.5, actor="human:test")
        bench.set("smu", "output", 1, actor="human:test")
        assert bench.read("smu")["current_a"] == pytest.approx(5e-4)  # 0.5 V / 1 kohm
        emu.load_ohm = 100.0  # the DUT's resistance drops: 0.5 V would draw 5 mA
        assert bench.read("smu")["current_a"] == pytest.approx(1e-3)  # held at compliance
        assert emu.handle(":SENS:CURR:PROT:TRIP?") == "1"

        before = len(emu.log)
        with pytest.raises(SafetyError):
            bench.set("smu", "voltage_v", 1.5, actor="human:test")  # envelope: +-1 V
        with pytest.raises(SafetyError):
            bench.set("smu", "compliance_a", 0.05, actor="human:test")  # envelope: <= 20 mA
        assert len(emu.log) == before and emu.volt_level == 0.5

        bench.set("smu", "compliance_a", 5.5e-6, actor="human:test")  # small compliance values keep their digits
        assert emu.curr_prot == pytest.approx(5.5e-6, rel=1e-6)
    finally:
        bench.close()


def test_keithley_read_with_output_off_is_a_clean_refusal(keithley_connected, serve, tmp_path):
    """A query the instrument refuses (no reply, error queued) is reported as a refusal, not a dead link."""
    from labframe.scpi import InstrumentRefused

    emu = Keithley2400(load_ohm=1000.0)
    bench = keithley_bench(keithley_connected, serve, tmp_path, emu, timeout_ms=300, retries=0)
    try:
        t0 = time.monotonic()
        with pytest.raises(InstrumentRefused, match="803"):
            bench.read("smu")
        assert time.monotonic() - t0 < 2
        assert "smu" not in bench.faults  # the healthy instrument isn't faulted or safe-stated
    finally:
        bench.close()


def test_keithley_over_rs232_needs_its_baud_rate_and_terminator(serve, tmp_path):
    pytest.importorskip("serial")
    # As shipped, the 2400's RS-232 terminator is CR: Labframe's LF-terminated *IDN? never completes.
    k_cr = Keithley2400()
    assert identify(serve(k_cr, pty=True), baudrate=9600, timeout_s=0.3)["error"]
    # Set to LF on the front panel; identify tries 115200 then 9600 baud on serial ports, and finds it.
    k_lf = Keithley2400(serial_terminator="\n")
    port = serve(k_lf, pty=True)
    auto = identify(port, timeout_s=0.3)
    assert auto["profile"] == "keithley-2400" and auto["baudrate"] == 9600
    ident = identify(port, baudrate=9600, timeout_s=0.5)
    assert ident["profile"] == "keithley-2400"
    data = copy.deepcopy(get_profile("keithley-2400"))
    assert data["transport"]["baudrate"] == 9600  # the profile carries it, so the bench opens the port right


# --- Keysight 34461A -------------------------------------------------------------------------------


def test_keysight_dmm_reads_what_the_supply_outputs(serve, tmp_path):
    psu = SiglentSPD3303X(load_ohm=100.0)
    dmm = Keysight34461A(source=lambda: psu.output_voltage(1))
    psu_cfg, _ = run_connect(psu, serve(psu), tmp_path, "psu")
    dmm_cfg, out = run_connect(dmm, serve(dmm), tmp_path, "dmm")
    assert out["profile"] == "keysight-344xx" and dmm.writes == []
    assert out["probe"]["readings"][0] == {"voltage_v": 0.0}
    psu_bench = armed_bench(psu_cfg)
    dmm_bench = armed_bench(dmm_cfg)
    try:
        psu_bench.set("psu", "current_limit_a", 0.1, actor="human:test")
        psu_bench.set("psu", "voltage_v", 1.5, actor="human:test")
        psu_bench.set("psu", "output", 1, actor="human:test")
        assert dmm_bench.read("dmm")["voltage_v"] == pytest.approx(1.5)  # 15 mA into 100 ohm: CV
        assert dmm.queries[-1] == "MEAS:VOLT:DC?"
        with pytest.raises(KeyError):  # a read-only profile: nothing to set
            dmm_bench.set("dmm", "voltage_v", 1.0, actor="human:test")
        assert dmm.writes == []
    finally:
        psu_bench.close()
        dmm_bench.close()


def test_output_enable_checks_live_setpoints_and_approval(serve, tmp_path, monkeypatch):
    from labframe.bench import ApprovalRequired

    emu = RigolDP832()
    cfg, _ = run_connect(emu, serve(emu), tmp_path, "psu")
    bench = armed_bench(cfg)
    inst = bench.instrument("psu")
    try:
        # Factory limit is 3 A. A valid output bit alone is insufficient.
        with pytest.raises(SafetyError, match="current_limit_a"):
            bench.set("psu", "output", 1, actor="agent:x")
        bench.set("psu", "current_limit_a", 0.1)
        inst.write(":SOUR1:VOLT 4.5")  # another controller, invisible to the cache
        with pytest.raises(ApprovalRequired):
            bench.set("psu", "output", 1, actor="agent:x")
        approval, = bench.approvals()
        assert approval["setting"] == "voltage_v" and approval["value"] == 4.5
        assert not emu.ch[1].output
        bench.approve(approval["id"])
        bench.set("psu", "output", 1, actor="agent:x")
        assert emu.ch[1].output
        bench.set("psu", "output", 0, actor="agent:x")
        monkeypatch.setattr(inst, "query", lambda _: "bad reply 0")
        with pytest.raises(SafetyError, match="reliable readback"):
            bench.set("psu", "output", 1, actor="agent:x")
        assert not emu.ch[1].output
    finally:
        bench.close()
