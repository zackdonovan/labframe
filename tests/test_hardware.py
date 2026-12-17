"""The real transport stack (sockets, pyserial, VISA) against fake instruments, including pulled cables."""

import time

import pytest
import yaml

from labframe import Bench, SafetyError
from labframe.agent.tools import ToolDispatcher
from labframe.bench import InstrumentFault
from labframe.cli import main
from labframe.hardware import arm, connect, identify, scan
from labframe.profiles import load_profiles, match_profile
from labframe.scpi import ScpiInstrument
from labframe.sim import SimClock, ThermalStage
from labframe.testing.fake_scpi import FakeScpiServer
from labframe.transport import DeviceDisconnected, SerialTransport, SocketTransport, open_transport, parse_resource


@pytest.fixture
def server():
    srv = FakeScpiServer()
    srv.serve_tcp()
    yield srv
    srv.stop()


def tcp(srv, **kw):
    kw.setdefault("timeout_s", 0.3)
    kw.setdefault("retry_delay_s", 0.01)
    return SocketTransport("127.0.0.1", srv.port, **kw)


# --- resource strings ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "resource,kind,opts",
    [
        ("tcp://10.0.0.5:5025", "tcp", {"host": "10.0.0.5", "port": 5025}),
        ("TCPIP0::10.0.0.5::5025::SOCKET", "tcp", {"host": "10.0.0.5", "port": 5025}),
        ("serial:///dev/ttyACM0?baud=9600", "serial", {"port": "/dev/ttyACM0", "baudrate": 9600}),
        ("ASRL/dev/ttyUSB0::INSTR", "serial", {"port": "/dev/ttyUSB0"}),
        ("COM3", "serial", {"port": "COM3"}),
        ("/dev/cu.usbmodem1101", "serial", {"port": "/dev/cu.usbmodem1101"}),
        ("USB0::0x1AB1::0x0E11::DP8C1234::INSTR", "visa", {"resource": "USB0::0x1AB1::0x0E11::DP8C1234::INSTR"}),
        ("GPIB0::24::INSTR", "visa", {"resource": "GPIB0::24::INSTR"}),
        ("TCPIP0::10.0.0.5::inst0::INSTR", "visa", {"resource": "TCPIP0::10.0.0.5::inst0::INSTR"}),
    ],
)
def test_parse_resource(resource, kind, opts):
    assert parse_resource(resource) == (kind, opts)


def test_explicit_backend_forces_visa():
    assert type(open_transport("TCPIP0::1.2.3.4::5025::SOCKET", backend="x.yaml@sim")).__name__ == "VisaTransport"


# --- socket transport robustness -------------------------------------------------------------------


def test_query_write_roundtrip(server):
    t = tcp(server)
    assert t.identify() == "FAKECO,PSU-1,SN001,1.0"
    t.write("VOLT 2.5")
    assert t.query("VOLT?") == "2.5000"
    t.close()


def test_partial_replies_are_reassembled(server):
    server.faults.partial = True
    assert tcp(server).query("*IDN?") == "FAKECO,PSU-1,SN001,1.0"


def test_lost_reply_is_retried(server):
    server.faults.drop_next_reply = True
    t = tcp(server)
    assert t.query("*IDN?").startswith("FAKECO")
    assert t.stats["timeouts"] == 1 and t.stats["retries"] == 1


def test_connection_dropped_by_device_reconnects(server):
    t = tcp(server)
    t.query("*IDN?")
    server.faults.disconnect_after = 0  # the next command kills the connection
    assert t.query("VOLT?") == "0.0000"
    assert server.connections == 2 and t.stats["reconnects"] >= 1


def test_slow_device_times_out_cleanly(server):
    server.faults.delay_s = 1.0
    t = tcp(server, timeout_s=0.2, retries=1)
    start = time.monotonic()
    with pytest.raises(DeviceDisconnected, match="no reply"):
        t.query("*IDN?")
    assert time.monotonic() - start < 2.5


def test_pulled_cable_raises_device_disconnected(server):
    t = tcp(server, retries=1)
    t.query("*IDN?")
    server.pull_cable()
    with pytest.raises(DeviceDisconnected):
        t.query("*IDN?")
    with pytest.raises(DeviceDisconnected):
        t.write("VOLT 1")
    server.plug_in()
    assert t.query("*IDN?").startswith("FAKECO")  # it comes back by itself


def test_rate_limit(server):
    t = tcp(server, min_interval_s=0.05)
    start = time.monotonic()
    for _ in range(5):
        t.query("VOLT?")
    assert time.monotonic() - start >= 0.2


def test_garbage_reply_does_not_crash(server):
    server.faults.garbage_next = True
    assert "?" in tcp(server).query("*IDN?")


# --- serial (pyserial over a pseudo-terminal) ---------------------------------------------------------


def test_serial_transport_over_pty():
    pytest.importorskip("serial")
    srv = FakeScpiServer()
    path = srv.serve_pty()
    try:
        t = SerialTransport(path, 115200, timeout_s=0.5, retry_delay_s=0.01)
        assert t.identify().startswith("FAKECO")
        t.write("VOLT 1.25")
        assert t.query("VOLT?") == "1.2500"
        srv.pull_cable()  # the device goes silent
        with pytest.raises(DeviceDisconnected):
            t.query("VOLT?")
        srv.plug_in()
        assert t.query("VOLT?") == "1.2500"
        t.close()
    finally:
        srv.stop()


# --- profiles, scan, connect, arm ----------------------------------------------------------------------


def test_profiles_load_and_match():
    ids = [p["id"] for p in load_profiles()]
    assert ids[-1] == "generic-scpi" and "labframe-pico-rig" in ids
    assert match_profile("Siglent Technologies,SPD3303X-E,SPD3X123,1.01")["id"] == "siglent-spd3303"
    assert match_profile("LABFRAME,PICO-RIG,E6614C30,0.1.0")["id"] == "labframe-pico-rig"
    assert match_profile("ACME,THING,1,1")["id"] == "generic-scpi"
    for p in load_profiles():  # every profile builds a valid instrument
        from labframe.hardware import instrument_spec

        ScpiInstrument("x", **instrument_spec(p, "tcp://127.0.0.1:1")["options"])


def test_scan_and_identify(server):
    found = scan(serial=False, visa=False, extra=[f"tcp://127.0.0.1:{server.port}"], timeout_s=0.5)
    assert found[0]["idn"].startswith("FAKECO") and found[0]["profile"] == "fakeco-psu"
    assert identify("tcp://127.0.0.1:1", timeout_s=0.2)["error"]


def test_scan_lan_finds_socket(server):
    found = scan(serial=False, visa=False, lan=[f"127.0.0.1:{server.port}"], timeout_s=0.5)
    assert [d["profile"] for d in found] == ["fakeco-psu"]


def test_connect_writes_disarmed_config_and_never_writes_to_device(server, tmp_path):
    cfg = tmp_path / "bench.yaml"
    out = connect(f"tcp://127.0.0.1:{server.port}", cfg, name="psu", store=str(tmp_path / "s"), envelope={"voltage_v": {"maximum": 3.0}})
    assert out["profile"] == "fakeco-psu" and not out["probe"]["errors"] and out["dry_run"]["ok"]
    written = [c for c in server.device.log if not c.endswith("?")]
    assert written == [], f"connect must only query, but sent {written}"
    data = yaml.safe_load(cfg.read_text())
    assert data["armed"] is False
    assert data["instruments"]["psu"]["options"]["settings"]["voltage_v"]["maximum"] == 3.0
    assert "Review the envelope" in cfg.read_text()

    bench = Bench.from_config(cfg)
    with pytest.raises(SafetyError) as exc:
        bench.set("psu", "voltage_v", 1.0, actor="human:test")
    assert exc.value.rule == "not_armed"
    assert bench.read("psu") == {"voltage_v": 0.0, "current_a": 0.0}  # reading works while disarmed
    bench.close()

    arm(cfg, by="human:test")
    assert "armed by human:test" in cfg.read_text()
    bench = Bench.from_config(cfg)
    bench.set("psu", "voltage_v", 1.5, actor="human:test")
    bench.set("psu", "output", 1, actor="human:test")
    assert server.device.volt == 1.5 and server.device.output == 1
    assert bench.read("psu")["current_a"] == pytest.approx(0.15)
    with pytest.raises(SafetyError):
        bench.set("psu", "voltage_v", 4.0, actor="human:test")  # beyond the overridden 3 V maximum
    bench.close()


def test_connect_flags_settings_already_outside_envelope(server, tmp_path):
    server.device.volt = 4.5
    out = connect(f"tcp://127.0.0.1:{server.port}", tmp_path / "b.yaml", name="psu", store=str(tmp_path / "s"), envelope={"voltage_v": {"maximum": 3.0}})
    assert out["probe"]["outside_envelope"][0]["setting"] == "voltage_v"


def test_cli_scan_connect_arm(server, tmp_path, capsys):
    res = f"tcp://127.0.0.1:{server.port}"
    assert main(["scan", "--no-serial", "--no-visa", res]) == 0
    assert "fakeco-psu" in capsys.readouterr().out
    cfg = str(tmp_path / "bench.yaml")
    assert main(["connect", res, "-o", cfg, "--name", "psu", "--store", str(tmp_path / "s"), "--set", "voltage_v.maximum=3"]) == 0
    assert "Dry run      OK" in capsys.readouterr().out
    assert main(["arm", cfg]) == 1  # not interactive and no --yes: refuse
    assert main(["arm", cfg, "--yes"]) == 0


# --- the bench when hardware fails mid-run ------------------------------------------------------------


@pytest.fixture
def hw_bench(server, tmp_path):
    clock = SimClock()
    psu = ScpiInstrument(
        "psu",
        resource=f"tcp://127.0.0.1:{server.port}",
        timeout_ms=300,
        retries=1,
        channels={"current_a": {"query": "MEAS:CURR?"}},
        settings={"voltage_v": {"write": "VOLT {value}", "query": "VOLT?", "minimum": 0, "maximum": 5, "default": 0}},
    )
    stage = ThermalStage("stage", clock=clock)
    b = Bench({"psu": psu, "stage": stage}, tmp_path / "store", clock=clock)
    yield b
    b.close()


def test_cable_pull_mid_run_goes_safe_and_is_recorded(server, hw_bench):
    b = hw_bench
    b.start_run("hold")
    b.set("stage", "setpoint_c", 30, actor="agent:x")
    b.set("psu", "voltage_v", 2.0, actor="agent:x")
    server.pull_cable()
    with pytest.raises(InstrumentFault, match="safe state"):
        b.read("psu", actor="agent:x")
    assert b.instrument("stage").current_settings()["setpoint_c"] == 22.0  # the rest of the bench went safe
    with pytest.raises(SafetyError) as exc:
        b.set("psu", "voltage_v", 1.0, actor="agent:x")
    assert exc.value.rule == "instrument_fault"
    run_id = b.active_run.run_id
    types = [e["type"] for e in b.store.events(run_id)]
    assert "instrument.fault" in types and "action.safe_state" in types
    assert b.end_run().status == "flagged"

    server.plug_in()
    assert b.reconnect("psu", by="human:zack")["reconnected"]
    b.set("psu", "voltage_v", 1.0, actor="agent:x")
    assert server.device.volt == 1.0
    assert b.store.verify(run_id)["ok"]


def test_fault_reaches_agents_as_structured_error(server, hw_bench):
    d = ToolDispatcher(hw_bench)
    server.pull_cable()
    out = d.call("read_instrument", {"name": "psu"})
    assert out["error_type"] == "instrument_fault" and "reconnect" in out["hint"]
    assert any(a["type"] == "instrument_fault" for a in d.call("get_alerts")["result"]["alerts"])


def test_write_failure_is_a_fault_too(server, hw_bench):
    server.pull_cable()
    with pytest.raises(InstrumentFault):
        hw_bench.set("psu", "voltage_v", 1.0, actor="human:x")
    assert "psu" in hw_bench.faults


def test_heartbeat_notices_a_pulled_cable(server, hw_bench):
    hw_bench.heartbeat = {"psu": 0.2}
    assert hw_bench.start_heartbeat()
    time.sleep(0.5)
    server.pull_cable()
    deadline = time.monotonic() + 5
    while "psu" not in hw_bench.faults and time.monotonic() < deadline:
        time.sleep(0.1)
    hw_bench.stop_heartbeat()
    assert "psu" in hw_bench.faults


def test_init_commands_resent_after_reconnect(server):
    psu = ScpiInstrument("psu", resource=f"tcp://127.0.0.1:{server.port}", timeout_ms=300, retries=1, init=["OUTP 0"], channels={"v": {"query": "VOLT?"}})
    psu.read()
    server.pull_cable()
    with pytest.raises(OSError):
        psu.read()
    server.plug_in()
    psu.reconnect()
    psu.read()
    assert server.device.log.count("OUTP 0") == 2


def test_reconnect_endpoint_is_for_people(server, hw_bench):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from labframe.server import create_app

    client = TestClient(create_app(hw_bench, operator_token="op-secret"))
    op = {"Authorization": "Bearer op-secret"}  # reconnecting is an operator action
    server.pull_cable()
    with pytest.raises(InstrumentFault):
        hw_bench.read("psu")
    assert client.post("/api/instruments/psu/reconnect", json={"by": "human:zack"}).status_code == 401  # no operator token
    assert client.post("/api/instruments/psu/reconnect", json={"by": "agent:x"}, headers=op).status_code == 403
    assert client.post("/api/instruments/psu/reconnect", json={"by": "human:zack"}, headers=op).status_code == 503  # still unplugged
    server.plug_in()
    r = client.post("/api/instruments/psu/reconnect", json={"by": "human:zack"}, headers=op)
    assert r.status_code == 200 and r.json()["reconnected"]
