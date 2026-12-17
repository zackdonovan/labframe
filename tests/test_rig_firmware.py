"""The rig firmware's protocol (pure logic), its Pico entry point, and the virtual rig end to end."""

from __future__ import annotations

import io
import os
import runpy
import socket
import sys
import time
import types
from pathlib import Path

import pytest

from labframe.rigs.labframe_rig import VERSION, Rig
from labframe.rigs.pico_sim import PicoSim, SimRigHardware, serve_pty, serve_tcp

ROOT = Path(__file__).resolve().parents[1]
FIRMWARE = ROOT / "firmware" / "pico"
needs_pty = pytest.mark.skipif(not hasattr(os, "openpty"), reason="needs POSIX pseudo-terminals")


class FakeHW:
    def __init__(self, temp_c: float = 25.0):
        self.volts = {0: 0.5 + temp_c / 100, 1: 1.234, 2: 0.0}
        self.internal = 27.5
        self.pwm_history: list[float] = []

    def set_temp(self, temp_c: float) -> None:
        self.volts[0] = 0.5 + temp_c / 100

    def read_adc_volts(self, ch):
        return self.volts[ch]

    def read_internal_temp(self):
        return self.internal

    def set_pwm(self, duty):
        self.pwm_history.append(duty)

    def unique_id(self):
        return "E6614C311B4A5B2F"

    @property
    def pwm(self) -> float:
        return self.pwm_history[-1]


class FakeClock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


@pytest.fixture
def rig():
    hw, clock = FakeHW(), FakeClock()
    return Rig(hw, clock)


def errors(rig: Rig) -> list[str]:
    out = []
    while True:
        e = rig.handle("SYST:ERR?")
        if e == '0,"No error"':
            return out
        out.append(e)


# --- protocol on the pure Rig ------------------------------------------------------------


def test_idn_and_boot_state(rig):
    assert rig.handle("*IDN?") == f"LABFRAME,PICO-RIG,E6614C311B4A5B2F,{VERSION}"
    assert rig.hw.pwm == 0.0  # heater off at boot
    assert rig.handle("SOUR:PWM?") == "0.0000"
    assert rig.handle("SOUR:PWM:LIM?") == "0.6000"
    assert rig.handle("SYST:WDOG?") == "5.0"
    assert rig.handle("TEMP:LIM?") == "60.00"
    assert rig.handle("SYST:ERR?") == '0,"No error"'


def test_measurements(rig):
    assert rig.handle("MEAS:TEMP?") == "25.00"
    rig.hw.set_temp(31.234)
    assert rig.handle("MEAS:TEMP?") == "31.23"
    assert rig.handle("MEAS:TEMP:INT?") == "27.50"
    assert rig.handle("MEAS:VOLT? 0") == "0.812"
    assert rig.handle("MEAS:VOLT? 1") == "1.234"
    assert rig.handle("MEAS:VOLT? 2") == "0.000"
    assert rig.handle("MEAS:VOLT?") == "0.812"  # channel defaults to 0
    assert errors(rig) == []


@pytest.mark.parametrize("arg", ["3", "-1", "x", "1.5"])
def test_bad_adc_channel_is_silent_and_queues_224(rig, arg):
    assert rig.handle(f"MEAS:VOLT? {arg}") is None
    assert errors(rig) == ['-224,"Illegal parameter value"']


def test_pwm_set_query_and_clamp(rig):
    assert rig.handle("SOUR:PWM 0.25") is None  # writes are silent
    assert rig.handle("SOUR:PWM?") == "0.2500"
    assert rig.hw.pwm == 0.25
    assert errors(rig) == []

    rig.handle("SOUR:PWM 0.9")  # above the 0.6 cap: clamped and -222
    assert rig.handle("SOUR:PWM?") == "0.6000"
    assert rig.hw.pwm == 0.6
    assert errors(rig) == ['-222,"Data out of range"']

    rig.handle("SOUR:PWM 0.6")  # exactly at the cap is fine
    assert errors(rig) == []

    rig.handle("SOUR:PWM -0.1")
    assert rig.handle("SOUR:PWM?") == "0.0000"
    assert errors(rig) == ['-222,"Data out of range"']


@pytest.mark.parametrize("arg", ["", "abc", "nan", "inf", "0.5V"])
def test_pwm_bad_parameter_leaves_duty_unchanged(rig, arg):
    rig.handle("SOUR:PWM 0.3")
    rig.handle(f"SOUR:PWM {arg}")
    assert rig.handle("SOUR:PWM?") == "0.3000"
    assert errors(rig) == ['-224,"Illegal parameter value"']


def test_pwm_limit(rig):
    rig.handle("SOUR:PWM:LIM 0.9")
    assert rig.handle("SOUR:PWM:LIM?") == "0.9000"
    rig.handle("SOUR:PWM 0.8")
    assert rig.handle("SOUR:PWM?") == "0.8000"
    rig.handle("SOUR:PWM:LIM 0.5")  # lowering the cap below the duty lowers the duty
    assert rig.handle("SOUR:PWM?") == "0.5000"
    assert rig.hw.pwm == 0.5
    rig.handle("SOUR:PWM:LIM 1.5")  # outside 0..1: rejected
    assert rig.handle("SOUR:PWM:LIM?") == "0.5000"
    assert errors(rig) == ['-222,"Data out of range"']


def test_watchdog_settings(rig):
    rig.handle("SYST:WDOG 2")
    assert rig.handle("SYST:WDOG?") == "2.0"
    rig.handle("SYST:WDOG 0.5")
    rig.handle("SYST:WDOG 61")
    assert rig.handle("SYST:WDOG?") == "2.0"
    assert errors(rig) == ['-222,"Data out of range"'] * 2


def test_watchdog_trips_without_host_contact(rig):
    clock = rig.clock
    rig.handle("SOUR:PWM 0.5")
    clock.t += 4.9
    rig.tick()
    assert rig.pwm == 0.5
    clock.t += 0.2
    rig.tick()
    assert rig.pwm == 0.0
    assert rig.hw.pwm == 0.0
    assert errors(rig) == ['-300,"Watchdog: no host contact"']
    clock.t += 100  # trips once, not repeatedly
    rig.tick()
    assert errors(rig) == []


def test_any_command_feeds_the_watchdog(rig):
    clock = rig.clock
    rig.handle("SYST:WDOG 1")
    rig.handle("SOUR:PWM 0.5")
    for _ in range(10):
        clock.t += 0.9
        rig.handle("MEAS:TEMP?")
        rig.tick()
    assert rig.pwm == 0.5
    clock.t += 0.9
    rig.handle("")  # blank lines are not host contact
    clock.t += 0.2
    rig.tick()
    assert rig.pwm == 0.0


def test_watchdog_idle_when_pwm_is_zero(rig):
    rig.clock.t += 1000
    rig.tick()
    assert errors(rig) == []


def test_over_temperature_cutoff_and_rearm_rule(rig):
    hw = rig.hw
    rig.handle("TEMP:LIM 50")
    assert rig.handle("TEMP:LIM?") == "50.00"
    rig.handle("SOUR:PWM 0.5")
    hw.set_temp(50.0)
    rig.tick()
    assert rig.pwm == 0.5  # at the limit is fine; above it is not
    hw.set_temp(50.5)
    rig.tick()
    assert rig.pwm == 0.0 and hw.pwm == 0.0
    assert errors(rig) == ['-301,"Over temperature"']
    rig.tick()
    assert errors(rig) == []  # queued once per trip

    hw.set_temp(47.0)  # cooled, but not 5 C below the limit: stays off
    rig.handle("SOUR:PWM 0.3")
    assert rig.pwm == 0.0
    assert errors(rig) == ['-301,"Over temperature"']

    hw.set_temp(45.0)  # 5 C below: stays off until a new SOUR:PWM...
    rig.tick()
    assert rig.pwm == 0.0
    rig.handle("SOUR:PWM 0.3")  # ...which re-arms
    assert rig.pwm == 0.3
    assert errors(rig) == []


def test_over_temperature_trips_even_with_heater_off(rig):
    rig.hw.set_temp(70)
    rig.tick()
    assert errors(rig) == ['-301,"Over temperature"']


def test_sensor_fault_cuts_heater(rig):
    rig.handle("SOUR:PWM 0.4")
    rig.hw.volts[0] = 0.0  # TMP36 unplugged: reads -50 C
    rig.tick()
    assert rig.pwm == 0.0
    assert errors(rig) == ['-302,"Sensor fault"']
    rig.handle("SOUR:PWM 0.4")
    assert rig.pwm == 0.0
    assert errors(rig) == ['-302,"Sensor fault"']
    rig.hw.set_temp(25)
    rig.handle("SOUR:PWM 0.4")
    assert rig.pwm == 0.4


def test_temp_limit_range(rig):
    rig.handle("TEMP:LIM 150")
    rig.handle("TEMP:LIM -5")
    rig.handle("TEMP:LIM hot")
    assert rig.handle("TEMP:LIM?") == "60.00"
    assert errors(rig) == ['-222,"Data out of range"', '-222,"Data out of range"', '-224,"Illegal parameter value"']


def test_error_queue_fifo_and_overflow(rig):
    assert rig.handle("BOGUS") is None
    assert rig.handle("BOGUS?") is None  # unknown queries do not reply either
    rig.handle("SOUR:PWM 2")
    assert errors(rig) == ['-113,"Undefined header"', '-113,"Undefined header"', '-222,"Data out of range"']
    for _ in range(15):
        rig.handle("NOPE")
    errs = errors(rig)
    assert len(errs) == 10
    assert errs[:9] == ['-113,"Undefined header"'] * 9
    assert errs[9] == '-350,"Queue overflow"'


def test_case_insensitive_and_long_forms(rig):
    assert rig.handle("*idn?").startswith("LABFRAME,PICO-RIG,")
    assert rig.handle("meas:temp?") == "25.00"
    assert rig.handle("Meas:Temp:Int?") == "27.50"
    rig.handle("sour:pwm 0.2")
    assert rig.handle("SOURCE:PWM?") == "0.2000"
    assert rig.handle(":MEASure:TEMPerature?") == "25.00"
    rig.handle("syst:wdog 3")
    assert rig.handle("SYSTem:WATChdog?") == "3.0"
    rig.handle("bogus")
    assert rig.handle("system:error:next?") == '-113,"Undefined header"'
    assert rig.handle("  meas:volt?   1  ") == "1.234"


def test_rst(rig):
    rig.handle("SOUR:PWM:LIM 0.8")
    rig.handle("SOUR:PWM 0.7")
    rig.handle("SYST:WDOG 10")
    rig.handle("BOGUS")
    assert rig.handle("*RST") is None
    assert rig.handle("SOUR:PWM?") == "0.0000"
    assert rig.hw.pwm == 0.0
    assert rig.handle("SYST:WDOG?") == "5.0"
    assert rig.handle("SYST:ERR?") == '0,"No error"'
    assert rig.handle("SOUR:PWM:LIM?") == "0.8000"  # limits are not loosened or reset by *RST


def test_feed_handles_line_endings_and_chunks(rig):
    assert rig.feed("*ID") == []
    assert rig.feed("N?\r\nMEAS:TE") == [f"LABFRAME,PICO-RIG,E6614C311B4A5B2F,{VERSION}"]
    assert rig.feed("MP?\nSOUR:PWM 0.1\nSOUR:PWM?\n") == ["25.00", "0.1000"]
    assert rig.feed("\n\r\n") == []


def test_feed_discards_overlong_lines(rig):
    assert rig.feed("X" * 200) == []
    assert rig.feed("Y" * 200 + "\n*IDN?\n") == [f"LABFRAME,PICO-RIG,E6614C311B4A5B2F,{VERSION}"]
    assert errors(rig) == ['-223,"Too much data"']


def test_firmware_copy_is_identical():
    canonical = ROOT / "labframe" / "rigs" / "labframe_rig.py"
    assert (FIRMWARE / "labframe_rig.py").read_bytes() == canonical.read_bytes(), (
        "firmware/pico/labframe_rig.py must be a byte-identical copy of labframe/rigs/labframe_rig.py: "
        "cp labframe/rigs/labframe_rig.py firmware/pico/labframe_rig.py"
    )


def test_firmware_avoids_cpython_only_features():
    """The shared logic must stay portable: no imports at all, no annotations, no f-string debug specifiers."""
    import ast

    tree = ast.parse((FIRMWARE / "labframe_rig.py").read_text())
    for node in ast.walk(tree):
        assert not isinstance(node, (ast.Import, ast.ImportFrom)), f"line {node.lineno}: firmware logic must not import"
        assert not isinstance(node, ast.AnnAssign), f"line {node.lineno}: no variable annotations"
        if isinstance(node, ast.FunctionDef):
            assert node.returns is None and all(a.annotation is None for a in node.args.args), node.name
    assert "=}" not in (FIRMWARE / "labframe_rig.py").read_text()


# --- the MicroPython entry point, on fake machine/select modules -----------------------


def test_pico_main_loop_with_fake_machine(monkeypatch):
    pwm_duties: list[int] = []

    class FakePWM:
        def __init__(self, pin):
            pass

        def freq(self, hz):
            assert hz == 1000

        def duty_u16(self, d):
            pwm_duties.append(d)

    class FakeADC:
        CORE_TEMP = 4

        def __init__(self, ch):
            self.ch = ch

        def read_u16(self):
            return {26: int(0.75 / 3.3 * 65535), 4: int(0.706 / 3.3 * 65535)}.get(self.ch, 0)

    machine = types.SimpleNamespace(
        PWM=FakePWM, ADC=FakeADC, Pin=lambda n: n, unique_id=lambda: bytes.fromhex("e6614c311b4a5b2f")
    )

    commands = b"*IDN?\r\nMEAS:TEMP?\nSOUR:PWM 0.5\nSOUR:PWM?\nMEAS:TEMP:INT?\n"
    stdin = io.BytesIO(commands)
    empty_polls = [0]

    class FakePoll:
        def register(self, obj, mask):
            pass

        def poll(self, timeout):
            if stdin.tell() < len(commands):
                return [(stdin, 1)]
            empty_polls[0] += 1
            if empty_polls[0] > 5:
                raise KeyboardInterrupt  # stop the firmware loop, as mpremote's Ctrl-C does
            return []

    fake_select = types.SimpleNamespace(poll=FakePoll, POLLIN=1)
    out = io.StringIO()
    monkeypatch.setitem(sys.modules, "machine", machine)
    monkeypatch.setitem(sys.modules, "select", fake_select)
    monkeypatch.setattr(sys, "stdin", types.SimpleNamespace(buffer=stdin))
    monkeypatch.setattr(sys, "stdout", out)
    monkeypatch.syspath_prepend(str(FIRMWARE))
    monkeypatch.delitem(sys.modules, "labframe_rig", raising=False)
    with pytest.raises(KeyboardInterrupt):
        runpy.run_path(str(FIRMWARE / "main.py"), run_name="__main__")
    lines = out.getvalue().split("\n")
    assert lines[0] == f"LABFRAME,PICO-RIG,E6614C311B4A5B2F,{VERSION}"
    assert abs(float(lines[1]) - 25.0) < 0.1
    assert lines[2] == "0.5000"
    assert abs(float(lines[3]) - 27.0) < 0.5
    assert lines[4:] == [""]  # every reply ends in \n, writes are silent, nothing echoed
    assert 32768 in pwm_duties  # SOUR:PWM 0.5 reached the PWM peripheral
    assert pwm_duties[-1] == 0  # leaving the loop switches the heater off


# --- the virtual rig: physics -------------------------------------------------------------


def test_sim_hardware_physics():
    clock = FakeClock()
    hw = SimRigHardware(speed=1.0, clock=clock, seed=1, noise_v=0.0)
    assert abs(hw.temperature_c - 22.0) < 1e-9
    hw.set_pwm(1.0)
    clock.t += 40.0  # one time constant
    hw.sim_time()
    assert abs(hw.temperature_c - (22 + 45 * (1 - 2.718281828**-1))) < 0.01
    hw.advance(1000)
    assert abs(hw.temperature_c - 67.0) < 0.01
    assert abs(hw.read_adc_volts(0) - 1.17) < 0.001  # TMP36: 0.5 V + 10 mV/C, 12-bit quantized
    hw.set_pwm(0.0)
    hw.advance(1000)
    assert abs(hw.temperature_c - 22.0) < 0.01
    hw.sensor_connected = False
    assert hw.read_adc_volts(0) == 0.0


def test_sim_speed_factor():
    clock = FakeClock()
    hw = SimRigHardware(speed=10.0, clock=clock, noise_v=0.0)
    hw.set_pwm(0.5)
    clock.t += 4.0  # 40 simulated seconds
    assert abs(hw.sim_time() - 40.0) < 1e-9
    assert abs(hw.temperature_c - (22 + 22.5 * (1 - 2.718281828**-1))) < 0.01


# --- the virtual rig end to end ------------------------------------------------------------


def _wait_for(predicate, timeout=3.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.02)
    return predicate()


@needs_pty
def test_pyserial_over_pty_heats_up():
    serial = pytest.importorskip("serial")
    sim = PicoSim(speed=50, seed=0)
    path, stop = serve_pty(sim)
    try:
        with serial.Serial(path, 115200, timeout=1) as ser:
            ser.write(b"*IDN?\n")
            assert ser.readline() == f"LABFRAME,PICO-RIG,00000000DEADBEEF,{VERSION}\n".encode()
            ser.write(b"MEAS:TEMP?\r\n")
            t0 = float(ser.readline())
            assert 20 < t0 < 24
            ser.write(b"SOUR:PWM 0.6\n")
            ser.write(b"SOUR:PWM?\n")
            assert ser.readline() == b"0.6000\n"
            time.sleep(1.0)  # 50 simulated seconds, more than one time constant
            ser.write(b"MEAS:TEMP?\n")
            t1 = float(ser.readline())
            assert t1 > t0 + 10, (t0, t1)
            ser.write(b"SYST:ERR?\n")
            assert ser.readline() == b'0,"No error"\n'
    finally:
        stop()
    assert sim.rig.pwm == 0.0  # stopping the sim switches the heater off


@needs_pty
def test_pty_disconnect_looks_like_pulled_cable_and_watchdog_trips(tmp_path):
    serial = pytest.importorskip("serial")
    sim = PicoSim(speed=1)
    link = str(tmp_path / "ttyLABFRAME0")
    path, stop = serve_pty(sim, link=link)
    assert path == link
    try:
        ser = serial.Serial(path, 115200, timeout=1)
        ser.write(b"SYST:WDOG 1\nSOUR:PWM 0.5\nSOUR:PWM?\n")
        assert ser.readline() == b"0.5000\n"
        sim.disconnect()
        with pytest.raises(serial.SerialException):
            ser.write(b"*IDN?\n")
            ser.readline()
        ser.close()
        # The firmware keeps running on its own: with no host, the watchdog makes it safe.
        assert _wait_for(lambda: sim.rig.pwm == 0.0, timeout=3)
        assert sim.command("SYST:ERR?") == '-300,"Watchdog: no host contact"'
        # Plugging it back in: same symlink, new device node.
        sim.reconnect()
        with serial.Serial(link, 115200, timeout=1) as ser2:
            ser2.write(b"*IDN?\n")
            assert ser2.readline().startswith(b"LABFRAME,PICO-RIG,")
    finally:
        stop()
    assert not os.path.lexists(link)


def _client(port: int) -> socket.socket:
    s = socket.create_connection(("127.0.0.1", port), timeout=1)
    return s


def _readline(s: socket.socket) -> bytes:
    buf = b""
    while not buf.endswith(b"\n"):
        chunk = s.recv(1)
        if not chunk:
            break
        buf += chunk
    return buf


def test_tcp_round_trip_and_heating():
    sim = PicoSim(speed=50, seed=0)
    port, stop = serve_tcp(sim=sim)
    try:
        with _client(port) as s:
            s.sendall(b"*IDN?\n")
            assert _readline(s) == f"LABFRAME,PICO-RIG,00000000DEADBEEF,{VERSION}\n".encode()
            s.sendall(b"MEAS:TEMP?\n")
            t0 = float(_readline(s))
            s.sendall(b"SOUR:PWM 0.5\nSOUR:PWM?\n")
            assert _readline(s) == b"0.5000\n"
            time.sleep(0.8)
            s.sendall(b"MEAS:TEMP?\n")
            assert float(_readline(s)) > t0 + 8
    finally:
        stop()


def test_tcp_disconnect_then_new_client():
    sim = PicoSim()
    port, stop = serve_tcp(sim=sim)
    try:
        s = _client(port)
        s.sendall(b"*IDN?\n")
        assert _readline(s).startswith(b"LABFRAME")
        sim.disconnect()
        s.settimeout(2)
        assert s.recv(100) == b""  # the host sees the connection drop
        s.close()
        with _client(port) as s2:
            s2.sendall(b"SOUR:PWM?\n")
            assert _readline(s2) == b"0.0000\n"
    finally:
        stop()


def test_tcp_delay_and_partial_replies():
    sim = PicoSim()
    port, stop = serve_tcp(sim=sim)
    try:
        with _client(port) as s:
            sim.set_partial(True)
            s.sendall(b"*IDN?\n")
            first = s.recv(1024)
            assert not first.endswith(b"\n")  # a reply split across reads
            rest = _readline(s)
            assert (first + rest).startswith(b"LABFRAME,PICO-RIG,") and rest.endswith(b"\n")
            sim.set_partial(False)

            sim.set_delay(0.4)
            s.settimeout(0.1)
            s.sendall(b"SOUR:PWM?\n")
            with pytest.raises(socket.timeout):
                s.recv(100)
            s.settimeout(2)
            assert _readline(s) == b"0.0000\n"
    finally:
        stop()


def test_pyserial_socket_url_reaches_tcp_sim():
    serial = pytest.importorskip("serial")
    sim = PicoSim()
    port, stop = serve_tcp(sim=sim)
    try:
        with serial.serial_for_url(f"socket://127.0.0.1:{port}", timeout=1) as ser:
            ser.write(b"*IDN?\n")
            assert ser.readline().startswith(b"LABFRAME,PICO-RIG,")
    finally:
        stop()


def test_cli_main_rejects_bad_args():
    from labframe.rigs import pico_sim

    with pytest.raises(SystemExit):
        pico_sim.main(["--pty", "--tcp", "5025"])
