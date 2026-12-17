"""End to end: the virtual Pico rig on a pseudo-terminal, driven exactly like a real /dev/ttyACM0."""

import time

import pytest
import yaml

pytest.importorskip("serial")

from labframe import Bench, SafetyError  # noqa: E402
from labframe.bench import InstrumentFault  # noqa: E402
from labframe.hardware import arm, connect, scan  # noqa: E402
from labframe.rigs.pico_sim import PicoSim  # noqa: E402


@pytest.fixture
def rig(tmp_path):
    sim = PicoSim(speed=50.0, seed=1)
    link = str(tmp_path / "ttyPICO")
    path, stop = sim.serve_pty(link=link)
    yield sim, link
    stop()
    sim.close()


def test_scan_connect_arm_heat_and_cable_pull(rig, tmp_path):
    sim, port = rig
    found = scan(serial=False, visa=False, extra=[port], timeout_s=1.0)
    assert found[0]["profile"] == "labframe-pico-rig", found

    cfg = tmp_path / "rig.yaml"
    out = connect(port, cfg, name="rig", store=str(tmp_path / "store"))
    assert not out["probe"]["errors"], out["probe"]
    assert out["dry_run"]["ok"]
    assert 15 < out["probe"]["readings"][-1]["temperature_c"] < 30
    data = yaml.safe_load(cfg.read_text())
    assert data["armed"] is False and data["heartbeat"] == {"rig": 5}

    arm(cfg, by="human:test")
    bench = Bench.from_config(cfg)
    try:
        # init commands set the firmware's own safety limits
        assert sim.command("SOUR:PWM:LIM?") == "0.6000" and sim.command("TEMP:LIM?") == "60.00"
        bench.start_run("heat_step")
        with pytest.raises(SafetyError):
            bench.set("rig", "heater_duty", 0.9, actor="agent:x")  # above the envelope; never reaches the board
        assert sim.hw.duty == 0.0
        bench.set("rig", "heater_duty", 0.25, actor="agent:x")
        assert sim.hw.duty == pytest.approx(0.25)
        t0 = bench.read("rig")["temperature_c"]
        time.sleep(1.5)  # 75 s of simulated heating at speed 50
        t1 = bench.read("rig")["temperature_c"]
        assert t1 > t0 + 3, (t0, t1)

        sim.disconnect()  # pull the USB cable
        with pytest.raises(InstrumentFault):
            bench.read("rig", actor="agent:x")
        run = bench.end_run()
        assert run.status == "flagged"
        assert any(e["type"] == "instrument.fault" for e in bench.store.events(run.run_id))
    finally:
        bench.close()

    # The board's own watchdog turns the heater off once the host is gone (30 s, real time) -
    # here we check the firmware path directly rather than waiting.
    sim.rig.handle("SYST:WDOG 1")
    sim.rig.handle("SOUR:PWM 0.2")
    time.sleep(1.3)
    sim.rig.tick()
    assert sim.hw.duty == 0.0
