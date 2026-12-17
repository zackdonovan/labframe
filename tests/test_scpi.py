from pathlib import Path

import pytest

pytest.importorskip("pyvisa")
pytest.importorskip("pyvisa_sim")

from labframe.bench import Bench  # noqa: E402
from labframe.instruments import SafetyError  # noqa: E402
from labframe.scpi import ScpiInstrument, parse_number  # noqa: E402
from labframe.sim_psu import SimPowerSupply  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "examples" / "scpi_bench.yaml"


@pytest.fixture
def bench(tmp_path, monkeypatch):
    monkeypatch.chdir(ROOT)  # the config's pyvisa-sim path is relative to the repo root
    b = Bench.from_config(CONFIG, store=tmp_path)
    yield b
    b.close()


def test_parse_number():
    assert parse_number("+1.234E+00\n") == pytest.approx(1.234)
    assert parse_number("1.5,V") == 1.5
    assert parse_number("VOLT 2.5") == 2.5
    with pytest.raises(ValueError):
        parse_number("ERROR")


def test_describe(bench):
    psu = bench.instrument("psu")
    assert isinstance(psu, ScpiInstrument)
    d = bench.describe("psu")
    assert d["kind"] == "power_supply"
    assert d["model"] == "LABFRAME,SIM-PSU-30,SN0001,1.0"  # from *IDN?
    assert d["simulated"] is False
    assert [(c["name"], c["unit"]) for c in d["channels"]] == [("voltage_v", "V"), ("current_a", "A")]
    (setting,) = d["settings"]
    assert setting["name"] == "voltage_v"
    assert (setting["minimum"], setting["maximum"], setting["max_step"], setting["approval_above"]) == (0.0, 12.0, 5.0, 10.0)
    assert d["current_settings"] == {"voltage_v": 0.0}  # read back from the device


def test_read(bench):
    values = bench.read("psu")
    assert set(values) == {"voltage_v", "current_a"}
    assert values["voltage_v"] == 0.0
    assert 0.098 <= values["current_a"] <= 0.102


def test_set_round_trips_through_device(bench):
    result = bench.set("psu", "voltage_v", 3.25, actor="script")
    assert result["status"] == "applied"
    psu = bench.instrument("psu")
    assert parse_number(psu.query(":SOUR:VOLT?")) == pytest.approx(3.25)
    assert bench.read("psu")["voltage_v"] == pytest.approx(3.25)
    assert psu.current_settings()["voltage_v"] == pytest.approx(3.25)


def test_out_of_envelope_set_is_refused_without_writing(bench, monkeypatch):
    psu = bench.instrument("psu")
    bench.set("psu", "voltage_v", 2.0)
    writes = []
    real_write = psu.write
    monkeypatch.setattr(psu, "write", lambda cmd: (writes.append(cmd), real_write(cmd)))

    with pytest.raises(SafetyError) as exc:
        bench.set("psu", "voltage_v", 20.0)  # the device would accept 20 V; the bench envelope stops at 12
    assert exc.value.rule == "maximum"
    with pytest.raises(SafetyError) as exc:
        bench.set("psu", "voltage_v", 8.0)  # within range but a 6 V jump > max_step 5 V
    assert exc.value.rule == "max_step"

    assert writes == []
    assert parse_number(psu.query(":SOUR:VOLT?")) == pytest.approx(2.0)
    bench.set("psu", "voltage_v", 6.0)  # control: an allowed change does reach the device
    assert writes == [":SOUR:VOLT 6.0000"]


def test_max_step_uses_value_read_back_from_device(bench):
    psu = bench.instrument("psu")
    psu.write(":SOUR:VOLT 9.0000")  # someone turned the knob before the bench knew about it
    fresh = Bench.from_config(bench.config, store=bench.store)
    try:
        with pytest.raises(SafetyError) as exc:
            fresh.set("psu", "voltage_v", 0.0)  # 9 V -> 0 V exceeds max_step
        assert exc.value.rule == "max_step"
    finally:
        fresh.close()


def test_twin_swaps_in_simulated_supply(bench, tmp_path):
    bench.set("psu", "voltage_v", 4.0)
    twin = bench.twin(store=tmp_path / "twin")
    sim = twin.instrument("psu")
    assert isinstance(sim, SimPowerSupply)
    assert sim.simulated
    assert sim.current_settings() == {"voltage_v": 4.0}  # synced from the real device
    real_settings = bench.describe("psu")["settings"]
    assert twin.describe("psu")["settings"] == real_settings  # same envelope on the twin
    values = twin.read("psu")
    assert values["current_a"] == pytest.approx(4.0 / 20.0, abs=1e-3)
    # rehearsing on the twin doesn't touch the device
    twin.set("psu", "voltage_v", 6.0)
    assert parse_number(bench.instrument("psu").query(":SOUR:VOLT?")) == pytest.approx(4.0)


def test_lazy_open_and_close(tmp_path, monkeypatch):
    monkeypatch.chdir(ROOT)
    psu = ScpiInstrument(
        "psu",
        resource="TCPIP0::192.168.1.50::INSTR",
        backend="examples/instruments/sim_psu.yaml@sim",
        model="explicit",
        channels={"current_ma": {"query": ":MEAS:CURR?", "unit": "mA", "scale": 1000}},
        write_termination="\n",
        read_termination="\n",
    )
    assert psu._transport is None  # nothing opened yet
    assert psu.model == "explicit"
    assert 98 <= psu.read()["current_ma"] <= 102
    assert psu.transport.is_open
    psu.close()
    assert not psu.transport.is_open


def test_bad_config_and_missing_sim_file(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="query"):
        ScpiInstrument("x", resource="r", channels={"v": {"unit": "V"}})
    with pytest.raises(ValueError, match="value"):
        ScpiInstrument("x", resource="r", settings={"v": {"write": ":SOUR:VOLT"}})
    monkeypatch.chdir(tmp_path)
    inst = ScpiInstrument("x", resource="ASRL1::INSTR", backend="nope.yaml@sim", channels={"v": {"query": "V?"}})
    with pytest.raises(FileNotFoundError, match="nope.yaml"):
        inst.read()
