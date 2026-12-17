"""PyMeasure drivers on the Bench: a shipped driver over pymeasure's ProtocolAdapter,
and a PyMeasure driver talking to the pyvisa-sim power supply."""

from pathlib import Path

import pytest

pytest.importorskip("pymeasure")
pytest.importorskip("pyvisa")
pytest.importorskip("pyvisa_sim")

from pymeasure.instruments import Instrument  # noqa: E402
from pymeasure.instruments.keithley import Keithley2400  # noqa: E402
from pymeasure.instruments.validators import strict_range  # noqa: E402
from pymeasure.test import expected_protocol  # noqa: E402

from labframe.adapters.pymeasure import PyMeasureInstrument, discover  # noqa: E402
from labframe.bench import Bench  # noqa: E402
from labframe.instruments import SafetyError  # noqa: E402
from labframe.scpi import parse_number  # noqa: E402
from labframe.sim_psu import SimPowerSupply  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SIM_PSU = ROOT / "examples" / "instruments" / "sim_psu.yaml"
EXAMPLE = ROOT / "examples" / "pymeasure_bench.yaml"
RESOURCE = "TCPIP0::192.168.1.50::INSTR"


class SimPsu(Instrument):
    """A small PyMeasure driver for examples/instruments/sim_psu.yaml (device limit 0-30 V)."""

    def __init__(self, adapter, name="Labframe sim PSU (PyMeasure)", **kwargs):
        kwargs.setdefault("write_termination", "\n")
        kwargs.setdefault("read_termination", "\n")
        super().__init__(adapter, name, includeSCPI=False, **kwargs)

    voltage = Instrument.control(
        ":SOUR:VOLT?",
        ":SOUR:VOLT %.4f",  # the simulator only parses voltages written with a decimal point
        """Control the output voltage in volts (float, strictly from 0 to 30).""",
        validator=strict_range,
        values=[0, 30],
    )
    current = Instrument.measurement(":MEAS:CURR?", """Measure the output current in amps (float).""")
    idn = Instrument.measurement("*IDN?", """Get the identification string.""", cast=str)


class NarrowSimPsu(SimPsu):
    """A model variant that narrows the voltage range per instance (a dynamic property)."""

    voltage = Instrument.control(
        ":SOUR:VOLT?",
        ":SOUR:VOLT %.4f",
        """Control the output voltage in volts (float).""",
        validator=strict_range,
        values=[0, 30],
        dynamic=True,
    )

    def __init__(self, adapter, **kwargs):
        super().__init__(adapter, **kwargs)
        self.voltage_values = [0, 8]


def psu_options(**overrides):
    options = {
        "driver": SimPsu,
        "resource": RESOURCE,
        "driver_kwargs": {"visa_library": f"{SIM_PSU}@sim"},
        "kind": "power_supply",
        "channels": {
            "voltage_v": {"attr": "voltage", "unit": "V"},
            "current_a": {"attr": "current", "unit": "A"},
        },
        "settings": {
            "voltage_v": {"attr": "voltage", "unit": "V", "minimum": 0.0, "maximum": 12.0, "max_step": 5.0, "approval_above": 10.0, "default": 0.0},
        },
    }
    options.update(overrides)
    return options


@pytest.fixture
def bench(tmp_path):
    config = {"name": "pymeasure-test", "instruments": {"psu": {"driver": "labframe.adapters.pymeasure:PyMeasureInstrument", "options": psu_options()}}}
    b = Bench.from_config(config, store=tmp_path)
    yield b
    b.close()


def record_writes(monkeypatch, driver):
    writes = []
    real_write = driver.write
    monkeypatch.setattr(driver, "write", lambda cmd, **kw: (writes.append(cmd), real_write(cmd, **kw)))
    return writes


# --- (a) a shipped driver, checked command by command ------------------------------


def test_keithley2400_exact_scpi_over_protocol_adapter(tmp_path):
    comm = [
        (":FORMAT:ELEMENTS VOLTAGE, CURRENT, RESISTANCE, TIME, STATUS", None),  # Keithley2400.__init__
        (":SOURCE:VOLTAGE?", "0.5"),  # read back once, so max_step knows where the device is
        (":SOURCE:VOLTAGE 1.5", None),  # the bench's set, formatted by the driver ("%g")
        (":MEASURE:CURRENT?", "1.5,0.0012,1250,12.3,0"),
        (":MEASURE:VOLTAGE?", "1.49,0.0012,1250,12.4,0"),
    ]
    with expected_protocol(Keithley2400, comm) as k2400:
        smu = PyMeasureInstrument(
            "smu",
            instrument=k2400,
            kind="source_meter",
            channels={"current_ma": {"attr": "current", "unit": "mA", "scale": 1000}, "voltage_v": {"attr": "voltage", "unit": "V"}},
            settings={"voltage_v": {"attr": "source_voltage", "unit": "V", "minimum": -5, "maximum": 5, "max_step": 1.0}},
        )
        bench = Bench({"smu": smu}, store=tmp_path)
        assert smu.model == "Keithley 2400 SourceMeter"
        assert bench.set("smu", "voltage_v", 1.5)["previous"] == 0.5
        with pytest.raises(SafetyError) as exc:
            bench.set("smu", "voltage_v", 6.0)  # beyond the bench envelope: no command reaches the adapter
        assert exc.value.rule == "maximum"
        with pytest.raises(SafetyError) as exc:
            bench.set("smu", "voltage_v", 3.0)  # a 1.5 V jump > max_step
        assert exc.value.rule == "max_step"
        values = bench.read("smu")
        assert values["current_ma"] == pytest.approx(1.2)  # 2nd field of the reply, scaled A -> mA
        assert values["voltage_v"] == pytest.approx(1.49)
        bench.close()  # passed-in instrument: not ours to close
    # leaving expected_protocol asserts every expected command was sent and nothing else


def test_keithley2400_envelope_is_clipped_to_driver_range():
    smu = PyMeasureInstrument(
        "smu",
        driver="pymeasure.instruments.keithley:Keithley2400",
        resource="GPIB0::24::INSTR",  # never opened: envelopes come from the class
        settings={
            "voltage_v": {"attr": "source_voltage", "unit": "V", "maximum": 500.0},
            "compliance_a": {"attr": "compliance_current", "unit": "A", "minimum": 0.0, "maximum": 0.01},
            "output": {"attr": "source_enabled"},
        },
    )
    s = {x.name: x for x in smu.settings()}
    assert (s["voltage_v"].minimum, s["voltage_v"].maximum) == (-210.0, 210.0)  # driver range fills the gap
    assert (s["compliance_a"].minimum, s["compliance_a"].maximum) == (0.0, 0.01)  # config is tighter: kept
    assert (s["output"].minimum, s["output"].maximum) == (0.0, 1.0)  # on/off control
    assert "Control the source voltage" in s["voltage_v"].description
    assert smu._inst is None
    with pytest.raises(ValueError, match="does not overlap"):
        PyMeasureInstrument("x", driver=Keithley2400, settings={"v": {"attr": "source_voltage", "minimum": 300}})
    with pytest.raises(ValueError, match="read-only"):
        PyMeasureInstrument("x", driver=Keithley2400, settings={"v": {"attr": "current"}})


# --- (b) a PyMeasure driver on the pyvisa-sim supply ------------------------------------


def test_describe(bench):
    d = bench.describe("psu")
    assert isinstance(bench.instrument("psu"), PyMeasureInstrument)
    assert d["kind"] == "power_supply"
    assert d["model"] == "Labframe sim PSU (PyMeasure)"
    assert d["simulated"] is False
    assert [(c["name"], c["unit"]) for c in d["channels"]] == [("voltage_v", "V"), ("current_a", "A")]
    (setting,) = d["settings"]
    assert (setting["minimum"], setting["maximum"], setting["max_step"], setting["approval_above"]) == (0.0, 12.0, 5.0, 10.0)
    assert setting["description"].startswith("Control the output voltage")
    assert d["current_settings"] == {"voltage_v": 0.0}  # read back from the device
    assert d["driver"]["driver_ranges"] == {"voltage_v": [0.0, 30.0]}


def test_read_and_set_round_trip(bench):
    values = bench.read("psu")
    assert values["voltage_v"] == 0.0
    assert 0.098 <= values["current_a"] <= 0.102
    assert bench.set("psu", "voltage_v", 3.0, actor="script")["status"] == "applied"  # "%.4f" -> "3.0000"
    driver = bench.instrument("psu").instrument
    assert parse_number(driver.ask(":SOUR:VOLT?")) == pytest.approx(3.0)
    assert bench.read("psu")["voltage_v"] == pytest.approx(3.0)
    assert bench.instrument("psu").current_settings() == {"voltage_v": 3.0}


def test_out_of_envelope_refused_with_nothing_written(bench, monkeypatch):
    bench.set("psu", "voltage_v", 2.0)
    driver = bench.instrument("psu").instrument
    writes = record_writes(monkeypatch, driver)
    with pytest.raises(SafetyError) as exc:
        bench.set("psu", "voltage_v", 20.0)  # the driver would take 20 V (its range is 0-30); the bench stops at 12
    assert exc.value.rule == "maximum"
    with pytest.raises(SafetyError) as exc:
        bench.set("psu", "voltage_v", 8.0)  # a 6 V jump > max_step
    assert exc.value.rule == "max_step"
    assert writes == []
    assert parse_number(driver.ask(":SOUR:VOLT?")) == pytest.approx(2.0)
    writes.clear()  # (the query above went through write too)
    bench.set("psu", "voltage_v", 6.0)  # control: an allowed change does reach the device
    assert writes == [":SOUR:VOLT 6.0000"]


def test_envelope_clipped_to_driver_validator(tmp_path, monkeypatch):
    options = psu_options(settings={"voltage_v": {"attr": "voltage", "unit": "V", "minimum": -10.0, "maximum": 50.0}})
    psu = PyMeasureInstrument("psu", **options)
    bench = Bench({"psu": psu}, store=tmp_path)
    try:
        (setting,) = bench.describe("psu")["settings"]
        assert (setting["minimum"], setting["maximum"]) == (0.0, 30.0)  # config asked for -10..50; driver allows 0..30
        writes = record_writes(monkeypatch, psu.instrument)
        for value, rule in ((35.0, "maximum"), (-1.0, "minimum")):
            with pytest.raises(SafetyError) as exc:
                bench.set("psu", "voltage_v", value)
            assert exc.value.rule == rule
        assert writes == []
        with pytest.raises(ValueError, match="refused"):
            psu.apply("voltage_v", 40.0)  # bypassing the bench: the driver's validator still refuses
        assert writes == []
    finally:
        bench.close()


def test_dynamic_property_range_comes_from_instance(tmp_path):
    psu = PyMeasureInstrument("psu", **psu_options(driver=NarrowSimPsu, settings={"voltage_v": {"attr": "voltage", "maximum": 12.0}}))
    try:
        (setting,) = psu.settings()  # connects: the instance narrows `values` to 0..8
        assert (setting.minimum, setting.maximum) == (0.0, 8.0)
        assert psu._inst is not None
    finally:
        psu.close()


def test_lazy_construction_and_close():
    psu = PyMeasureInstrument("psu", **psu_options())
    assert psu._inst is None
    psu.settings()
    psu.channels()
    assert psu._inst is None  # describing the envelope needs only the class
    assert 0.098 <= psu.read()["current_a"] <= 0.102
    assert psu._inst is not None
    psu.close()
    assert psu._inst is None


def test_bad_config():
    with pytest.raises(ValueError, match="exactly one"):
        PyMeasureInstrument("x")
    with pytest.raises(ValueError, match="attr"):
        PyMeasureInstrument("x", driver=SimPsu, channels={"v": {"unit": "V"}})
    with pytest.raises(ValueError, match="unknown keys"):
        PyMeasureInstrument("x", driver=SimPsu, settings={"v": {"attr": "voltage", "maximun": 3}})
    with pytest.raises(ImportError, match="labframe\\[pymeasure\\]"):
        PyMeasureInstrument("x", driver="pymeasure.instruments.nope:Nope")


def test_discover():
    d = discover(SimPsu)
    assert d["model"] == "Labframe sim PSU (PyMeasure)"
    controls = {c["name"]: c for c in d["controls"]}
    measurements = {m["name"]: m for m in d["measurements"]}
    assert controls["voltage"]["validator"] == "strict_range"
    assert (controls["voltage"]["minimum"], controls["voltage"]["maximum"]) == (0.0, 30.0)
    assert controls["voltage"]["set_command"] == ":SOUR:VOLT %.4f"
    assert {"current", "idn"} <= set(measurements)
    assert measurements["current"]["doc"] == "Measure the output current in amps (float)."
    k = discover("pymeasure.instruments.keithley:Keithley2400")
    names = {c["name"]: c for c in k["controls"]}
    assert (names["source_voltage"]["minimum"], names["source_voltage"]["maximum"]) == (-210.0, 210.0)
    assert names["source_enabled"]["choices"] == [0.0, 1.0]
    assert "current" in {m["name"] for m in k["measurements"]}


def test_example_config_and_twin(tmp_path, monkeypatch):
    monkeypatch.chdir(ROOT)  # the example's pyvisa-sim path is relative to the repo root
    bench = Bench.from_config(EXAMPLE, store=tmp_path)
    try:
        d = bench.describe("psu")
        assert d["model"] == "Keithley 2260B DC Power Supply"
        (setting,) = d["settings"]
        assert (setting["minimum"], setting["maximum"]) == (0.0, 12.0)  # the 2260B driver validates nothing: config only
        bench.set("psu", "voltage_v", 4.5)
        assert bench.read("psu")["voltage_v"] == pytest.approx(4.5)
        twin = bench.twin(store=tmp_path / "twin")
        sim = twin.instrument("psu")
        assert isinstance(sim, SimPowerSupply)
        assert sim.current_settings() == {"voltage_v": 4.5}
        assert twin.describe("psu")["settings"][0]["maximum"] == setting["maximum"]
    finally:
        bench.close()
