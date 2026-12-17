"""QCoDeS instruments on the Bench: qcodes' mock instruments and its Yokogawa GS200
driver against the pyvisa-sim file QCoDeS ships for it."""

from pathlib import Path

import pytest

pytest.importorskip("qcodes")

import qcodes  # noqa: E402
from qcodes import validators as vals  # noqa: E402
from qcodes.instrument import Instrument as QInstrument  # noqa: E402
from qcodes.instrument_drivers.mock_instruments import DummyInstrument  # noqa: E402

from labframe.adapters.qcodes import QcodesInstrument, discover, parameter_range  # noqa: E402
from labframe.bench import Bench  # noqa: E402
from labframe.instruments import SafetyError  # noqa: E402
from labframe.sim_psu import SimPowerSupply  # noqa: E402

_QCODES = tuple(int(x) for x in qcodes.__version__.split(".")[:2] if x.isdigit())
# qcodes < 0.63 ships a GS200 pyvisa-sim file whose range queries answer ERROR, so the driver can't set
# voltages on it. The adapter itself is covered on those versions by the dummy/mock-instrument tests.
needs_new_gs200_sim = pytest.mark.skipif(_QCODES < (0, 63), reason="bundled GS200 simulation is incomplete before qcodes 0.63")

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "examples" / "qcodes_bench.yaml"
DUMMY = "qcodes.instrument_drivers.mock_instruments:DummyInstrument"
CHANNELS = "qcodes.instrument_drivers.mock_instruments:DummyChannelInstrument"
GS200 = "qcodes.instrument_drivers.yokogawa:YokogawaGS200"


@pytest.fixture(autouse=True)
def no_leaked_instruments():
    yield
    leaked = list(QInstrument._all_instruments)
    QInstrument.close_all()
    assert leaked == [], f"instruments left open: {leaked}"


def dac_config(**setting):
    return {
        "name": "qcodes-test",
        "instruments": {
            "dac": {
                "driver": "labframe.adapters.qcodes:QcodesInstrument",
                "options": {
                    "driver": DUMMY,
                    "driver_kwargs": {"gates": ["ch1", "ch2"]},
                    "kind": "dac",
                    "channels": {"gate1_v": {"parameter": "ch1"}, "gate2_mv": {"parameter": "ch2", "unit": "mV", "scale": 1000}},
                    "settings": {"gate1_v": {"parameter": "ch1", "minimum": -1.0, "maximum": 1.0, "max_step": 0.5, "approval_above": 0.8, "default": 0.0, **setting}},
                },
            }
        },
    }


@pytest.fixture
def bench(tmp_path):
    b = Bench.from_config(dac_config(), store=tmp_path)
    yield b
    b.close()


def test_describe_and_read(bench):
    d = bench.describe("dac")
    assert d["kind"] == "dac"
    assert d["model"] == "DummyInstrument"
    assert [(c["name"], c["unit"], c["description"]) for c in d["channels"]] == [("gate1_v", "V", "Gate ch1"), ("gate2_mv", "mV", "Gate ch2")]
    (setting,) = d["settings"]
    assert setting["unit"] == "V"  # from the parameter
    assert (setting["minimum"], setting["maximum"], setting["max_step"], setting["approval_above"]) == (-1.0, 1.0, 0.5, 0.8)
    assert d["current_settings"] == {"gate1_v": 0.0}
    assert d["driver"]["driver_ranges"] == {"gate1_v": [-800.0, 400.0]}
    assert d["driver"]["qcodes_name"] == "labframe_dac"
    assert bench.read("dac") == {"gate1_v": 0.0, "gate2_mv": 0.0}


def test_set_round_trip(bench):
    assert bench.set("dac", "gate1_v", 0.5, actor="script")["status"] == "applied"
    driver = bench.instrument("dac").instrument
    assert driver.ch1.get() == 0.5
    assert bench.read("dac")["gate1_v"] == 0.5
    driver.ch1.set(0.25)  # someone else moves the gate: the bench sees it via the parameter cache
    assert bench.instrument("dac").current_settings() == {"gate1_v": 0.25}


def test_out_of_envelope_refused_with_nothing_set(bench, monkeypatch):
    driver = bench.instrument("dac").instrument
    bench.set("dac", "gate1_v", 0.5)
    calls = []
    real_set = driver.ch1.set
    monkeypatch.setattr(driver.ch1, "set", lambda v: (calls.append(v), real_set(v)))
    with pytest.raises(SafetyError) as exc:
        bench.set("dac", "gate1_v", 5.0)  # the gate allows up to 400 V; this bench stops at 1
    assert exc.value.rule == "maximum"
    with pytest.raises(SafetyError) as exc:
        bench.set("dac", "gate1_v", -0.5)  # a 1 V jump > max_step
    assert exc.value.rule == "max_step"
    assert calls == []
    assert driver.ch1.get() == 0.5
    bench.set("dac", "gate1_v", 0.0)
    assert calls == [0.0]


def test_envelope_intersects_validator(tmp_path):
    b = Bench.from_config(dac_config(minimum=-1000.0, maximum=1000.0), store=tmp_path)
    try:
        (setting,) = b.describe("dac")["settings"]
        assert (setting["minimum"], setting["maximum"]) == (-800.0, 400.0)  # Numbers(-800, 400) wins
        with pytest.raises(SafetyError, match="maximum 400"):
            b.set("dac", "gate1_v", 401.0)
    finally:
        b.close()
    open_ended = {"parameter": "ch1"}  # no minimum/maximum: both from the validator
    inst = QcodesInstrument("dac", driver=DUMMY, driver_kwargs={"gates": ["ch1"]}, settings={"v": open_ended})
    try:
        (s,) = inst.settings()
        assert (s.minimum, s.maximum) == (-800.0, 400.0)
    finally:
        inst.close()
    with pytest.raises(ValueError, match="does not overlap"):
        QcodesInstrument("dac", driver=DUMMY, driver_kwargs={"gates": ["ch1"]}, settings={"v": {"parameter": "ch1", "minimum": 500}}).settings()


def test_validator_kinds_and_coercion():
    # An existing instrument with extra parameters, added through qcodes' own API.
    dummy = DummyInstrument("lab_dummy", gates=["ch1"])
    dummy.add_parameter("n_avg", set_cmd=None, initial_value=1, vals=vals.Ints(1, 100))
    dummy.add_parameter("rng", set_cmd=None, initial_value=1.0, vals=vals.Enum(0.1, 1.0, 10.0))
    dummy.add_parameter("both", set_cmd=None, initial_value=1.0, vals=vals.MultiTypeAnd(vals.Numbers(0, 10), vals.Numbers(-5, 5)))
    dummy.add_parameter("either", set_cmd=None, initial_value=None, vals=vals.MultiType(vals.Numbers(0, 3), vals.Enum(None)))
    dummy.add_parameter("free", set_cmd=None, initial_value=0.0)
    assert parameter_range(dummy.both) == (0.0, 5.0)
    assert parameter_range(dummy.either) == (0.0, 3.0)
    assert parameter_range(dummy.free) is None
    inst = QcodesInstrument(
        "q",
        instrument=dummy,
        settings={"n_avg": {"parameter": "n_avg"}, "rng": {"parameter": "rng"}, "both": {"parameter": "both"}},
    )
    s = {x.name: x for x in inst.settings()}
    assert (s["n_avg"].minimum, s["n_avg"].maximum) == (1.0, 100.0)
    assert (s["rng"].minimum, s["rng"].maximum) == (0.1, 10.0)
    assert (s["both"].minimum, s["both"].maximum) == (0.0, 5.0)
    inst.apply("n_avg", 16.0)  # Labframe sends floats; an Ints parameter gets an int
    assert dummy.n_avg.get() == 16 and isinstance(dummy.n_avg.get(), int)
    with pytest.raises(ValueError, match="refused"):
        inst.apply("rng", 5.0)  # inside [0.1, 10] but not one of the Enum's values: the driver still refuses
    assert dummy.rng.get() == 1.0
    inst.close()  # a passed-in instrument belongs to the caller
    assert QInstrument.exist("lab_dummy")
    dummy.close()


def test_channels_and_submodule_paths(tmp_path):
    inst = QcodesInstrument(
        "multi",
        driver=CHANNELS,
        channels={"temp_a_k": {"parameter": "A.temperature"}, "temp_b_k": {"parameter": "channels.1.temperature"}},
        settings={"temp_a_k": {"parameter": "A.temperature", "maximum": 350.0, "max_step": 50.0}},
    )
    bench = Bench({"multi": inst}, store=tmp_path)
    try:
        d = bench.describe("multi")
        assert [(c["name"], c["unit"]) for c in d["channels"]] == [("temp_a_k", "K"), ("temp_b_k", "K")]
        assert (d["settings"][0]["minimum"], d["settings"][0]["maximum"]) == (0.0, 300.0)
        bench.set("multi", "temp_a_k", 40.0)
        assert bench.read("multi") == {"temp_a_k": 40.0, "temp_b_k": 0.0}
    finally:
        bench.close()


def test_unique_names_lazy_construction_and_close():
    a = QcodesInstrument("dac", driver=DUMMY, driver_kwargs={"gates": ["ch1"]}, channels={"v": {"parameter": "ch1"}})
    b = QcodesInstrument("dac", driver=DUMMY, driver_kwargs={"gates": ["ch1"]}, channels={"v": {"parameter": "ch1"}})
    assert a._inst is None and not QInstrument.exist("labframe_dac")  # nothing constructed yet
    assert a.read() == {"v": 0.0} and b.read() == {"v": 0.0}
    assert (a.instrument.name, b.instrument.name) == ("labframe_dac", "labframe_dac_2")
    a.close()
    b.close()
    assert not QInstrument.exist("labframe_dac") and not QInstrument.exist("labframe_dac_2")
    assert a._inst is None
    explicit = QcodesInstrument("x", driver=DUMMY, driver_kwargs={"name": "my_dac", "gates": ["ch1"]}, channels={"v": {"parameter": "ch1"}})
    assert explicit.instrument.name == "my_dac"
    clash = QcodesInstrument("y", driver=DUMMY, driver_kwargs={"name": "my_dac"}, channels={})
    with pytest.raises(ValueError, match="already exists"):
        clash.instrument  # noqa: B018
    explicit.close()


def test_bad_config_does_not_leak_instruments():
    with pytest.raises(ValueError, match="exactly one"):
        QcodesInstrument("x")
    with pytest.raises(ValueError, match="parameter"):
        QcodesInstrument("x", driver=DUMMY, channels={"v": {"unit": "V"}})
    with pytest.raises(ImportError, match="labframe\\[qcodes\\]"):
        QcodesInstrument("x", driver="qcodes.instrument_drivers.nope:Nope")
    missing = QcodesInstrument("x", driver=DUMMY, driver_kwargs={"gates": ["ch1"]}, channels={"v": {"parameter": "ch9"}})
    with pytest.raises(KeyError, match="ch9"):
        missing.read()
    readonly = QcodesInstrument("x", driver=DUMMY, settings={"idn": {"parameter": "IDN"}})
    with pytest.raises(ValueError, match="not settable"):
        readonly.settings()
    assert list(QInstrument._all_instruments) == []  # failed constructions were closed again


@needs_new_gs200_sim
def test_gs200_over_pyvisa_sim(tmp_path):
    pytest.importorskip("pyvisa_sim")
    source = QcodesInstrument(
        "source",
        driver=GS200,
        driver_kwargs={"address": "GPIB::1::INSTR", "pyvisa_sim_file": "Yokogawa_GS200.yaml"},
        kind="power_supply",
        channels={"voltage_v": {"parameter": "voltage"}},
        settings={
            "voltage_v": {"parameter": "voltage", "minimum": 0.0, "maximum": 5.0, "max_step": 2.0},
            "ilim_a": {"parameter": "current_limit", "unit": "A"},  # Numbers(0.001, 0.2)
            "vlim_v": {"parameter": "voltage_limit", "maximum": 100.0},  # Ints(1, 30)
        },
    )
    bench = Bench({"source": source}, store=tmp_path)
    try:
        d = bench.describe("source")
        assert d["model"] == "QCoDeS Yokogawa Mock GS200"  # from *IDN?
        s = {x["name"]: x for x in d["settings"]}
        assert (s["ilim_a"]["minimum"], s["ilim_a"]["maximum"], s["ilim_a"]["unit"]) == (0.001, 0.2, "A")
        assert (s["vlim_v"]["minimum"], s["vlim_v"]["maximum"]) == (1.0, 30.0)
        bench.set("source", "voltage_v", 1.5)
        assert source.instrument.ask(":SOUR:LEV?").strip() == "1.500000e+00"  # through the simulated device
        assert bench.read("source") == {"voltage_v": pytest.approx(1.5)}
        with pytest.raises(SafetyError):
            bench.set("source", "voltage_v", 6.0)
    finally:
        bench.close()
    assert not QInstrument.exist("labframe_source")


def test_discover():
    inst = QcodesInstrument("multi", driver=CHANNELS)
    try:
        d = discover(inst)
        settable = {p["name"]: p for p in d["settable"]}
        assert (settable["A.temperature"]["unit"], settable["A.temperature"]["minimum"], settable["A.temperature"]["maximum"]) == ("K", 0.0, 300.0)
        assert settable["A.temperature"]["numeric"] is True
        assert settable["A.dummy_text"]["numeric"] is False
        assert "IDN" in {p["name"] for p in d["gettable"]}
        assert not any(name.startswith("channels.") for name in settable)  # channel lists aren't listed twice
        assert not any("array" in name for name in settable)  # array parameters are skipped
    finally:
        inst.close()


@needs_new_gs200_sim
def test_example_config_and_twin(tmp_path):
    pytest.importorskip("pyvisa_sim")
    bench = Bench.from_config(EXAMPLE, store=tmp_path)
    try:
        d = bench.describe("dac")
        gate1 = d["settings"][0]
        assert (gate1["minimum"], gate1["maximum"]) == (-800.0, 1.0)
        bench.set("source", "voltage_v", 1.5)
        bench.set("dac", "gate1_v", 0.25)
        assert bench.read("source")["voltage_v"] == pytest.approx(1.5)
        assert bench.read("dac")["gate1_v"] == 0.25
        twin = bench.twin(store=tmp_path / "twin")
        try:
            assert isinstance(twin.instrument("source"), SimPowerSupply)
            assert twin.instrument("source").current_settings() == {"voltage_v": 1.5}
            assert twin.describe("source")["settings"] == bench.describe("source")["settings"]
            twin.set("dac", "gate1_v", 0.25)  # rehearsing doesn't touch the real driver
            twin.set("dac", "gate1_v", 0.5)
            assert bench.read("dac")["gate1_v"] == 0.25
        finally:
            twin.close()
    finally:
        bench.close()
