import sys
import types

import pytest

from labframe.bench import Bench
from labframe.legacy import LegacyDriver


def test_wraps_random_meter():
    meter = LegacyDriver("meter", module="labframe.testing.random_meter")
    channels = {c.name: c.unit for c in meter.channels()}
    assert channels == {"voltage": "V", "current": "A"}  # idn, ts, units skipped; units from poll
    assert meter.model == "DEMO,RANDOM,METER,0.1"
    assert meter.settings() == []
    values = meter.read()
    assert set(values) == {"voltage", "current"}
    assert 3.1 <= values["voltage"] <= 3.5
    assert 0.09 <= values["current"] <= 0.15
    with pytest.raises(NotImplementedError):
        meter.apply("voltage", 1.0)
    meter.close()


def test_on_bench(tmp_path):
    config = {
        "name": "legacy-bench",
        "instruments": {"meter": {"driver": "labframe.legacy:LegacyDriver", "options": {"module": "labframe.testing.random_meter"}}},
    }
    bench = Bench.from_config(config, store=tmp_path)
    seen = []
    bench.subscribe(seen.append)
    d = bench.describe("meter")
    assert d["kind"] == "legacy"
    assert [c["name"] for c in d["channels"]] == ["voltage", "current"]
    run = bench.start_run("legacy-check")
    values = bench.read("meter")
    bench.end_run()
    assert set(values) == {"voltage", "current"}
    telemetry = [r for r in seen if r["kind"] == "telemetry"]
    assert telemetry[0]["device"] == "meter" and telemetry[0]["run_id"] == run.run_id
    bench.close()


@pytest.fixture
def fake_module(monkeypatch):
    mod = types.ModuleType("fake_legacy_driver")
    closed = []

    class Driver:
        def __init__(self, resource=None, gain=1.0, **kw):
            self.resource = resource
            self.gain = gain

        def poll(self):
            return {"ts": 1.0, "temp": 21.5 * self.gain, "count": 3, "ok": True, "label": "x", "nan": float("nan"), "nested": {"a": 1}}

        def close(self):
            closed.append(self.resource)

    class Other(Driver):
        pass

    mod.Driver = Driver
    mod.Other = Other
    monkeypatch.setitem(sys.modules, "fake_legacy_driver", mod)
    return closed


def test_discovery_skips_non_numeric_and_passes_options(fake_module):
    inst = LegacyDriver("dev", module="fake_legacy_driver", resource="ASRL1", driver_options={"gain": 2.0})
    assert [c.name for c in inst.channels()] == ["temp", "count", "ok"]
    assert inst.read() == {"temp": 43.0, "count": 3.0, "ok": 1.0}
    assert inst.model == "fake_legacy_driver"
    inst.close()
    assert fake_module == ["ASRL1"]


def test_explicit_channels_and_class(fake_module):
    inst = LegacyDriver("dev", module="fake_legacy_driver:Other", channels={"temp": "C"})
    assert [(c.name, c.unit) for c in inst.channels()] == [("temp", "C")]
    assert inst.read() == {"temp": 21.5}


def test_bad_module():
    with pytest.raises(ImportError, match="no_such_driver"):
        LegacyDriver("dev", module="drivers.no_such_driver")
    with pytest.raises(ImportError, match="Nope"):
        LegacyDriver("dev", module="labframe.testing.random_meter:Nope")
