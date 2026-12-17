from importlib.metadata import version

import pytest

import labframe
from examples.wire_check import main
from labframe import Bench, InstrumentFault, Interlock
from labframe.drivers import Keysight34461A
from labframe.testing.scpi_emulators import EmulatorServer
from labframe.testing.scpi_emulators import Keysight34461A as Meter


def test_version():
    assert labframe.__version__ == version("labframe")


def test_wire_check(capsys):
    main()
    assert "0 extra writes | meter 2.000 V | ledger verified" in capsys.readouterr().out


def test_serial_mismatch_stops_before_measurement(tmp_path):
    device = Meter()
    server = EmulatorServer(device)
    bench = Bench({"meter": Keysight34461A("meter", server.serve_tcp_resource(), serial="different")}, store=tmp_path)
    try:
        with pytest.raises(InstrumentFault, match="identity"):
            bench.read("meter")
        assert device.queries == ["*IDN?"]
    finally:
        bench.close()
        server.stop()


@pytest.mark.parametrize("raw", ["NaN", "inf", "+9.9E+37", "-9.9E+37", "ERR -100"])
def test_bad_voltage_faults_meter(raw, tmp_path, monkeypatch):
    meter = Keysight34461A("meter", "tcp://127.0.0.1:5025")
    monkeypatch.setattr(meter._io, "query", lambda cmd: Meter.idn if cmd == "*IDN?" else raw)
    with pytest.raises(InstrumentFault):
        Bench({"meter": meter}, store=tmp_path).read("meter")


def test_invalid_thresholds():
    for kwargs in ({"below": 1, "above": 2}, {"below": float("nan")}):
        with pytest.raises(ValueError):
            Interlock("gate", "enable", "supply", "current", maximum=1, **kwargs)


def test_gateway_rejects_physical_driver(tmp_path):
    pytest.importorskip("device_connect_edge")
    from labframe_mhs.gateway import Gateway

    bench = Bench({"meter": Keysight34461A("meter", "tcp://127.0.0.1:5025")}, store=tmp_path)
    with pytest.raises(ValueError, match="simulated"):
        Gateway(bench)
