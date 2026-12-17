"""Two SCPI emulators, real TCP, no external network or instruments."""

from contextlib import ExitStack
from tempfile import TemporaryDirectory

from labframe import Bench, SafetyError
from labframe.drivers import Keysight34461A
from labframe.hardware import instrument_spec
from labframe.profiles import get_profile
from labframe.scpi import ScpiInstrument
from labframe.testing.scpi_emulators import EmulatorServer, RigolDP832
from labframe.testing.scpi_emulators import Keysight34461A as Meter


def main() -> None:
    supply = RigolDP832(load_ohm=50.0)
    meter = Meter(source=lambda: supply.ch[1].operating_point()[0])
    with ExitStack() as stack:
        store = stack.enter_context(TemporaryDirectory())
        psu, dmm = EmulatorServer(supply), EmulatorServer(meter)
        stack.callback(psu.stop)
        stack.callback(dmm.stop)
        options = instrument_spec(get_profile("rigol-dp800"), psu.serve_tcp_resource())["options"]
        bench = Bench({"psu": ScpiInstrument("psu", **options), "meter": Keysight34461A("meter", dmm.serve_tcp_resource())}, store=store)
        stack.callback(bench.close)
        stack.callback(bench.safe_state)
        run = bench.start_run("wire-check")
        bench.set("psu", "current_limit_a", 0.1)
        bench.set("psu", "voltage_v", 2.0)
        bench.set("psu", "output", 1)
        before = list(supply.writes)
        try:
            bench.set("psu", "voltage_v", 6.0, actor="agent:demo")
        except SafetyError as exc:
            if exc.rule != "maximum" or before != supply.writes:
                raise RuntimeError("unexpected refusal or instrument write") from exc
        else:
            raise RuntimeError("6 V should have been blocked")
        voltage = bench.read("meter")["voltage_v"]
        bench.set("psu", "output", 0)
        bench.end_run(results={"voltage_v": voltage})
        events = bench.store.ledger(run.run_id).events()
        refused = [e for e in events if e["type"] == "action.refused"]
        if voltage != 2.0 or len(refused) != 1 or not bench.store.verify(run.run_id)["ok"]:
            raise RuntimeError("readback or run verification failed")
        print(f"6 V refused | 0 extra writes | meter {voltage:.3f} V | ledger verified")


if __name__ == "__main__":
    main()
