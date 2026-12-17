"""Write a Labframe instrument for your own hardware in ~30 lines.

Declare what it measures (channels) and what can be changed (settings, each
with a safety envelope). The Bench enforces the envelope, logs every change,
and serves the instrument to agents; your class only talks to the device.

    python examples/custom_instrument.py
"""

import random

from labframe import Bench, Channel, Instrument, SafetyError, Setting


class LaserDiodeDriver(Instrument):
    kind = "laser_driver"
    model = "ACME LDC-100"

    def __init__(self, name: str, port: str = "/dev/ttyUSB0"):
        super().__init__(name)
        self.port = port  # open your serial/USB/VISA connection here
        self._values = {"current_ma": 0.0}

    def channels(self):
        return [Channel("current_ma", "mA"), Channel("optical_power_mw", "mW")]

    def settings(self):
        return [
            Setting("current_ma", "mA", minimum=0, maximum=120, max_step=10,  # ramp slowly
                    approval_above=90, default=0, description="Laser drive current"),
        ]

    def apply(self, setting, value):
        self._values[setting] = value  # e.g. self.serial.write(f"LDI {value}\n")

    def read(self):
        i = self._values["current_ma"]
        power = max(0.0, 0.8 * (i - 30)) + random.gauss(0, 0.05)  # threshold at 30 mA
        return {"current_ma": i, "optical_power_mw": round(power, 3)}


if __name__ == "__main__":
    bench = Bench({"laser": LaserDiodeDriver("laser")}, store="/tmp/labframe-custom")
    bench.start_run("laser_li_curve")
    for i in range(0, 90, 10):
        bench.set("laser", "current_ma", i, reason="L-I curve")
        print(bench.read("laser"))
    try:
        bench.set("laser", "current_ma", 120, actor="agent:demo")
    except SafetyError as exc:
        print("refused:", exc)
    run = bench.end_run()
    print(run.run_id, run.status, bench.store.verify(run.run_id))
