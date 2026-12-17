"""A simulated programmable power supply, the twin of examples/scpi_bench.yaml's PSU.

The supply drives a resistive load, so the measured current is I = V / R plus a
little noise. Its ``voltage_v`` envelope defaults to the one in
``examples/scpi_bench.yaml``; pass the ``*_v`` options to match a different
real supply.

Faults:
  ``open_circuit``  the load is disconnected: current reads ~0 A.
  ``short``         the load shorts to ``short_ohm`` (default 0.1 ohm), and the
                    current clamps at ``current_limit_a``.
"""

from __future__ import annotations

from typing import Any

from labframe.instruments import Channel, Setting
from labframe.sim import SimInstrument


class SimPowerSupply(SimInstrument):
    kind = "power_supply"
    model = "SIM-PSU-30"
    description = "Simulated programmable power supply driving a resistive load"
    fault_kinds = ("open_circuit", "short")

    def __init__(
        self,
        name: str,
        seed: int = 0,
        clock: Any = None,
        load_ohm: float = 20.0,
        noise_a: float = 1e-4,
        current_limit_a: float = 1.0,
        minimum_v: float = 0.0,
        maximum_v: float = 12.0,
        max_step_v: float | None = 5.0,
        approval_above_v: float | None = 10.0,
        default_v: float = 0.0,
    ):
        super().__init__(name, seed=seed, clock=clock)
        self.load_ohm = load_ohm
        self.noise_a = noise_a
        self.current_limit_a = current_limit_a
        self._setting = Setting(
            "voltage_v",
            "V",
            minimum=minimum_v,
            maximum=maximum_v,
            max_step=max_step_v,
            approval_above=approval_above_v,
            description="Output voltage",
            default=default_v,
        )
        self._values = {"voltage_v": default_v}

    def channels(self) -> list[Channel]:
        return [
            Channel("voltage_v", "V", "Output voltage"),
            Channel("current_a", "A", "Measured output current"),
        ]

    def settings(self) -> list[Setting]:
        return [self._setting]

    def apply(self, setting: str, value: float) -> None:
        if setting != "voltage_v":
            raise KeyError(f"{self.name} has no setting {setting!r} (settings: voltage_v)")
        self._values[setting] = float(value)

    def read(self) -> dict[str, float]:
        v = self._values["voltage_v"]
        if self._fault("open_circuit") is not None:
            i = 0.0
        else:
            short = self._fault("short")
            r = float(short.params.get("short_ohm", 0.1)) if short is not None else self.load_ohm
            i = min(v / r, self.current_limit_a) if r > 0 else self.current_limit_a
        i += self.rng.gauss(0.0, self.noise_a)
        return {"voltage_v": round(v, 6), "current_a": i}
