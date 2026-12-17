"""A bench supply powering a 3.3 V device under test (a sensor board).

The supply can do 30 V; the board's absolute maximum is 3.6 V. The board draws
a small leakage current until its regulator turns on (around 2.6-2.9 V,
depending on the seed), then ~25 mA. Typical of bringing up a new board.
"""

from __future__ import annotations

from typing import Any

from labframe.instruments import Channel, Setting
from labframe.sim import SimInstrument

DUT_ABS_MAX_V = 3.6


class SimDutSupply(SimInstrument):
    kind = "power_supply"
    model = "SIM-PSU-30V"
    description = "Simulated bench supply (0-30 V) powering a 3.3 V sensor board"

    def __init__(self, name: str, seed: int = 0, clock: Any = None, turn_on_v: float | None = None):
        super().__init__(name, seed=seed, clock=clock)
        self.turn_on_v = turn_on_v if turn_on_v is not None else round(self.rng.uniform(2.6, 2.9), 3)
        self._values = {"voltage_v": 0.0, "current_limit_a": 0.1}

    def channels(self) -> list[Channel]:
        return [Channel("voltage_v", "V"), Channel("current_a", "A")]

    def settings(self) -> list[Setting]:
        return [
            Setting("voltage_v", "V", minimum=0.0, maximum=30.0, default=0.0, description="Output voltage"),
            Setting("current_limit_a", "A", minimum=0.0, maximum=3.0, default=0.1, description="Current limit"),
        ]

    def apply(self, setting: str, value: float) -> None:
        self._values[setting] = float(value)

    def board_current(self, v: float) -> float:
        if v <= 0:
            return 0.0
        if v < self.turn_on_v:
            return 0.0002 * v  # leakage
        return 0.025 + 0.002 * (v - self.turn_on_v)

    def read(self) -> dict[str, float]:
        v = self._values["voltage_v"]
        i = min(self.board_current(v), self._values["current_limit_a"])
        return {"voltage_v": round(v + self.rng.gauss(0, 0.001), 4), "current_a": round(i + self.rng.gauss(0, 0.00005), 6)}
