"""Simulated twin of the Labframe Pico rig: a heater resistor with a temperature sensor.

Rehearsals on a connected Pico rig run against this. First-order thermal model:
the heater settles toward ambient + ``rise_c`` x duty with time constant ``tau_s``.
"""

from __future__ import annotations

import math
from typing import Any

from labframe.instruments import Channel, Setting
from labframe.sim import SimInstrument


class SimHeaterRig(SimInstrument):
    kind = "thermal_rig"
    model = "SIM-PICO-RIG"
    description = "Simulated Pico rig: heater resistor + TMP36"
    fault_kinds = ("stuck",)

    def __init__(self, name: str, seed: int = 0, clock: Any = None, ambient_c: float = 22.0, rise_c: float = 45.0, tau_s: float = 40.0, noise_c: float = 0.05):
        super().__init__(name, seed=seed, clock=clock)
        self.ambient_c, self.rise_c, self.tau_s, self.noise_c = ambient_c, rise_c, tau_s, noise_c
        self._temp = ambient_c
        self._last = self.clock.now()
        self._values = {"heater_duty": 0.0}

    def channels(self) -> list[Channel]:
        return [Channel("temperature_c", "C"), Channel("chip_temp_c", "C"), Channel("adc1_v", "V")]

    def settings(self) -> list[Setting]:
        return [Setting("heater_duty", "", minimum=0.0, maximum=0.5, max_step=0.25, approval_above=0.35, default=0.0)]

    def _advance(self) -> None:
        now = self.clock.now()
        dt, self._last = max(0.0, now - self._last), now
        target = self.ambient_c + self.rise_c * self._values["heater_duty"]
        self._temp = target + (self._temp - target) * math.exp(-dt / self.tau_s)

    def apply(self, setting: str, value: float) -> None:
        self._advance()
        self._values[setting] = float(value)

    def sync_from(self, other: Any) -> None:
        super().sync_from(other)
        try:
            self._temp = float(other.read().get("temperature_c", self._temp))
        except Exception:
            pass
        self._last = self.clock.now()

    def read(self) -> dict[str, float]:
        self._advance()
        return {
            "temperature_c": round(self._temp + self.rng.gauss(0, self.noise_c), 2),
            "chip_temp_c": round(self.ambient_c + 3 + self.rng.gauss(0, 0.3), 2),
            "adc1_v": round(abs(self.rng.gauss(0.0, 0.002)), 3),
        }
