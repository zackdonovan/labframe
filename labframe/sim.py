"""Simulated instruments and the clock they share.

The simulated bench is a small physical model, not random numbers: a
temperature-controlled stage holds a silicon diode, and a source-measure unit
drives it. The diode follows the Shockley equation with a temperature-dependent
saturation current, so its forward voltage falls by roughly 2 mV per kelvin,
like a real part. That makes it possible to run real analyses (ideality factor,
temperature coefficient, closed-loop calibration) with no hardware at all.

Simulated instruments double as *twins*: a real instrument can name a simulated
class to rehearse against, so an agent's plan runs on the twin first.

Faults can be injected (thermal drift, current spikes, a stuck sensor) to test
that monitoring, alerts, and agents react correctly.
"""

from __future__ import annotations

import math
import random
import time
from dataclasses import dataclass, field
from typing import Any

from labframe.instruments import Channel, Instrument, Setting

K_B = 1.380649e-23  # J/K
Q_E = 1.602176634e-19  # C


class RealClock:
    simulated = False

    def now(self) -> float:
        return time.time()

    def sleep(self, seconds: float) -> None:
        if seconds > 0:
            time.sleep(seconds)


class SimClock:
    """A clock that advances only when told to, so simulated waits are instant."""

    simulated = True

    def __init__(self, start: float | None = None):
        self._t = time.time() if start is None else float(start)

    def now(self) -> float:
        return self._t

    def sleep(self, seconds: float) -> None:
        if seconds > 0:
            self._t += seconds


@dataclass
class Fault:
    kind: str
    start: float
    params: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {"kind": self.kind, "start": self.start, **self.params}


class SimInstrument(Instrument):
    simulated = True
    fault_kinds: tuple[str, ...] = ()

    def __init__(self, name: str, seed: int = 0, clock: Any = None):
        super().__init__(name)
        self.rng = random.Random(seed)
        self.clock = clock or SimClock()
        self.faults: list[Fault] = []

    def inject_fault(self, kind: str, **params: Any) -> Fault:
        if kind not in self.fault_kinds:
            raise ValueError(f"{self.name} supports faults {list(self.fault_kinds)}, not {kind!r}")
        delay = float(params.pop("delay_s", 0.0))
        fault = Fault(kind=kind, start=self.clock.now() + delay, params=params)
        self.faults.append(fault)
        return fault

    def clear_faults(self) -> None:
        self.faults.clear()

    def sync_from(self, other: Instrument) -> None:
        """Take on another instrument's state (used to build twins)."""
        known = {s.name for s in self.settings()}
        for setting, value in other.current_settings().items():
            if setting in known:  # a real instrument may have settings its twin doesn't model
                self.apply(setting, value)

    def _fault(self, kind: str) -> Fault | None:
        now = self.clock.now()
        for f in self.faults:
            if f.kind == kind and now >= f.start:  # faults can be scheduled for later (delay_s)
                return f
        return None


class ThermalStage(SimInstrument):
    """A Peltier (TEC) temperature stage with first-order dynamics.

    Faults:
      ``drift``  the control loop degrades and the stage creeps away from its
                 setpoint at ``rate_c_per_s`` (default 0.01 C/s).
      ``stuck``  the temperature sensor freezes at its last value.
    """

    kind = "temperature_controller"
    model = "SIM-TEC-1"
    description = "Simulated Peltier stage holding the device under test"
    fault_kinds = ("drift", "stuck")

    def __init__(
        self,
        name: str,
        seed: int = 0,
        clock: Any = None,
        ambient_c: float = 22.0,
        tau_s: float = 6.0,
        noise_c: float = 0.01,
        initial_c: float | None = None,
    ):
        super().__init__(name, seed=seed, clock=clock)
        self.ambient_c = ambient_c
        self.tau_s = tau_s
        self.noise_c = noise_c
        self._temp = ambient_c if initial_c is None else initial_c
        self._values = {"setpoint_c": self._temp}
        self._last = self.clock.now()
        self._stuck_value: float | None = None

    def channels(self) -> list[Channel]:
        return [
            Channel("temperature_c", "C", "Stage temperature"),
            Channel("error_c", "C", "Temperature minus setpoint"),
            Channel("tec_power_w", "W", "Electrical power into the Peltier element"),
        ]

    def settings(self) -> list[Setting]:
        return [
            Setting(
                "setpoint_c",
                "C",
                minimum=5.0,
                maximum=70.0,
                max_step=25.0,
                approval_above=60.0,
                description="Stage temperature setpoint",
                default=self.ambient_c,
            )
        ]

    def _advance(self) -> None:
        now = self.clock.now()
        dt = max(0.0, now - self._last)
        self._last = now
        if dt == 0:
            return
        target = self._values["setpoint_c"]
        drift = self._fault("drift")
        if drift is not None:
            rate = float(drift.params.get("rate_c_per_s", 0.01))
            target += rate * (now - drift.start)
        self._temp = target + (self._temp - target) * math.exp(-dt / self.tau_s)

    def sync_from(self, other: Instrument) -> None:
        super().sync_from(other)
        if isinstance(other, ThermalStage):
            self._temp = other.true_temperature_c()
        else:
            self._temp = float(other.read().get("temperature_c", self._temp))
        self._last = self.clock.now()

    def true_temperature_c(self) -> float:
        self._advance()
        return self._temp

    def apply(self, setting: str, value: float) -> None:
        self._advance()
        self._values[setting] = float(value)

    def read(self) -> dict[str, float]:
        self._advance()
        t = self._temp + self.rng.gauss(0.0, self.noise_c)
        stuck = self._fault("stuck")
        if stuck is not None:
            if self._stuck_value is None:
                self._stuck_value = float(stuck.params["value_c"]) if "value_c" in stuck.params else t
            t = self._stuck_value
        else:
            self._stuck_value = None
        setpoint = self._values["setpoint_c"]
        power = 0.35 * abs(self._temp - self.ambient_c) + 0.05 + self.rng.gauss(0.0, 0.002)
        return {
            "temperature_c": round(t, 4),
            "error_c": round(t - setpoint, 4),
            "tec_power_w": round(power, 4),
        }


class SourceMeter(SimInstrument):
    """A source-measure unit driving a silicon diode mounted on a thermal stage.

    The diode obeys I = Is(T) * (exp(V / (n*k*T/q)) - 1) with
    Is(T) = Is0 * (T/T0)^3 * exp(Eg*q/(n*k) * (1/T0 - 1/T)), plus measurement
    noise. Current is clamped at the compliance limit, like a real SMU.

    Faults:
      ``spikes``  occasional large current glitches (``probability``, default 0.1).
    """

    kind = "source_measure_unit"
    model = "SIM-SMU-1"
    description = "Simulated source-measure unit wired to a silicon diode on the stage"
    fault_kinds = ("spikes",)

    def __init__(
        self,
        name: str,
        seed: int = 1,
        clock: Any = None,
        thermal_link: ThermalStage | None = None,
        saturation_current_a: float = 1e-9,
        ideality: float = 1.8,
        bandgap_ev: float = 1.12,
        series_resistance_ohm: float = 1.5,
        noise_fraction: float = 0.004,
        noise_floor_a: float = 2e-9,
    ):
        super().__init__(name, seed=seed, clock=clock)
        self.thermal_link = thermal_link
        self.is0 = saturation_current_a
        self.n = ideality
        self.eg = bandgap_ev
        self.rs = series_resistance_ohm
        self.noise_fraction = noise_fraction
        self.noise_floor = noise_floor_a
        self._values = {"voltage_v": 0.0, "compliance_a": 0.02}

    def channels(self) -> list[Channel]:
        return [
            Channel("voltage_v", "V", "Measured voltage across the device"),
            Channel("current_a", "A", "Measured current through the device"),
            Channel("in_compliance", "", "1 if the current limit is clamping the output"),
        ]

    def settings(self) -> list[Setting]:
        return [
            Setting(
                "voltage_v",
                "V",
                minimum=0.0,
                maximum=1.0,
                approval_above=0.85,
                description="Source voltage",
                default=0.0,
            ),
            Setting(
                "compliance_a",
                "A",
                minimum=1e-6,
                maximum=0.05,
                description="Current limit",
                default=0.02,
            ),
        ]

    def apply(self, setting: str, value: float) -> None:
        self._values[setting] = float(value)

    def temperature_k(self) -> float:
        t_c = self.thermal_link.true_temperature_c() if self.thermal_link else 25.0
        return t_c + 273.15

    def diode_current(self, v_junction: float, temp_k: float) -> float:
        t0 = 298.15
        vt = K_B * temp_k / Q_E
        is_t = self.is0 * (temp_k / t0) ** 3 * math.exp(
            self.eg * Q_E / (self.n * K_B) * (1.0 / t0 - 1.0 / temp_k)
        )
        return is_t * (math.exp(v_junction / (self.n * vt)) - 1.0)

    def _solve_current(self, v_applied: float, temp_k: float) -> float:
        """Solve I = f(V - I*Rs) by bisection (diode in series with Rs)."""
        if v_applied <= 0:
            return self.diode_current(v_applied, temp_k)
        lo, hi = 0.0, v_applied / self.rs if self.rs > 0 else 1.0
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            if self.diode_current(v_applied - mid * self.rs, temp_k) > mid:
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)

    def read(self) -> dict[str, float]:
        v = self._values["voltage_v"]
        limit = self._values["compliance_a"]
        i = self._solve_current(v, self.temperature_k())
        clamped = i > limit
        if clamped:
            i = limit
        i += self.rng.gauss(0.0, abs(i) * self.noise_fraction + self.noise_floor)
        spikes = self._fault("spikes")
        if spikes is not None and self.rng.random() < float(spikes.params.get("probability", 0.1)):
            i *= self.rng.choice([5.0, 8.0, -3.0])
        v_meas = v + self.rng.gauss(0.0, 5e-5)
        return {
            "voltage_v": round(v_meas, 6),
            "current_a": i,
            "in_compliance": 1.0 if clamped else 0.0,
        }


def make_sim_bench_instruments(seed: int = 0, clock: SimClock | None = None) -> dict[str, Instrument]:
    """The default simulated bench: a thermal stage and an SMU driving a diode on it."""
    clock = clock or SimClock()
    stage = ThermalStage("stage", seed=seed, clock=clock)
    smu = SourceMeter("smu", seed=seed + 1, clock=clock, thermal_link=stage)
    return {"stage": stage, "smu": smu}
