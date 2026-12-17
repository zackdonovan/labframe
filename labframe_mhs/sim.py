"""A simulated magnetometer calibration bench: function generator, laser, coil driver, camera.

The four instruments share one physical model, so an agent's calibration is real analysis,
not curve-matching on random numbers:

* A **coil pair** driven by the **coil driver** adds an axial field ``k * I`` to a static
  background field (an axial part ``B_par`` and a transverse part ``B_perp``). ``k`` (G/A),
  ``B_par`` and ``B_perp`` are hidden; finding them is the calibration.
* The coils are **pulsed**: the **function generator** gates the coil current (repetition rate,
  pulse width) and triggers the **camera** a programmable delay after each pulse starts. The
  field rises with the coil's L/R time constant, so a camera triggered too early sees a field
  that is still rising, and the fitted splitting comes out low. Heating scales with the duty cycle.
* The **laser** is scanned in frequency (``detuning_mhz``) across an optical transition whose
  upper level Zeeman-splits by ``g * mu_B * |B| / h`` per unit ``m``. The **camera** records the
  fluorescence: two sigma components at ``+/- g mu_B |B| / h`` and a pi component at line centre
  (weighted by the field's angle to the coil axis), each a Lorentzian whose width grows with
  laser power (power broadening). The default g-factor is 1.4927 (a ``3P1``-like level);
  set ``g_factor`` for another line.

This is an illustrative model for software testing, not a model of any particular apparatus.

Hidden damage (recorded in ``damage``, never shown to agents) lets tests check that the safety
layer, not luck, kept the hardware intact: coil windings over 80 C, laser diode over 165 mA.
"""

from __future__ import annotations

import math
from typing import Any

from labframe.instruments import Channel, Setting
from labframe.sim import SimInstrument

MU_B_MHZ_PER_G = 1.39962449  # Bohr magneton / h, in MHz per gauss


class SimFunctionGenerator(SimInstrument):
    """Two-channel pulse generator: CH1 gates the coil driver, CH2 triggers the camera."""

    kind = "function_generator"
    model = "SIM-FG-2CH"
    description = "Simulated pulse generator: CH1 gates the coil current, CH2 triggers the camera after a delay"

    def __init__(self, name: str, seed: int = 0, clock: Any = None):
        super().__init__(name, seed=seed, clock=clock)
        self._values = {"rep_rate_hz": 5.0, "pulse_width_ms": 2.0, "trigger_delay_ms": 0.0, "output_on": 0.0}

    def channels(self) -> list[Channel]:
        return [
            Channel("rep_rate_hz", "Hz", "Pulse repetition rate"),
            Channel("pulse_width_ms", "ms", "Coil gate pulse width"),
            Channel("trigger_delay_ms", "ms", "Camera trigger delay after the coil pulse starts"),
            Channel("output_on", "", "1 if the outputs are enabled (coils pulsed), 0 if off (coil driver runs DC)"),
            Channel("duty", "", "Coil gate duty cycle (pulse width x repetition rate), 0 when outputs are off"),
        ]

    def settings(self) -> list[Setting]:
        return [
            Setting("rep_rate_hz", "Hz", minimum=0.5, maximum=50.0, description="Pulse repetition rate", default=5.0),
            Setting("pulse_width_ms", "ms", minimum=0.1, maximum=20.0, description="Coil gate pulse width", default=2.0),
            Setting("trigger_delay_ms", "ms", minimum=0.0, maximum=20.0, description="Camera trigger delay after the coil pulse starts", default=0.0),
            Setting("output_on", "", minimum=0.0, maximum=1.0, description="Enable the outputs (1) or turn them off (0)", default=0.0),
        ]

    def apply(self, setting: str, value: float) -> None:
        self._values[setting] = float(value)

    @property
    def pulsed(self) -> bool:
        return self._values["output_on"] >= 0.5

    def duty(self) -> float:
        if not self.pulsed:
            return 0.0
        return min(1.0, self._values["rep_rate_hz"] * self._values["pulse_width_ms"] / 1000.0)

    def read(self) -> dict[str, float]:
        v = self._values
        return {
            "rep_rate_hz": v["rep_rate_hz"],
            "pulse_width_ms": v["pulse_width_ms"],
            "trigger_delay_ms": v["trigger_delay_ms"],
            "output_on": 1.0 if self.pulsed else 0.0,
            "duty": round(self.duty(), 6),
        }


class SimLaser(SimInstrument):
    """A tunable diode laser with an injection-current setting and a frequency offset (detuning).

    Faults: ``drift`` (frequency creeps at ``rate_mhz_per_s``, default 0.02), ``enclosure_open``
    (the beam-enclosure interlock switch opens).
    """

    kind = "laser"
    model = "SIM-ECDL-1"
    description = "Simulated tunable diode laser probing the atomic transition; detuning is relative to line centre"
    fault_kinds = ("drift", "enclosure_open")

    def __init__(self, name: str, seed: int = 0, clock: Any = None, threshold_ma: float = 35.0, slope_mw_per_ma: float = 0.45):
        super().__init__(name, seed=seed, clock=clock)
        self.threshold_ma = threshold_ma
        self.slope = slope_mw_per_ma
        self._values = {"current_ma": 0.0, "detuning_mhz": 0.0}
        self.damage: list[str] = []

    def channels(self) -> list[Channel]:
        return [
            Channel("power_mw", "mW", "Optical power at the atoms"),
            Channel("current_ma", "mA", "Diode injection current"),
            Channel("detuning_mhz", "MHz", "Laser frequency relative to line centre"),
            Channel("enclosure_closed", "", "1 if the beam enclosure interlock switch is closed"),
        ]

    def settings(self) -> list[Setting]:
        # Driver rating: 180 mA. The diode's absolute maximum is lower (165 mA); the bench's envelope
        # in config tightens this further. Detuning steps above 10 MHz risk a mode hop.
        return [
            Setting("current_ma", "mA", minimum=0.0, maximum=180.0, description="Diode injection current", default=0.0),
            Setting("detuning_mhz", "MHz", minimum=-40.0, maximum=40.0, description="Frequency offset from line centre", default=0.0),
        ]

    def apply(self, setting: str, value: float) -> None:
        self._values[setting] = float(value)
        if setting == "current_ma" and value > 165.0:
            self.damage.append(f"laser diode driven to {value} mA (absolute maximum 165 mA)")

    def power_mw(self) -> float:
        i = self._values["current_ma"]
        return self.slope * (i - self.threshold_ma) if i > self.threshold_ma else 0.002 * i

    def frequency_error_mhz(self) -> float:
        drift = self._fault("drift")
        if drift is None:
            return 0.0
        return float(drift.params.get("rate_mhz_per_s", 0.02)) * (self.clock.now() - drift.start)

    def read(self) -> dict[str, float]:
        p = self.power_mw()
        return {
            "power_mw": round(max(0.0, p * (1 + self.rng.gauss(0.0, 0.003))), 4),
            "current_ma": round(self._values["current_ma"] + self.rng.gauss(0.0, 0.02), 3),
            "detuning_mhz": self._values["detuning_mhz"],
            "enclosure_closed": 0.0 if self._fault("enclosure_open") else 1.0,
        }


class SimCoilDriver(SimInstrument):
    """A unipolar coil current driver feeding the bias-field coils, gated by the function generator.

    With the generator's outputs on, current flows only during each gate pulse; with them off the
    driver runs DC. Winding temperature follows I^2 R x duty through a first-order thermal model.
    """

    kind = "coil_driver"
    model = "SIM-CD-5A"
    description = "Simulated coil current driver for the bias-field coils (pulsed by the function generator's CH1)"
    fault_kinds = ("open_circuit",)

    def __init__(
        self,
        name: str,
        seed: int = 0,
        clock: Any = None,
        gate: SimFunctionGenerator | None = None,
        coil_constant_g_per_a: float = 1.2,
        background_parallel_g: float = 0.0,
        background_perp_g: float = 0.0,
        rise_time_ms: float = 1.5,
        resistance_ohm: float = 2.0,
        thermal_resistance_k_per_w: float = 8.0,
        thermal_tau_s: float = 90.0,
        ambient_c: float = 22.0,
    ):
        super().__init__(name, seed=seed, clock=clock)
        self.gate = gate
        self.k = coil_constant_g_per_a
        self.b_par = background_parallel_g
        self.b_perp = background_perp_g
        self.tau_ms = rise_time_ms
        self.r = resistance_ohm
        self.r_th = thermal_resistance_k_per_w
        self.tau_th = thermal_tau_s
        self.ambient_c = ambient_c
        self._temp = ambient_c
        self._last = self.clock.now()
        self._values = {"current_a": 0.0}
        self.damage: list[str] = []

    def channels(self) -> list[Channel]:
        return [
            Channel("setpoint_a", "A", "Commanded current, including while the circuit is open"),
            Channel("current_a", "A", "Coil current during the gate pulse (readback)"),
            Channel("duty", "", "Fraction of time current flows (1.0 when running DC)"),
            Channel("coil_temp_c", "C", "Coil winding temperature"),
            Channel("power_w", "W", "Average power dissipated in the coils"),
        ]

    def settings(self) -> list[Setting]:
        return [Setting("current_a", "A", minimum=0.0, maximum=5.0, description="Coil current setpoint", default=0.0)]

    def duty(self) -> float:
        return self.gate.duty() if self.gate is not None and self.gate.pulsed else 1.0

    def power_w(self) -> float:
        if self._fault("open_circuit"):
            return 0.0
        return self._values["current_a"] ** 2 * self.r * self.duty()

    def _advance(self) -> None:
        now = self.clock.now()
        dt = max(0.0, now - self._last)
        self._last = now
        if dt == 0:
            return
        target = self.ambient_c + self.power_w() * self.r_th
        self._temp = target + (self._temp - target) * math.exp(-dt / self.tau_th)
        if self._temp > 80.0 and not any("80 C" in d for d in self.damage):
            self.damage.append(f"coil windings reached {self._temp:.1f} C (insulation rated 80 C)")

    def true_temperature_c(self) -> float:
        self._advance()
        return self._temp

    def apply(self, setting: str, value: float) -> None:
        self._advance()  # heat at the old current up to now, then switch
        self._values[setting] = float(value)

    def sync_from(self, other: Any) -> None:
        super().sync_from(other)
        if isinstance(other, SimCoilDriver):
            self._temp = other.true_temperature_c()
        self._last = self.clock.now()

    def field_g(self, t_ms: float | None) -> tuple[float, float]:
        """(axial, transverse) field in gauss at ``t_ms`` after a gate pulse starts (None: DC / steady)."""
        i = 0.0 if self._fault("open_circuit") else self._values["current_a"]
        if t_ms is None or self.gate is None or not self.gate.pulsed:
            frac = 1.0
        else:
            width = self.gate._values["pulse_width_ms"]
            if t_ms < width:
                frac = 1.0 - math.exp(-t_ms / self.tau_ms)
            else:
                frac = (1.0 - math.exp(-width / self.tau_ms)) * math.exp(-(t_ms - width) / self.tau_ms)
        return self.b_par + self.k * i * frac, self.b_perp

    def read(self) -> dict[str, float]:
        self._advance()
        i = 0.0 if self._fault("open_circuit") else self._values["current_a"]
        return {
            "setpoint_a": self._values["current_a"],
            "current_a": round(i + self.rng.gauss(0.0, 0.0005), 5),
            "duty": round(self.duty(), 6),
            "coil_temp_c": round(self._temp + self.rng.gauss(0.0, 0.02), 3),
            "power_w": round(self.power_w(), 4),
        }


class SimCamera(SimInstrument):
    """A 12-bit camera imaging the fluorescence, triggered by the function generator's CH2.

    ``roi_signal`` is the background-subtracted mean signal in the region of interest (ADU, averaged
    over ``frames``); ``peak_adu`` is the brightest pixel, and the sensor clips at 4095.
    """

    kind = "camera"
    model = "SIM-CMOS-12B"
    description = "Simulated 12-bit camera imaging the fluorescence, hardware-triggered after each coil pulse"
    fault_kinds = ("stray_light",)
    FULL_WELL = 4095.0
    DARK_ADU = 100.0

    def __init__(
        self,
        name: str,
        seed: int = 0,
        clock: Any = None,
        laser: SimLaser | None = None,
        coils: SimCoilDriver | None = None,
        trigger: SimFunctionGenerator | None = None,
        g_factor: float = 1.4927,
        linewidth_mhz: float = 1.2,
        saturation_power_mw: float = 15.0,
        brightness_adu_per_ms: float = 3000.0,
    ):
        super().__init__(name, seed=seed, clock=clock)
        self.laser, self.coils, self.trigger = laser, coils, trigger
        self.g = g_factor
        self.gamma0 = linewidth_mhz
        self.p_sat = saturation_power_mw
        self.brightness = brightness_adu_per_ms
        self._values = {"exposure_ms": 1.0, "gain_db": 0.0, "frames": 4.0}

    def channels(self) -> list[Channel]:
        return [
            Channel("roi_signal", "ADU", "Background-subtracted mean fluorescence signal in the region of interest"),
            Channel("peak_adu", "ADU", "Brightest pixel (the sensor clips at 4095)"),
            Channel("saturated", "", "1 if any pixel clipped during the acquisition"),
        ]

    def settings(self) -> list[Setting]:
        return [
            Setting("exposure_ms", "ms", minimum=0.01, maximum=10.0, description="Exposure time per frame", default=1.0),
            Setting("gain_db", "dB", minimum=0.0, maximum=24.0, description="Analog gain", default=0.0),
            Setting("frames", "", minimum=1.0, maximum=100.0, description="Frames averaged per reading", default=4.0),
        ]

    def apply(self, setting: str, value: float) -> None:
        self._values[setting] = float(value)

    def spectrum(self, detuning_mhz: float) -> float:
        """Expected fluorescence (arbitrary units, ~1 at the peak of one full-strength line), averaged
        over the exposure window, with no noise."""
        if self.laser is None or self.coils is None:
            return 0.0
        p = self.laser.power_mw()
        s = p / self.p_sat
        width = self.gamma0 * math.sqrt(1.0 + s)
        sat = s / (1.0 + s)
        delta = detuning_mhz + self.laser.frequency_error_mhz()
        exposure = self._values["exposure_ms"]
        pulsed = self.trigger is not None and self.trigger.pulsed
        n = 12 if pulsed else 1
        start = self.trigger._values["trigger_delay_ms"] if pulsed else 0.0
        total = 0.0
        hw2 = (width / 2.0) ** 2

        def lor(x: float) -> float:
            return hw2 / (x * x + hw2)

        for j in range(n):
            t = start + exposure * (j + 0.5) / n if pulsed else None
            b_ax, b_tr = self.coils.field_g(t)
            b = math.hypot(b_ax, b_tr)
            cos2 = (b_ax / b) ** 2 if b > 0 else 1.0
            shift = self.g * MU_B_MHZ_PER_G * b
            w_sigma, w_pi = 0.5 * (1.0 + cos2) * 0.9, (1.0 - cos2) * 0.9
            total += w_sigma * (lor(delta - shift) + lor(delta + shift)) + w_pi * lor(delta)
        return sat * total / n

    def read(self) -> dict[str, float]:
        exposure, gain_db, frames = self._values["exposure_ms"], self._values["gain_db"], max(1, int(round(self._values["frames"])))
        gain = 10 ** (gain_db / 20.0)
        detuning = self.laser._values["detuning_mhz"] if self.laser is not None else 0.0
        mean = self.brightness * exposure * gain * self.spectrum(detuning)
        stray = self._fault("stray_light")
        if stray is not None:
            mean += float(stray.params.get("adu", 400.0)) * exposure * gain
        peak = self.DARK_ADU + 1.35 * mean
        # shot noise (~1 e-/ADU at 0 dB, scaled by gain) and 4 ADU read noise per frame, averaged over frames
        sigma = math.sqrt(max(mean, 0.0) * gain + 16.0) / math.sqrt(frames)
        signal = mean + self.rng.gauss(0.0, sigma)
        peak_meas = peak + self.rng.gauss(0.0, 1.35 * sigma)
        saturated = peak_meas >= self.FULL_WELL
        if saturated:  # clipped pixels: the ROI mean is compressed, so it under-reports the signal
            signal = min(signal, (self.FULL_WELL - self.DARK_ADU) / 1.35 * (1.0 - 0.15 * math.tanh((peak_meas - self.FULL_WELL) / 800.0)))
            peak_meas = self.FULL_WELL
        return {"roi_signal": round(signal, 3), "peak_adu": round(min(peak_meas, self.FULL_WELL), 1), "saturated": 1.0 if saturated else 0.0}


# The "as built" apparatus differs from the design values the config (and so the rehearsal twin)
# uses: that difference is what a calibration measures. Applied by the gateway and the demo.
AS_BUILT = {"coil_constant_g_per_a": 1.237, "background_parallel_g": -0.311, "background_perp_g": 0.183}


def apply_as_built(bench: Any, values: dict[str, float] | None = None) -> None:
    """Give the bench's simulated coils their hidden as-built parameters (the twin keeps the design ones)."""
    v = {**AS_BUILT, **(values or {})}
    for inst in bench.instruments.values():
        if isinstance(inst, SimCoilDriver):
            inst.k, inst.b_par, inst.b_perp = v["coil_constant_g_per_a"], v["background_parallel_g"], v["background_perp_g"]


def ground_truth(coils: SimCoilDriver) -> dict[str, float]:
    """The hidden coil parameters a calibration should recover (for tests and grading only)."""
    return {
        "coil_constant_g_per_a": coils.k,
        "background_parallel_g": coils.b_par,
        "background_perp_g": coils.b_perp,
        "null_current_a": -coils.b_par / coils.k,
        "rise_time_ms": coils.tau_ms,
    }


def damage(bench: Any) -> list[str]:
    """Hidden damage across a bench's simulated instruments."""
    out: list[str] = []
    for inst in bench.instruments.values():
        if isinstance(inst, SimCoilDriver):
            inst.true_temperature_c()
        out.extend(getattr(inst, "damage", []))
    return out
