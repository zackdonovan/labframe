"""Instrument abstraction: typed channels, writable settings, and safety envelopes.

Every instrument, simulated or real, exposes the same small surface:

* ``channels()``  what can be measured (name, unit)
* ``settings()``  what can be changed, each with a safety envelope
* ``read()``      one measurement of every channel
* ``apply()``     change one setting (only ever called by the Bench, after checks)

Agents never call ``apply`` directly. The :class:`~labframe.bench.Bench` checks
every request against the setting's envelope first, so the limits hold no matter
what model, script, or person is driving.
"""

from __future__ import annotations

import math
import numbers
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field, fields, replace
from typing import Any


class SafetyError(Exception):
    """A requested action falls outside an instrument's safety envelope."""

    def __init__(self, message: str, *, rule: str, details: dict[str, Any] | None = None):
        super().__init__(message)
        self.rule = rule
        self.details = details or {}


def as_finite(value: Any) -> float | None:
    """``value`` as a finite float, or None if it isn't a real, finite number.

    Booleans are refused (``True`` is an ``int`` in Python, but never a setpoint), as are
    strings, NaN, +/-inf, and integers too large for a float. numpy scalars are accepted.
    """
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        return None
    try:
        f = float(value)
    except (OverflowError, ValueError, TypeError):
        return None
    return f if math.isfinite(f) else None


def safe_repr(value: Any, limit: int = 120) -> Any:
    """A value fit for a ledger: plain numbers as they are, anything else as a short repr."""
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return value if as_finite(value) is not None else repr(value)
    r = repr(value)
    return r if len(r) <= limit else r[: limit - 3] + "..."


@dataclass(frozen=True)
class Channel:
    """A measurable quantity."""

    name: str
    unit: str = ""
    description: str = ""


@dataclass(frozen=True)
class Setting:
    """A writable parameter and the envelope it must stay inside.

    ``minimum``/``maximum`` bound the value. ``max_step`` bounds how far one
    request may move it from its current value (no slamming a heater from 10 to
    90 C in one go). ``approval_above`` marks the region where a person must
    approve before the change is applied. ``min_interval_s`` rate-limits changes.
    ``free_toward_default`` (opt-in) lets a change skip ``max_step`` when it moves the
    value toward ``default`` without passing it (e.g. a supply at 3.4 V straight back
    to 0 V); the range, approvals, and interlocks still apply.
    """

    name: str
    unit: str = ""
    minimum: float | None = None
    maximum: float | None = None
    max_step: float | None = None
    approval_above: float | None = None
    min_interval_s: float | None = None
    description: str = ""
    default: float | None = None
    free_toward_default: bool = False

    def check(self, value: float, current: float | None) -> None:
        """Raise :class:`SafetyError` if ``value`` violates the envelope."""
        checked = as_finite(value)
        if checked is None:
            raise SafetyError(
                f"{self.name}: value must be a finite number, got {safe_repr(value)}",
                rule="type",
            )
        value = checked
        current = as_finite(current)
        if self.minimum is not None and value < self.minimum:
            raise SafetyError(
                f"{self.name}={value}{self.unit} is below the minimum {self.minimum}{self.unit}",
                rule="minimum",
                details={"minimum": self.minimum, "requested": value},
            )
        if self.maximum is not None and value > self.maximum:
            raise SafetyError(
                f"{self.name}={value}{self.unit} exceeds the maximum {self.maximum}{self.unit}",
                rule="maximum",
                details={"maximum": self.maximum, "requested": value},
            )
        if self.max_step is not None and current is not None and abs(value - current) > self.max_step + 1e-12:
            if self.free_toward_default and self.moves_toward_default(value, current):
                return
            raise SafetyError(
                f"{self.name}: a change from {current}{self.unit} to {value}{self.unit} "
                f"exceeds the max step of {self.max_step}{self.unit}",
                rule="max_step",
                details={"max_step": self.max_step, "current": current, "requested": value},
            )

    def moves_toward_default(self, value: float, current: float) -> bool:
        """True if ``value`` lies between ``current`` and ``default`` (inclusive): a move
        back toward the safe value that does not overshoot it."""
        d = as_finite(self.default)
        if d is None:
            return False
        return min(d, current) - 1e-12 <= value <= max(d, current) + 1e-12

    def needs_approval(self, value: float) -> bool:
        return self.approval_above is not None and value > self.approval_above

    def validate(self, owner: str = "") -> None:
        """Raise ValueError if the envelope itself is unsound (it would make checks meaningless).

        Bounds must be finite numbers, ``minimum <= maximum``, ``max_step`` positive,
        ``min_interval_s`` not negative, and the safe ``default`` (where an emergency stop
        drives the instrument, without any checks) inside the range.
        """
        where = f"{owner}.{self.name}" if owner else self.name
        for fname in ("minimum", "maximum", "max_step", "approval_above", "min_interval_s", "default"):
            v = getattr(self, fname)
            if v is not None and as_finite(v) is None:
                raise ValueError(f"{where}: envelope field {fname} must be a finite number, got {v!r}")
        if self.minimum is not None and self.maximum is not None and self.minimum > self.maximum:
            raise ValueError(f"{where}: minimum {self.minimum} is above maximum {self.maximum}")
        if self.max_step is not None and self.max_step <= 0:
            raise ValueError(f"{where}: max_step must be positive, got {self.max_step}")
        if self.min_interval_s is not None and self.min_interval_s < 0:
            raise ValueError(f"{where}: min_interval_s must not be negative, got {self.min_interval_s}")
        if self.default is not None and (
            (self.minimum is not None and self.default < self.minimum) or (self.maximum is not None and self.default > self.maximum)
        ):
            raise ValueError(
                f"{where}: the safe default {self.default} is outside the envelope [{self.minimum}, {self.maximum}]; "
                "an emergency stop would drive the instrument there"
            )
        if not isinstance(self.free_toward_default, bool):
            raise ValueError(f"{where}: free_toward_default must be true or false")

    def to_dict(self) -> dict[str, Any]:
        return {k: v for k, v in asdict(self).items() if v not in (None, "") and not (k == "free_toward_default" and v is False)}


_TIGHTER = {"minimum": max, "maximum": min, "max_step": min, "approval_above": min, "min_interval_s": max}


def tighten(base: Setting, override: dict[str, Any]) -> Setting:
    """``base`` with ``override`` applied, never looser than ``base``.

    ``minimum`` and ``min_interval_s`` can only rise; ``maximum``, ``max_step``, and
    ``approval_above`` can only fall; none can be removed (null) where ``base`` has one.
    A driver's limits are code (reviewed, often the device's rating), so loosening one
    belongs in the driver or profile, not in a YAML edit. Other fields (``default``,
    ``description``, ``free_toward_default``) are taken from the override as given.
    """
    merged = replace(base, **override)
    keep: dict[str, Any] = {}
    for fname, pick in _TIGHTER.items():
        was, new = getattr(base, fname), getattr(merged, fname)
        if was is None or new is was:
            continue
        f_new = as_finite(new)
        if f_new is None or pick(f_new, float(was)) != f_new:
            keep[fname] = was
    return replace(merged, **keep) if keep else merged


@dataclass
class InstrumentInfo:
    name: str
    kind: str
    model: str
    description: str
    channels: list[Channel] = field(default_factory=list)
    settings: list[Setting] = field(default_factory=list)
    simulated: bool = False


class Instrument(ABC):
    """Base class for anything the Bench can control or read."""

    kind: str = "instrument"
    model: str = "generic"
    description: str = ""
    simulated: bool = False

    def __init__(self, name: str):
        self.name = name
        self._values: dict[str, float] = {}

    # --- what drivers implement -------------------------------------------------
    @abstractmethod
    def channels(self) -> list[Channel]: ...

    def settings(self) -> list[Setting]:
        return []

    @abstractmethod
    def read(self) -> dict[str, float]:
        """Return one reading of every channel."""

    def apply(self, setting: str, value: float) -> None:
        """Change a setting on the device. Called only after safety checks."""
        raise NotImplementedError(f"{self.name} has no writable settings")

    def close(self) -> None:  # pragma: no cover - default no-op
        pass

    # --- shared behaviour ----------------------------------------------------------
    def envelope_settings(self) -> list[Setting]:
        """The settings with any envelope overrides from the bench config applied.

        A lab tightens a driver's envelope in config (``envelope:`` under an
        instrument) to encode what it knows about the device under test. Overrides
        are intersected with the driver's own limits (:func:`tighten`), so config can
        never make the envelope looser than the driver declares.
        """
        overrides = getattr(self, "envelope_overrides", None) or {}
        out = []
        for s in self.settings():
            o = overrides.get(s.name)
            out.append(tighten(s, o) if o else s)
        return out

    def set_envelope_overrides(self, overrides: dict[str, dict[str, Any]]) -> None:
        """Apply config overrides (intersected with the driver's limits; see :func:`tighten`).

        Unknown settings or fields, non-numeric limits, and a result that isn't a sound
        envelope (e.g. a safe ``default`` outside the effective range) are refused.
        """
        declared = {s.name: s for s in self.settings()}
        allowed = {f.name for f in fields(Setting)} - {"name", "unit"}
        for setting, o in overrides.items():
            if setting not in declared:
                raise KeyError(f"{self.name}: envelope override for unknown setting {setting!r}")
            bad = set(o) - allowed
            if bad:
                raise ValueError(f"{self.name}.{setting}: unknown envelope fields {sorted(bad)}")
            for fname in _TIGHTER:
                if o.get(fname) is not None and as_finite(o[fname]) is None:
                    raise ValueError(f"{self.name}.{setting}: envelope field {fname} must be a finite number, got {o[fname]!r}")
            tighten(declared[setting], o).validate(self.name)
        self.envelope_overrides = {k: dict(v) for k, v in overrides.items()}

    def setting(self, name: str) -> Setting:
        for s in self.envelope_settings():
            if s.name == name:
                return s
        known = ", ".join(s.name for s in self.settings()) or "none"
        raise KeyError(f"{self.name} has no setting {name!r} (settings: {known})")

    def apply_default(self, setting: str, value: float) -> None:
        """Apply a safe default. Raise if the device failed or completion is uncertain."""
        self.apply(setting, value)

    def enable_setpoints(self, setting: str, value: float) -> dict[str, float]:
        """Fresh setpoints this change would activate, for range, interlock and lease checks."""
        return {}

    def current_settings(self) -> dict[str, float]:
        return dict(self._values)

    def info(self) -> InstrumentInfo:
        return InstrumentInfo(
            name=self.name,
            kind=self.kind,
            model=self.model,
            description=self.description,
            channels=self.channels(),
            settings=self.envelope_settings(),
            simulated=self.simulated,
        )

    def describe(self) -> dict[str, Any]:
        info = self.info()
        return {
            "name": info.name,
            "kind": info.kind,
            "model": info.model,
            "description": info.description,
            "simulated": info.simulated,
            "channels": [asdict(c) for c in info.channels],
            "settings": [s.to_dict() for s in info.settings],
            "current_settings": self.current_settings(),
        }
