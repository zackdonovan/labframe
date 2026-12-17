"""Run instruments through the driver libraries labs already use.

* :mod:`labframe.adapters.pymeasure`  :class:`PyMeasureInstrument` wraps any
  PyMeasure ``Instrument`` (``pip install "labframe[pymeasure]"``).
* :mod:`labframe.adapters.qcodes`     :class:`QcodesInstrument` wraps any QCoDeS
  instrument (``pip install "labframe[qcodes]"``).

Each adapter maps driver attributes/parameters onto Labframe channels and
settings. The Bench still enforces every envelope; the adapters make sure an
envelope never claims more than the driver itself validates (the effective
minimum/maximum is the intersection of the config's and the driver's range).
Each module also has a ``discover()`` helper that lists what a driver offers,
to help write the config. Neither library is imported until it is needed.
"""

from __future__ import annotations

import importlib
from typing import Any

_ADAPTERS = {
    "PyMeasureInstrument": "labframe.adapters.pymeasure",
    "QcodesInstrument": "labframe.adapters.qcodes",
}

__all__ = list(_ADAPTERS)


def __getattr__(name: str) -> Any:  # lazy: importing labframe.adapters never imports a driver library
    if name in _ADAPTERS:
        return getattr(importlib.import_module(_ADAPTERS[name]), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


# --- helpers shared by the adapters (no driver-library imports) ---------------------

SETTING_FIELDS = ("unit", "minimum", "maximum", "max_step", "approval_above", "min_interval_s", "description", "default")


def import_object(path: str, what: str, hint: str) -> Any:
    """``"pkg.mod:Name"`` or ``"pkg.mod.Name"`` -> the object, with an install hint on ImportError."""
    module, _, attr = path.partition(":")
    if not attr:
        module, _, attr = path.rpartition(".")
    if not module or not attr:
        raise ValueError(f"{what} {path!r} must look like 'package.module:Class' or 'package.module.Class'")
    try:
        mod = importlib.import_module(module)
    except ImportError as exc:
        raise ImportError(f"could not import {what} module {module!r}: {exc}; {hint}") from exc
    try:
        return getattr(mod, attr)
    except AttributeError:
        raise ImportError(f"{what} module {module!r} has no attribute {attr!r}") from None


def as_float(value: Any, where: str) -> float:
    """A driver reading as a float (bools read as 0/1); lists, strings, and other non-scalars are refused."""
    if isinstance(value, bool):
        return 1.0 if value else 0.0
    try:
        out = float(value)
    except (TypeError, ValueError):
        raise TypeError(
            f"{where} returned {type(value).__name__} {value!r}, not a number "
            "(channels and settings must be scalar numeric values)"
        ) from None
    return out


def scaled_range(rng: tuple[float | None, float | None] | None, scale: float) -> tuple[float | None, float | None] | None:
    """A device-unit range in Labframe units (Labframe value = device value * scale)."""
    if rng is None:
        return None
    lo, hi = (None if x is None else x * scale for x in rng)
    if scale < 0:
        lo, hi = hi, lo
    return lo, hi


def check_setting_spec(owner: str, sname: str, spec: Any, required: str, extra: set[str]) -> dict[str, Any]:
    if not isinstance(spec, dict) or not spec.get(required):
        raise ValueError(f"{owner}: setting {sname!r} needs {required!r}")
    unknown = set(spec) - set(SETTING_FIELDS) - extra - {required}
    if unknown:
        raise ValueError(f"{owner}: setting {sname!r} has unknown keys {sorted(unknown)}")
    if float(spec.get("scale", 1.0)) == 0:
        raise ValueError(f"{owner}: setting {sname!r} has scale 0")
    return dict(spec)


def intersect_envelope(
    owner: str,
    sname: str,
    spec: dict[str, Any],
    driver_range: tuple[float | None, float | None] | None,
    description: str = "",
) -> Any:
    """Build the :class:`~labframe.instruments.Setting` whose range is config ∩ driver.

    The effective envelope never exceeds what the driver itself validates: a
    configured minimum/maximum outside the driver's range is clipped to it, and a
    missing one is taken from the driver.
    """
    from labframe.instruments import Setting

    lo = None if spec.get("minimum") is None else float(spec["minimum"])
    hi = None if spec.get("maximum") is None else float(spec["maximum"])
    if driver_range is not None:
        dlo, dhi = driver_range
        if dlo is not None:
            lo = dlo if lo is None else max(lo, dlo)
        if dhi is not None:
            hi = dhi if hi is None else min(hi, dhi)
    if lo is not None and hi is not None and lo > hi:
        raise ValueError(
            f"{owner}: setting {sname!r}: the configured range [{spec.get('minimum')}, {spec.get('maximum')}] "
            f"does not overlap the driver's range {list(driver_range or ())}"
        )
    default = spec.get("default")
    if default is not None and ((lo is not None and default < lo) or (hi is not None and default > hi)):
        raise ValueError(f"{owner}: setting {sname!r}: default {default} is outside the effective range [{lo}, {hi}]")
    fields = {k: spec[k] for k in ("unit", "max_step", "approval_above", "min_interval_s", "default") if k in spec}
    return Setting(sname, minimum=lo, maximum=hi, description=spec.get("description") or description, **fields)
