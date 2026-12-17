"""Run any QCoDeS instrument on the Bench.

QCoDeS drivers expose parameters (``dac.ch1``, ``smu.smua.volt``) with units and
validators. :class:`QcodesInstrument` maps them onto Labframe channels (read with
``param.get()``) and settings (written with ``param.set()``)::

    source:
      driver: labframe.adapters.qcodes:QcodesInstrument
      options:
        driver: "qcodes.instrument_drivers.yokogawa:YokogawaGS200"
        driver_kwargs: {address: "GPIB0::1::INSTR"}
        kind: voltage_source
        channels:
          voltage_v: {parameter: voltage}           # unit defaults to the parameter's unit
        settings:
          voltage_v: {parameter: voltage, minimum: 0, maximum: 5, max_step: 0.5, default: 0}

Parameters inside submodules and channels use dotted paths (``"ch1.voltage"``,
``"smua.volt"``; a number indexes a channel list: ``"channels.0.voltage"``).

**Envelope rule.** The effective envelope never exceeds the parameter's own
validators: the configured ``minimum``/``maximum`` are intersected with the range
of its ``Numbers``/``Ints`` validator (numeric ``Enum`` and ``MultiType``
combinations count too), and a missing one is taken from the validator.

The driver is constructed on first use, under a unique QCoDeS instrument name
(``labframe_<name>``, or ``labframe_<name>_2`` if that is taken), since QCoDeS
refuses two live instruments with the same name. :meth:`QcodesInstrument.close`
calls the driver's ``close()``, which removes it from QCoDeS's registry. Use
:func:`discover` on a constructed instrument to list its parameters.

Needs QCoDeS (``pip install "labframe[qcodes]"``).
"""

from __future__ import annotations

import logging
import math
import re
import threading
from typing import Any

from labframe.adapters import as_float, check_setting_spec, import_object, intersect_envelope, scaled_range
from labframe.instruments import Channel, Instrument, Setting

logger = logging.getLogger("labframe")

_INSTALL_HINT = 'install it with `pip install "labframe[qcodes]"` (or `pip install qcodes`)'
_UNBOUNDED_INT = 2**62  # qcodes' Ints default to +-(2**63 - 1): treat as no bound
_NON_NUMERIC = frozenset({"Strings", "Arrays", "ComplexNumbers", "Lists", "Sequence", "Dict", "Callable", "Nothing", "OnOff"})


def _qcodes() -> Any:
    try:
        import qcodes.instrument
        import qcodes.parameters
        import qcodes.validators
    except ImportError as exc:
        raise ImportError(f"QcodesInstrument needs qcodes; {_INSTALL_HINT}") from exc
    return qcodes


# --- validators ---------------------------------------------------------------------------


def _bound(x: Any) -> float | None:
    if x is None:
        return None
    x = float(x)
    if math.isinf(x) or abs(x) >= _UNBOUNDED_INT:
        return None
    return x


def _validator_range(v: Any) -> tuple[float | None, float | None] | None:
    """The numeric (min, max) one validator enforces, or None if it bounds nothing numeric."""
    name = type(v).__name__
    children = getattr(v, "_validators", None)
    if name == "MultiTypeAnd" and children:
        return _intersect([_validator_range(c) for c in children])
    if name in ("MultiType", "MultiTypeOr") and children:  # accepts what any child accepts: the union
        numeric = [c for c in children if _accepts_numbers(c)]
        ranges = [_validator_range(c) for c in numeric]
        if not ranges or any(r is None for r in ranges):
            return None
        los, his = [r[0] for r in ranges], [r[1] for r in ranges]  # type: ignore[index]
        lo = None if None in los else min(los)  # type: ignore[type-var]
        hi = None if None in his else max(his)  # type: ignore[type-var]
        return None if lo is None and hi is None else (lo, hi)
    if hasattr(v, "min_value") and hasattr(v, "max_value"):  # Numbers, Ints, PermissiveInts, Multiples, ...
        lo, hi = _bound(v.min_value), _bound(v.max_value)
        return None if lo is None and hi is None else (lo, hi)
    if name == "Enum":
        nums = [float(x) for x in getattr(v, "valid_values", ()) if isinstance(x, (int, float))]
        return (min(nums), max(nums)) if nums else None
    return None


def _accepts_numbers(v: Any) -> bool:
    name = type(v).__name__
    if name == "Enum":
        return any(isinstance(x, (int, float)) and not isinstance(x, bool) for x in getattr(v, "valid_values", ()))
    return name not in _NON_NUMERIC and name not in ("Strings", "Bool")


def _intersect(ranges: list[tuple[float | None, float | None] | None]) -> tuple[float | None, float | None] | None:
    lo: float | None = None
    hi: float | None = None
    found = False
    for r in ranges:
        if r is None:
            continue
        found = True
        if r[0] is not None:
            lo = r[0] if lo is None else max(lo, r[0])
        if r[1] is not None:
            hi = r[1] if hi is None else min(hi, r[1])
    return (lo, hi) if found else None


def _validators(param: Any) -> tuple[Any, ...]:
    vs = getattr(param, "validators", None)
    if vs is None:
        vs = (param.vals,) if getattr(param, "vals", None) is not None else ()
    return tuple(vs)


def parameter_range(param: Any) -> tuple[float | None, float | None] | None:
    """The numeric range every validator of ``param`` allows (they must all pass), or None."""
    return _intersect([_validator_range(v) for v in _validators(param)])


def resolve_parameter(instrument: Any, path: str) -> Any:
    """``"ch1.voltage"`` -> the parameter, walking parameters, submodules, channel lists, and attributes."""
    qc = _qcodes()
    obj = instrument
    for part in path.split("."):
        params = getattr(obj, "parameters", None) or {}
        subs = getattr(obj, "submodules", None) or {}
        if part in params:
            nxt = params[part]
        elif part in subs:
            nxt = subs[part]
        elif part.isdigit() and hasattr(obj, "__getitem__"):
            nxt = obj[int(part)]
        else:
            nxt = getattr(obj, part, None)
        if nxt is None:
            known = sorted(set(params) | set(subs))
            raise KeyError(f"{getattr(instrument, 'name', instrument)!r} has no parameter or submodule {part!r} in {path!r} (has: {', '.join(known)})")
        obj = nxt
    if not isinstance(obj, qc.parameters.ParameterBase):
        raise TypeError(f"{path!r} is a {type(obj).__name__}, not a QCoDeS parameter")
    return obj


def _coerce(param: Any, value: float) -> Any:
    """Labframe values are floats; give Ints/Bool-validated parameters what they validate."""
    names = {type(v).__name__ for v in _validators(param)}
    if "Bool" in names:
        return bool(value)
    if names & {"Ints", "Multiples"} and float(value).is_integer():
        return int(value)
    return value


def _unique_qcodes_name(base: str, explicit: bool) -> str:
    qc = _qcodes()
    name = re.sub(r"\W", "_", base)
    if not name or name[0].isdigit():
        name = f"_{name}"
    exists = qc.instrument.Instrument.exist
    if explicit:
        if exists(name):
            raise ValueError(f"a QCoDeS instrument named {name!r} already exists; close it or pick another name")
        return name
    candidate, n = name, 2
    while exists(candidate):
        candidate, n = f"{name}_{n}", n + 1
    return candidate


# --- the adapter ---------------------------------------------------------------------------


class QcodesInstrument(Instrument):
    """A QCoDeS instrument whose parameters become Labframe channels and settings."""

    kind = "qcodes"

    def __init__(
        self,
        name: str,
        driver: str | type | None = None,
        driver_kwargs: dict[str, Any] | None = None,
        instrument: Any = None,
        channels: dict[str, dict[str, Any]] | None = None,
        settings: dict[str, dict[str, Any]] | None = None,
        kind: str | None = None,
        model: str | None = None,
        description: str = "",
        close_instrument: bool | None = None,
    ):
        """
        :param driver: QCoDeS instrument class or import path
            (``"qcodes.instrument_drivers.mock_instruments:DummyInstrument"``).
        :param driver_kwargs: keyword arguments for the driver (``address``, ``pyvisa_sim_file``,
            ``gates``, ...). A ``name`` here is used as the QCoDeS name as is; otherwise a
            unique ``labframe_<name>`` is chosen.
        :param instrument: an already-constructed QCoDeS instrument (instead of ``driver``).
        :param close_instrument: call the driver's ``close()`` on :meth:`close`. Defaults to
            True when this adapter constructed it and False for a passed-in ``instrument``.
        """
        super().__init__(name)
        if (driver is None) == (instrument is None):
            raise ValueError(f"{name}: give exactly one of `driver` (class or import path) or `instrument` (a constructed driver)")
        if isinstance(driver, str):
            self._driver_cls: type = import_object(driver, "QCoDeS driver", _INSTALL_HINT)
        else:
            self._driver_cls = driver if driver is not None else type(instrument)
        if not isinstance(self._driver_cls, type):
            raise TypeError(f"{name}: driver {driver!r} is not a class")
        self.driver_path = f"{self._driver_cls.__module__}:{self._driver_cls.__qualname__}"
        self.driver_kwargs = dict(driver_kwargs or {})
        self._inst: Any = instrument
        self._owns = instrument is None
        self._close_instrument = self._owns if close_instrument is None else bool(close_instrument)
        if kind:
            self.kind = kind
        self._model = model
        self.description = description or f"QCoDeS {self._driver_cls.__name__} ({self._driver_cls.__module__})"
        self._channel_specs = self._validate_channels(channels or {})
        self._setting_specs = {
            s: check_setting_spec(name, s, spec, "parameter", {"scale"}) for s, spec in (settings or {}).items()
        }
        self._lock = threading.RLock()
        self._driver_ranges: dict[str, tuple[float | None, float | None] | None] = {}
        self._channels: list[Channel] = []
        self._settings: list[Setting] = []
        self._described = False
        self._describe_from_config()
        if self._inst is not None:
            self._describe_from_driver()

    # --- config ---------------------------------------------------------------------
    def _validate_channels(self, channels: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
        for cname, spec in channels.items():
            if not isinstance(spec, dict) or not spec.get("parameter"):
                raise ValueError(f"{self.name}: channel {cname!r} needs a 'parameter' (e.g. 'volt' or 'ch1.voltage')")
            unknown = set(spec) - {"parameter", "unit", "scale", "description"}
            if unknown:
                raise ValueError(f"{self.name}: channel {cname!r} has unknown keys {sorted(unknown)}")
        return {k: dict(v) for k, v in channels.items()}

    def _describe_from_config(self) -> None:
        """Channels and envelopes from the config alone (before the driver exists)."""
        self._channels = [Channel(c, s.get("unit", ""), s.get("description", "")) for c, s in self._channel_specs.items()]
        self._settings = [intersect_envelope(self.name, s, spec, None) for s, spec in self._setting_specs.items()]

    def _describe_from_driver(self) -> None:
        """Units, labels, and envelope intersection from the constructed driver's parameters."""
        inst = self._inst
        channels = []
        for cname, spec in self._channel_specs.items():
            p = resolve_parameter(inst, spec["parameter"])
            if not p.gettable:
                raise ValueError(f"{self.name}: channel {cname!r}: parameter {spec['parameter']!r} is not gettable")
            channels.append(Channel(cname, spec.get("unit", getattr(p, "unit", "") or ""), spec.get("description") or getattr(p, "label", "")))
        settings = []
        for sname, spec in self._setting_specs.items():
            p = resolve_parameter(inst, spec["parameter"])
            if not p.settable:
                raise ValueError(f"{self.name}: setting {sname!r}: parameter {spec['parameter']!r} is not settable")
            rng = scaled_range(parameter_range(p), float(spec.get("scale", 1.0)))
            self._driver_ranges[sname] = rng
            if rng is None and spec.get("minimum") is None and spec.get("maximum") is None:
                logger.warning("%s.%s: neither the config nor the parameter's validators bound this setting", self.name, sname)
            full = {**spec, "unit": spec.get("unit", getattr(p, "unit", "") or "")}
            settings.append(intersect_envelope(self.name, sname, full, rng, getattr(p, "label", "")))
        self._channels, self._settings, self._described = channels, settings, True

    # --- connection -------------------------------------------------------------------
    @property
    def instrument(self) -> Any:
        """The QCoDeS instrument, constructed on first use."""
        with self._lock:
            if self._inst is None:
                self._inst = self._construct()
                try:
                    self._describe_from_driver()
                except Exception:
                    self.close()  # a config that doesn't fit the driver must not leak a registered instrument
                    raise
            return self._inst

    def _construct(self) -> Any:
        _qcodes()
        kwargs = dict(self.driver_kwargs)
        explicit = "name" in kwargs
        qname = _unique_qcodes_name(str(kwargs.pop("name", f"labframe_{self.name}")), explicit)
        lib = kwargs.get("visalib")
        if isinstance(lib, str) and lib.endswith("@sim"):
            from labframe.scpi import _resolve_backend

            kwargs["visalib"] = _resolve_backend(lib)
        try:
            inst = self._driver_cls(qname, **kwargs)
        except ImportError as exc:
            raise ImportError(f"{self.name}: constructing {self.driver_path} failed: {exc}") from exc
        except Exception as exc:
            raise ConnectionError(f"{self.name}: could not construct {self.driver_path} as {qname!r}: {exc}") from exc
        self.qcodes_name = qname
        return inst

    def _try_connect(self) -> None:
        if self._inst is None:
            try:
                self.instrument  # noqa: B018
            except (ConnectionError, OSError) as exc:
                logger.warning("%s: describing from config only (could not connect: %s)", self.name, exc)

    def close(self) -> None:
        with self._lock:
            inst = self._inst
            if inst is None or not self._close_instrument:
                return
            if self._owns:
                self._inst = None
                self._described = False
                self._describe_from_config()
            try:
                inst.close()
            except Exception:
                logger.exception("%s: closing %s failed", self.name, self.driver_path)

    # --- Instrument interface ---------------------------------------------------------
    @property
    def model(self) -> str:  # type: ignore[override]
        if self._model:
            return self._model
        self._try_connect()
        if self._inst is not None:
            try:
                idn = self._inst.get_idn()
                parts = [str(idn[k]) for k in ("vendor", "model") if idn.get(k) and not str(idn[k]).startswith("<")]
                if len(parts) == 2 or (parts and parts[0] != "QCoDeS"):  # mock drivers report vendor "QCoDeS" only
                    self._model = " ".join(parts)
                    return self._model
            except Exception:
                pass
        return self._driver_cls.__name__

    def channels(self) -> list[Channel]:
        with self._lock:
            self._try_connect()
            return list(self._channels)

    def settings(self) -> list[Setting]:
        with self._lock:
            self._try_connect()  # the validators live on the instance: connect to intersect with them
            return list(self._settings)

    def read(self) -> dict[str, float]:
        out: dict[str, float] = {}
        with self._lock:
            inst = self.instrument
            for cname, spec in self._channel_specs.items():
                p = resolve_parameter(inst, spec["parameter"])
                where = f"{self.name}.{cname} ({spec['parameter']})"
                try:
                    raw = p.get()
                except Exception as exc:
                    raise OSError(f"{where}: get failed: {exc}") from exc
                out[cname] = as_float(raw, where) * float(spec.get("scale", 1.0))
        return out

    def apply(self, setting: str, value: float) -> None:
        spec = self._setting_specs.get(setting)
        if spec is None:
            raise KeyError(f"{self.name} has no setting {setting!r} (settings: {', '.join(self._setting_specs) or 'none'})")
        device_value = float(value) / float(spec.get("scale", 1.0))
        with self._lock:
            p = resolve_parameter(self.instrument, spec["parameter"])
            target = _coerce(p, device_value)
            try:
                p.validate(target)
            except (ValueError, TypeError) as exc:  # the parameter's own validators refused it
                raise ValueError(f"{self.name}.{setting}: {spec['parameter']} refused {target!r}: {exc}") from exc
            try:
                p.set(target)
            except Exception as exc:
                raise OSError(f"{self.name}.{setting}: setting {spec['parameter']}={target!r} failed: {exc}") from exc
            self._values[setting] = float(value)

    def current_settings(self) -> dict[str, float]:
        """Each setting's latest value: the parameter's cache, or a get() when the cache is empty."""
        with self._lock:
            try:
                inst = self.instrument
            except Exception:
                return dict(self._values)
            for sname, spec in self._setting_specs.items():
                try:
                    p = resolve_parameter(inst, spec["parameter"])
                    raw = p.get_latest() if p.gettable else p.cache.get(get_if_invalid=False)
                    if raw is not None:
                        self._values[sname] = as_float(raw, sname) * float(spec.get("scale", 1.0))
                except Exception:
                    pass  # keep the last written value
            return dict(self._values)

    def describe(self) -> dict[str, Any]:
        d = super().describe()
        d["driver"] = {
            "library": "qcodes",
            "class": self.driver_path,
            "qcodes_name": getattr(self._inst, "name", None),
            "driver_ranges": {s: list(r) for s, r in self._driver_ranges.items() if r},
        }
        return d


# --- discovery -----------------------------------------------------------------------------


def discover(instrument: Any) -> dict[str, Any]:
    """List a QCoDeS instrument's parameters, to help write a config.

    ``instrument`` is a constructed QCoDeS instrument or a :class:`QcodesInstrument`.
    Returns ``settable`` (parameters Labframe can use as settings) and ``gettable``
    (read-only parameters, usable as channels), each with its dotted path, unit,
    label, validator, numeric range (if the validators give one), and whether it
    takes numbers. Array- and multi-valued parameters are skipped.
    """
    qc = _qcodes()
    if isinstance(instrument, QcodesInstrument):
        instrument = instrument.instrument
    settable: list[dict[str, Any]] = []
    gettable: list[dict[str, Any]] = []
    channel_tuple = getattr(qc.instrument, "ChannelTuple", ())

    def walk(module: Any, prefix: str, depth: int) -> None:
        for pname, p in getattr(module, "parameters", {}).items():
            if not hasattr(p, "unit") or any(type(v).__name__ == "Arrays" for v in _validators(p)):
                continue
            vs = _validators(p)
            rng = parameter_range(p)
            entry = {
                "name": prefix + pname,
                "label": getattr(p, "label", ""),
                "unit": p.unit,
                "gettable": bool(p.gettable),
                "settable": bool(p.settable),
                "validator": ", ".join(repr(v) for v in vs) or None,
                "minimum": rng[0] if rng else None,
                "maximum": rng[1] if rng else None,
                "numeric": rng is not None or (bool(vs) and all(_accepts_numbers(v) for v in vs)) or (None if not vs else False),
            }
            (settable if p.settable else gettable if p.gettable else []).append(entry)
        if depth >= 3:
            return
        for sname, sub in getattr(module, "submodules", {}).items():
            if channel_tuple and isinstance(sub, channel_tuple):
                continue  # its channels are submodules in their own right
            walk(sub, f"{prefix}{sname}.", depth + 1)

    walk(instrument, "", 0)
    return {
        "name": instrument.name,
        "driver": f"{type(instrument).__module__}:{type(instrument).__qualname__}",
        "settable": settable,
        "gettable": gettable,
    }
