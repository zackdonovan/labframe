"""Run any PyMeasure driver on the Bench.

PyMeasure ships drivers for hundreds of instruments. :class:`PyMeasureInstrument`
maps a driver's properties onto Labframe channels (read with ``getattr``) and
settings (written with ``setattr``)::

    smu:
      driver: labframe.adapters.pymeasure:PyMeasureInstrument
      options:
        driver: "pymeasure.instruments.keithley:Keithley2400"
        resource: "GPIB0::24::INSTR"           # or `adapter:`; passed as the driver's first argument
        driver_kwargs: {}                      # e.g. {visa_library: "sim.yaml@sim", read_termination: "\\n"}
        kind: source_meter
        channels:
          current_a: {attr: current, unit: A}
          voltage_v: {attr: voltage, unit: V}
        settings:
          voltage_v:
            attr: source_voltage
            unit: V
            minimum: -5        # the Keithley2400 validates -210..210; the bench stops at -5..5
            maximum: 5
            max_step: 0.5
            approval_above: 4
            default: 0

**Envelope rule.** The effective envelope never exceeds the driver's own
validated range. Properties made by ``Instrument.control`` carry ``values`` and a
validator (``strict_range``, ``truncated_range``, ``strict_discrete_set``, ...);
the configured ``minimum``/``maximum`` are intersected with that range, and a
missing one is taken from the driver. The Bench then enforces the result, so a
refused request never reaches the driver.

The driver is constructed on first use, so a bench can be built (and described)
while the instrument is switched off. Use :func:`discover` to list what a driver
class offers before writing a config.

Needs PyMeasure (``pip install "labframe[pymeasure]"``).
"""

from __future__ import annotations

import functools
import inspect
import logging
import threading
from typing import Any

from labframe.adapters import as_float, check_setting_spec, import_object, intersect_envelope, scaled_range
from labframe.instruments import Channel, Instrument, Setting

logger = logging.getLogger("labframe")

_INSTALL_HINT = 'install it with `pip install "labframe[pymeasure]"` (or `pip install pymeasure`)'
_VISA_HINT = 'install it with `pip install "labframe[visa]"` (or `pip install pyvisa pyvisa-sim`)'
_RANGE_VALIDATORS = frozenset({"strict_range", "truncated_range", "strict_discrete_range"})
_SET_VALIDATORS = frozenset({"strict_discrete_set", "truncated_discrete_set"})
_OVERRIDABLE = ("get_command", "set_command", "validator", "values", "map_values")


# --- inspecting PyMeasure properties -------------------------------------------------------


def _defaults(func: Any) -> dict[str, Any]:
    if func is None:
        return {}
    try:
        params = inspect.signature(func).parameters
    except (TypeError, ValueError):
        return {}
    return {k: p.default for k, p in params.items() if p.default is not inspect.Parameter.empty}


def _first_paragraph(doc: str | None) -> str:
    return " ".join((inspect.cleandoc(doc).split("\n\n")[0]).split()) if doc else ""


def _validator_range(validator: Any, values: Any) -> tuple[str, tuple[float, float] | None, list[float] | None]:
    """(validator name, numeric (min, max) the validator enforces or None, discrete choices or None)."""
    fn = validator
    while isinstance(fn, functools.partial):
        fn = fn.func
    name = getattr(fn, "__name__", type(fn).__name__)
    if name in _RANGE_VALIDATORS:
        candidates, discrete = values, False
    elif name in _SET_VALIDATORS:
        candidates, discrete = (list(values) if isinstance(values, dict) else values), True
    else:
        return name, None, None
    try:
        nums = [float(v) for v in candidates]  # bools count as 0/1, so on/off controls work too
    except (TypeError, ValueError):
        return name, None, None
    if not nums:
        return name, None, None
    return name, (min(nums), max(nums)), (sorted(set(nums)) if discrete else None)


def control_info(prop: Any, owner: Any = None) -> dict[str, Any] | None:
    """Describe a property made by PyMeasure's ``control``/``measurement``/``setting``.

    ``owner`` is the instrument or channel instance, if there is one: dynamic
    properties can override ``values`` per instance (often in ``__init__``, for
    model variants). Returns ``None`` for anything that isn't such a property.
    """
    if not isinstance(prop, property):
        return None
    get_d, set_d = _defaults(prop.fget), _defaults(prop.fset)
    if "get_command" not in get_d and "set_command" not in set_d:
        return None
    params = {**get_d, **set_d}
    dynamic = hasattr(prop, "fset_params_list") and hasattr(prop, "prefix")
    if dynamic and owner is not None:
        for key in _OVERRIDABLE:
            attr = f"{prop.prefix}{prop.name}_{key}"
            if hasattr(owner, attr):
                params[key] = getattr(owner, attr)
    readable = prop.fget is not None and params.get("get_command") is not None
    settable = prop.fset is not None and params.get("set_command") is not None
    vname, rng, choices = _validator_range(params.get("validator"), params.get("values"))
    return {
        "readable": readable,
        "settable": settable,
        "dynamic": dynamic,
        "get_command": params.get("get_command"),
        "set_command": params.get("set_command"),
        "validator": vname if settable else None,
        "values": params.get("values") if settable else None,
        "range": rng if settable else None,
        "choices": choices if settable else None,
        "doc": _first_paragraph(prop.fget.__doc__ if prop.fget is not None else prop.__doc__),
    }


def _channel_pairs(creator: Any, attr_name: str) -> list[tuple[str, type]]:
    """(attribute name, channel class) for a ChannelCreator / MultiChannelCreator."""
    pairs = getattr(creator, "pairs", None)
    if not pairs or not hasattr(creator, "kwargs"):
        return []
    if type(creator).__name__ == "ChannelCreator":
        return [(attr_name, pairs[0][0])]
    prefix = creator.kwargs.get("prefix", "ch_")
    return [(f"{prefix}{cid}" if prefix else str(cid), cls) for cls, cid in pairs]


def _child_class(cls: type, part: str) -> type | None:
    for attr_name, member in inspect.getmembers(cls):
        for child_name, child_cls in _channel_pairs(member, attr_name):
            if child_name == part:
                return child_cls
    return None


def _resolve_static(cls: type, path: str) -> tuple[Any, Any]:
    """(owner class, property) for a dotted attribute path on a driver class, without connecting."""
    *parents, last = path.split(".")
    owner: Any = cls
    for part in parents:
        owner = _child_class(owner, part)
        if owner is None:
            return None, None
    return owner, inspect.getattr_static(owner, last, None)


def _resolve_instance(obj: Any, path: str) -> tuple[Any, str]:
    """(owner object, final attribute name) for a dotted attribute path on a driver instance."""
    *parents, last = path.split(".")
    owner = obj
    for part in parents:
        owner = getattr(owner, part)
    return owner, last


# --- the adapter ---------------------------------------------------------------------------


class PyMeasureInstrument(Instrument):
    """A PyMeasure instrument whose properties become Labframe channels and settings."""

    kind = "pymeasure"

    def __init__(
        self,
        name: str,
        driver: str | type | None = None,
        instrument: Any = None,
        adapter: Any = None,
        resource: str | None = None,
        driver_kwargs: dict[str, Any] | None = None,
        channels: dict[str, dict[str, Any]] | None = None,
        settings: dict[str, dict[str, Any]] | None = None,
        kind: str | None = None,
        model: str | None = None,
        description: str = "",
        shutdown_on_close: bool = False,
        close_instrument: bool | None = None,
    ):
        """
        :param driver: driver class or import path (``"pymeasure.instruments.keithley:Keithley2400"``).
        :param instrument: an already-constructed PyMeasure instrument (instead of ``driver``).
        :param adapter: a PyMeasure adapter object (or anything the driver takes first).
        :param resource: a VISA resource string; an alias for ``adapter``.
        :param driver_kwargs: extra keyword arguments for the driver, e.g. ``visa_library``.
        :param shutdown_on_close: call the driver's ``shutdown()`` (which on many drivers
            switches outputs off, i.e. writes to the device) instead of just closing the adapter.
        :param close_instrument: close the driver on :meth:`close`. Defaults to True when
            this adapter constructed it and False for a passed-in ``instrument``.
        """
        super().__init__(name)
        if (driver is None) == (instrument is None):
            raise ValueError(f"{name}: give exactly one of `driver` (class or import path) or `instrument` (a constructed driver)")
        if adapter is not None and resource is not None:
            raise ValueError(f"{name}: give `adapter` or `resource`, not both")
        if isinstance(driver, str):
            self._driver_cls: type = import_object(driver, "PyMeasure driver", _INSTALL_HINT)
        else:
            self._driver_cls = driver if driver is not None else type(instrument)
        if not isinstance(self._driver_cls, type):
            raise TypeError(f"{name}: driver {driver!r} is not a class")
        self.driver_path = f"{self._driver_cls.__module__}:{self._driver_cls.__qualname__}"
        self._adapter = adapter if adapter is not None else resource
        self.driver_kwargs = dict(driver_kwargs or {})
        self._inst: Any = instrument
        self._owns = instrument is None
        self._close_instrument = self._owns if close_instrument is None else bool(close_instrument)
        self.shutdown_on_close = shutdown_on_close
        if kind:
            self.kind = kind
        self._model = model
        self.description = description or f"PyMeasure {self._driver_cls.__name__} ({self._driver_cls.__module__})"
        self._channel_specs = self._validate_channels(channels or {})
        self._setting_specs = {
            s: check_setting_spec(name, s, spec, "attr", {"scale"}) for s, spec in (settings or {}).items()
        }
        self._lock = threading.RLock()
        self._synced = False
        self._driver_info: dict[str, dict[str, Any] | None] = {}
        self._settings: list[Setting] = []
        self._refresh_settings()
        self._channels = [
            Channel(c, spec.get("unit", ""), spec.get("description") or self._static_doc(spec["attr"]))
            for c, spec in self._channel_specs.items()
        ]

    # --- config -------------------------------------------------------------------
    def _validate_channels(self, channels: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
        for cname, spec in channels.items():
            if not isinstance(spec, dict) or not spec.get("attr"):
                raise ValueError(f"{self.name}: channel {cname!r} needs an 'attr' (a driver property such as 'current')")
            unknown = set(spec) - {"attr", "unit", "scale", "description"}
            if unknown:
                raise ValueError(f"{self.name}: channel {cname!r} has unknown keys {sorted(unknown)}")
        return {k: dict(v) for k, v in channels.items()}

    def _static_doc(self, path: str) -> str:
        info = control_info(_resolve_static(self._driver_cls, path)[1])
        return info["doc"] if info else ""

    def _property_info(self, path: str) -> dict[str, Any] | None:
        if self._inst is not None:
            try:
                owner, last = _resolve_instance(self._inst, path)
            except AttributeError:
                return None
            return control_info(inspect.getattr_static(type(owner), last, None), owner)
        return control_info(_resolve_static(self._driver_cls, path)[1])

    def _refresh_settings(self) -> None:
        """Recompute every envelope as config ∩ driver range (from the instance once there is one)."""
        out = []
        for sname, spec in self._setting_specs.items():
            info = self._property_info(spec["attr"])
            if info is not None and not info["settable"]:
                raise ValueError(f"{self.name}: setting {sname!r}: {self.driver_path}.{spec['attr']} is read-only")
            self._driver_info[sname] = info
            scale = float(spec.get("scale", 1.0))
            rng = scaled_range(info["range"], scale) if info else None
            if rng is None and spec.get("minimum") is None and spec.get("maximum") is None:
                logger.warning("%s.%s: neither the config nor the driver bounds this setting", self.name, sname)
            out.append(intersect_envelope(self.name, sname, spec, rng, info["doc"] if info else ""))
        self._settings = out

    # --- connection -----------------------------------------------------------------
    @property
    def instrument(self) -> Any:
        """The PyMeasure driver instance, constructed on first use."""
        with self._lock:
            if self._inst is None:
                self._inst = self._construct()
                self._refresh_settings()
            return self._inst

    def _construct(self) -> Any:
        kwargs = dict(self.driver_kwargs)
        lib = kwargs.get("visa_library")
        if isinstance(lib, str) and lib.endswith("@sim"):
            from labframe.scpi import _resolve_backend

            kwargs["visa_library"] = _resolve_backend(lib)
            try:
                import pyvisa_sim  # noqa: F401
            except ImportError as exc:
                raise ImportError(f"{self.name}: visa_library {lib!r} needs pyvisa-sim; {_VISA_HINT}") from exc
        args = (self._adapter,) if self._adapter is not None else ()
        try:
            return self._driver_cls(*args, **kwargs)
        except ImportError as exc:
            raise ImportError(f"{self.name}: constructing {self.driver_path} failed: {exc}; {_VISA_HINT}") from exc
        except Exception as exc:
            where = f" at {self._adapter!r}" if isinstance(self._adapter, str) else ""
            raise ConnectionError(f"{self.name}: could not construct {self.driver_path}{where}: {exc}") from exc

    def close(self) -> None:
        with self._lock:
            inst = self._inst
            if inst is None or not self._close_instrument:
                return
            if self._owns:
                self._inst = None
                self._synced = False
            try:
                if self.shutdown_on_close and hasattr(inst, "shutdown"):
                    inst.shutdown()
                else:
                    adapter = getattr(inst, "adapter", None)
                    if adapter is not None and hasattr(adapter, "close"):
                        adapter.close()
            except Exception:
                logger.exception("%s: closing %s failed", self.name, self.driver_path)

    # --- Instrument interface -------------------------------------------------------
    @property
    def model(self) -> str:  # type: ignore[override]
        if self._model:
            return self._model
        if self._inst is not None and isinstance(getattr(self._inst, "name", None), str):
            return self._inst.name
        default = _defaults(self._driver_cls.__init__).get("name")
        return default if isinstance(default, str) else self._driver_cls.__name__

    def channels(self) -> list[Channel]:
        return list(self._channels)

    def settings(self) -> list[Setting]:
        with self._lock:
            if self._inst is None and any(i and i["dynamic"] for i in self._driver_info.values()):
                # Dynamic properties may narrow `values` per instance: connect to see the real range.
                try:
                    self.instrument  # noqa: B018
                except Exception as exc:
                    logger.warning("%s: using class-level driver ranges (could not connect: %s)", self.name, exc)
            return list(self._settings)

    def read(self) -> dict[str, float]:
        out: dict[str, float] = {}
        with self._lock:
            inst = self.instrument
            for cname, spec in self._channel_specs.items():
                owner, last = _resolve_instance(inst, spec["attr"])
                where = f"{self.name}.{cname} ({self.driver_path}.{spec['attr']})"
                try:
                    raw = getattr(owner, last)
                except Exception as exc:
                    raise OSError(f"{where}: read failed: {exc}") from exc
                out[cname] = as_float(raw, where) * float(spec.get("scale", 1.0))
        return out

    def apply(self, setting: str, value: float) -> None:
        spec = self._setting_specs.get(setting)
        if spec is None:
            raise KeyError(f"{self.name} has no setting {setting!r} (settings: {', '.join(self._setting_specs) or 'none'})")
        device_value = float(value) / float(spec.get("scale", 1.0))
        with self._lock:
            owner, last = _resolve_instance(self.instrument, spec["attr"])
            try:
                setattr(owner, last, device_value)
            except ValueError as exc:  # the driver's own validator refused it
                raise ValueError(f"{self.name}.{setting}: {self.driver_path} refused {device_value}: {exc}") from exc
            except Exception as exc:
                raise OSError(f"{self.name}.{setting}: writing {spec['attr']}={device_value} failed: {exc}") from exc
            self._values[setting] = float(value)

    def current_settings(self) -> dict[str, float]:
        """Settings as last written, or read back from the device the first time (for max_step)."""
        with self._lock:
            if not self._synced:
                self._synced = True
                for sname, spec in self._setting_specs.items():
                    info = self._driver_info.get(sname)
                    if sname in self._values or (info is not None and not info["readable"]):
                        continue
                    try:
                        owner, last = _resolve_instance(self.instrument, spec["attr"])
                        self._values[sname] = as_float(getattr(owner, last), sname) * float(spec.get("scale", 1.0))
                    except Exception:
                        self._synced = False  # try again next time (device may be off)
            return dict(self._values)

    def describe(self) -> dict[str, Any]:
        d = super().describe()
        d["driver"] = {
            "library": "pymeasure",
            "class": self.driver_path,
            "driver_ranges": {
                s: list(scaled_range(i["range"], float(self._setting_specs[s].get("scale", 1.0))))
                for s, i in self._driver_info.items()
                if i and i["range"]
            },
        }
        return d


# --- discovery -----------------------------------------------------------------------------


def discover(driver: Any) -> dict[str, Any]:
    """List what a PyMeasure driver offers, to help write a config.

    ``driver`` is a class, an import path, a constructed instrument, or a
    :class:`PyMeasureInstrument`. Returns ``controls`` (settable properties, with
    their validator and numeric range when there is one) and ``measurements``
    (read-only properties), each with its docstring's first paragraph. Channel
    interfaces are listed with dotted names (``ch_A.voltage``).
    """
    obj = None
    if isinstance(driver, PyMeasureInstrument):
        cls, obj = driver._driver_cls, driver._inst
    elif isinstance(driver, str):
        cls = import_object(driver, "PyMeasure driver", _INSTALL_HINT)
    elif isinstance(driver, type):
        cls = driver
    else:
        cls, obj = type(driver), driver
    controls: list[dict[str, Any]] = []
    measurements: list[dict[str, Any]] = []
    _walk(cls, obj, "", controls, measurements, depth=0)
    default_name = _defaults(cls.__init__).get("name")
    return {
        "driver": f"{cls.__module__}:{cls.__qualname__}",
        "model": default_name if isinstance(default_name, str) else cls.__name__,
        "doc": _first_paragraph(cls.__doc__),
        "controls": controls,
        "measurements": measurements,
    }


def _walk(cls: type, obj: Any, prefix: str, controls: list, measurements: list, depth: int) -> None:
    for attr_name, member in inspect.getmembers(cls):
        if attr_name.startswith("_"):
            continue
        info = control_info(member, obj)
        if info is not None:
            entry = {
                "name": prefix + attr_name,
                "doc": info["doc"],
                "readable": info["readable"],
                "settable": info["settable"],
                "get_command": info["get_command"],
                "set_command": info["set_command"],
            }
            if info["settable"]:
                rng = info["range"]
                entry.update(
                    validator=info["validator"],
                    minimum=rng[0] if rng else None,
                    maximum=rng[1] if rng else None,
                    choices=info["choices"],
                )
                if rng is None and info["values"] not in (None, (), []):
                    entry["values"] = repr(info["values"])
                controls.append(entry)
            elif info["readable"]:
                measurements.append(entry)
            continue
        if depth < 3:
            for child_name, child_cls in _channel_pairs(member, attr_name):
                child_obj = getattr(obj, child_name, None) if obj is not None else None
                _walk(child_cls, child_obj, f"{prefix}{child_name}.", controls, measurements, depth + 1)
