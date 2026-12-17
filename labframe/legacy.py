"""Run prototype (pre-Labframe) drivers on the Bench.

Old drivers are modules with a ``Driver(resource=None, **kw)`` class exposing
``poll() -> dict`` and ``close()`` (see ``drivers/demo/random_meter.py``). The
:class:`LegacyDriver` adapter wraps one as a read-only instrument::

    meter:
      driver: labframe.legacy:LegacyDriver
      options:
        module: drivers.demo.random_meter     # or "pkg.module:ClassName"
        resource: null                        # passed to Driver(resource=...)
        driver_options: {}                    # extra keyword arguments

Channels are discovered from the first ``poll()``: every numeric field except
``ts`` becomes a channel (booleans read as 0/1; strings, lists, and dicts are
skipped). Units come from a ``units`` dict in the poll result when the driver
provides one. Pass ``channels`` (a list of names, or a ``{name: unit}`` dict) to
fix the channel set instead of discovering it.
"""

from __future__ import annotations

import importlib
import math
import threading
from typing import Any

from labframe.instruments import Channel, Instrument

_SKIP_FIELDS = frozenset({"ts", "timestamp", "time"})


def _numeric(value: Any) -> float | None:
    if isinstance(value, bool):
        return 1.0 if value else 0.0
    if isinstance(value, (int, float)) and math.isfinite(value):
        return float(value)
    return None


def load_driver_class(path: str) -> type:
    """``"drivers.demo.random_meter"`` -> its ``Driver`` class; ``"mod:Cls"`` -> ``Cls``."""
    module, _, attr = path.partition(":")
    try:
        mod = importlib.import_module(module)
    except ImportError as exc:
        raise ImportError(
            f"could not import legacy driver module {module!r}: {exc} "
            "(is the repository root on sys.path? run from it, or `pip install -e .`)"
        ) from exc
    attr = attr or "Driver"
    try:
        return getattr(mod, attr)
    except AttributeError:
        raise ImportError(f"legacy driver module {module!r} has no class {attr!r}") from None


class LegacyDriver(Instrument):
    """A read-only instrument backed by an old-style ``Driver`` with ``poll()``."""

    kind = "legacy"

    def __init__(
        self,
        name: str,
        module: str,
        resource: str | None = None,
        driver_options: dict[str, Any] | None = None,
        channels: list[str] | dict[str, str] | None = None,
        kind: str | None = None,
        model: str | None = None,
        description: str = "",
    ):
        super().__init__(name)
        self.module = module
        self.resource = resource
        self.driver_options = dict(driver_options or {})
        self._driver_cls = load_driver_class(module)
        self._driver: Any = None
        if kind:
            self.kind = kind
        self._model = model
        self.description = description or f"Legacy driver {module}"
        self._channels: list[Channel] | None = None
        if channels is not None:
            units = channels if isinstance(channels, dict) else {c: "" for c in channels}
            self._channels = [Channel(c, u or "") for c, u in units.items()]
        self._lock = threading.RLock()

    @property
    def driver(self) -> Any:
        """The wrapped driver, constructed on first use."""
        with self._lock:
            if self._driver is None:
                self._driver = self._driver_cls(resource=self.resource, **self.driver_options)
            return self._driver

    def _poll(self) -> dict[str, Any]:
        data = self.driver.poll()
        if not isinstance(data, dict):
            raise TypeError(f"{self.name}: {self.module} poll() returned {type(data).__name__}, expected dict")
        if self._model is None and isinstance(data.get("idn"), str):
            self._model = data["idn"]
        return data

    @property
    def model(self) -> str:  # type: ignore[override]
        return self._model or self.module

    def channels(self) -> list[Channel]:
        with self._lock:
            if self._channels is None:
                data = self._poll()
                units = data.get("units") if isinstance(data.get("units"), dict) else {}
                self._channels = [
                    Channel(k, str(units.get(k, "")))
                    for k, v in data.items()
                    if k not in _SKIP_FIELDS and _numeric(v) is not None
                ]
            return list(self._channels)

    def read(self) -> dict[str, float]:
        with self._lock:
            names = [c.name for c in self.channels()]
            data = self._poll()
            out: dict[str, float] = {}
            for k in names:
                value = _numeric(data.get(k))
                if value is not None:
                    out[k] = value
            return out

    def close(self) -> None:
        with self._lock:
            driver, self._driver = self._driver, None
            if driver is not None and hasattr(driver, "close"):
                driver.close()
