"""Real hardware over SCPI: describe any pyvisa instrument declaratively.

Most bench instruments (power supplies, meters, SMUs, scopes) speak SCPI over
VISA. Rather than a driver class per model, :class:`ScpiInstrument` takes the
commands from config::

    psu:
      driver: labframe.scpi:ScpiInstrument
      options:
        resource: "TCPIP0::192.168.1.20::5025::SOCKET"
        channels:
          voltage_v: {query: ":MEAS:VOLT?", unit: V}
          current_ma: {query: ":MEAS:CURR?", unit: mA, scale: 1000}
        settings:
          voltage_v:
            write: ":SOUR:VOLT {value}"
            query: ":SOUR:VOLT?"
            unit: V
            minimum: 0
            maximum: 12
            max_step: 2
      twin: {driver: labframe.sim_psu:SimPowerSupply}

The safety envelope in ``settings`` is enforced by the Bench before
:meth:`ScpiInstrument.apply` is ever called; this class only talks to the
device. The VISA resource is opened lazily on first use, so a bench can be
built (and described) on a machine where the instrument is switched off.

Needs pyvisa (``pip install "labframe[visa]"``); pass
``backend="path/to/device.yaml@sim"`` to run against a pyvisa-sim definition.
"""

from __future__ import annotations

import os
import re
import threading
from typing import Any

from labframe.instruments import Channel, Instrument, SafetyError, Setting, as_finite

_INSTALL_HINT = 'install it with `pip install "labframe[visa]"` (or `pip install pyvisa pyvisa-sim`)'
_NUMBER = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")
_SETTING_FIELDS = ("unit", "minimum", "maximum", "max_step", "approval_above", "min_interval_s", "description", "default")


_BOOLEAN_WORDS = {"ON": 1.0, "OFF": 0.0, "TRUE": 1.0, "FALSE": 0.0}


def parse_number(text: str) -> float:
    """Parse a SCPI numeric response such as ``+1.234E+00``, ``1.5,V``, ``VOLT 1.5``, or ``ON``/``OFF``."""
    s = text.strip()
    if s.upper() in _BOOLEAN_WORDS:
        return _BOOLEAN_WORDS[s.upper()]
    try:
        return float(s.split(",")[0].strip())
    except ValueError:
        pass
    match = _NUMBER.search(s)
    if match is None:
        raise ValueError(f"no number in instrument response {text!r}")
    return float(match.group(0))


def _error_code(reply: str) -> int | None:
    """The numeric code of a SYST:ERR? reply such as ``-113,"Undefined header"`` or ``+803,...``."""
    m = re.match(r"\s*([+-]?\d+)", reply or "")
    return int(m.group(1)) if m else None


def _resolve_backend(backend: str | None) -> str | None:
    """Make a relative pyvisa-sim file path absolute (relative to the working directory)."""
    if not backend or not backend.endswith("@sim"):
        return backend
    path = backend[: -len("@sim")]
    if not path or os.path.isabs(path):
        return backend  # "@sim" alone means pyvisa-sim's built-in default.yaml
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"pyvisa-sim definition {path!r} not found relative to the working directory {os.getcwd()!r}; "
            "use an absolute path or run from the directory the config's paths are relative to"
        )
    return os.path.abspath(path) + "@sim"


class InstrumentRefused(ValueError):
    """The instrument is alive but refused a command (it queued an error instead of replying)."""


class WriteNotConfirmed(OSError):
    """The device's read-back doesn't match what was written."""


class ScpiInstrument(Instrument):
    """Any SCPI instrument reachable through pyvisa, described by its commands."""

    def __init__(
        self,
        name: str,
        resource: str,
        backend: str | None = None,
        kind: str = "scpi",
        model: str | None = None,
        channels: dict[str, dict[str, Any]] | None = None,
        settings: dict[str, dict[str, Any]] | None = None,
        idn_query: str | None = "*IDN?",
        timeout_ms: int = 2000,
        write_termination: str | None = None,
        read_termination: str | None = None,
        description: str = "",
        baudrate: int | None = None,
        retries: int = 2,
        min_interval_s: float = 0.0,
        open_delay_s: float = 0.0,
        init: list[str] | None = None,
        transport: Any = None,
        verify_writes: bool = True,
        error_query: str | None = "SYST:ERR?",
    ):
        super().__init__(name)
        self.resource_name = resource
        self.backend = backend
        self.kind = kind
        self._model = model
        self.description = description or f"SCPI instrument at {resource}"
        self.idn_query = idn_query
        self.timeout_ms = timeout_ms
        self.write_termination = write_termination
        self.read_termination = read_termination
        self._channel_specs = self._validate_channels(channels or {})
        self._setting_specs = self._validate_settings(settings or {})
        self._settings = [
            Setting(name=s, **{k: spec[k] for k in _SETTING_FIELDS if k in spec})
            for s, spec in self._setting_specs.items()
        ]
        self._channels = [
            Channel(c, spec.get("unit", ""), spec.get("description", "")) for c, spec in self._channel_specs.items()
        ]
        self.baudrate = baudrate
        self.retries = retries
        self.min_interval_s = min_interval_s
        self.open_delay_s = open_delay_s
        self.init_commands = list(init or [])
        self.verify_writes = verify_writes
        self.error_query = error_query
        self._transport: Any = transport
        self._initialized = False
        self._synced = False
        self._lock = threading.RLock()

    # --- config validation ------------------------------------------------------
    def _validate_channels(self, channels: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
        for cname, spec in channels.items():
            if not isinstance(spec, dict) or not spec.get("query"):
                raise ValueError(f"{self.name}: channel {cname!r} needs a 'query' command (e.g. ':MEAS:VOLT?')")
        return {k: dict(v) for k, v in channels.items()}

    def _validate_settings(self, settings: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
        for sname, spec in settings.items():
            if not isinstance(spec, dict) or not spec.get("write"):
                raise ValueError(f"{self.name}: setting {sname!r} needs a 'write' command (e.g. ':SOUR:VOLT {{value}}')")
            if isinstance(spec["write"], dict):  # discrete: {0: "OUTP OFF", 1: "OUTP ON"}
                spec["write"] = {float(k): v for k, v in spec["write"].items()}
            elif "{value" not in spec["write"]:
                raise ValueError(f"{self.name}: setting {sname!r} write command must contain '{{value}}' (or be a value->command map)")
            if "status_bit" in spec and (type(spec["status_bit"]) is not int or not 0 <= spec["status_bit"] < 64):
                raise ValueError(f"{self.name}.{sname}: status_bit must be an integer between 0 and 63")
            unknown = set(spec) - set(_SETTING_FIELDS) - {"write", "query", "scale", "tolerance", "status_bit"}
            if unknown:
                raise ValueError(f"{self.name}: setting {sname!r} has unknown keys {sorted(unknown)}")
        return {k: dict(v) for k, v in settings.items()}

    # --- connection -------------------------------------------------------------------
    @property
    def transport(self) -> Any:
        """The link to the device (TCP socket, serial port, or VISA), built on first use."""
        if self._transport is None:
            from labframe.transport import TransportError, open_transport

            backend = _resolve_backend(self.backend)
            if backend and backend.endswith("@sim"):
                try:
                    import pyvisa_sim  # noqa: F401
                except ImportError as exc:
                    raise ImportError(f"{self.name}: backend {self.backend!r} needs pyvisa-sim; {_INSTALL_HINT}") from exc
            opts: dict[str, Any] = {"timeout_s": self.timeout_ms / 1000, "retries": self.retries, "min_interval_s": self.min_interval_s}
            if self.write_termination is not None:
                opts["write_termination"] = self.write_termination
            if self.read_termination is not None:
                opts["read_termination"] = self.read_termination
            try:
                t = open_transport(self.resource_name, backend=backend, baudrate=self.baudrate, **opts)
            except TransportError as exc:
                raise ConnectionError(f"{self.name}: {exc}") from exc
            if hasattr(t, "open_delay_s"):
                t.open_delay_s = self.open_delay_s
            self._transport = t
        return self._transport

    def _ensure_init(self) -> None:
        if not self._initialized:
            self._initialized = True  # set first: init commands go through write(), which calls this
            try:
                for cmd in self.init_commands:
                    self.transport.write(cmd)
            except Exception:
                self._initialized = False
                raise

    def query(self, command: str) -> str:
        """Send a raw query and return the stripped response."""
        from labframe.transport import TransportError

        with self._lock:
            try:
                self._ensure_init()
                if not self.error_query or command == self.error_query:
                    return self.transport.query(command)
                try:
                    return self.transport.query(command, retries=0)
                except TransportError as first:
                    # No reply. A dead link, or an instrument that refused the query and queued an error
                    # (SCPI instruments stay silent on a bad query). Ask the error queue before calling it a fault.
                    try:
                        err = self.transport.query(self.error_query, retries=0)
                    except TransportError:
                        if self.transport.retries <= 0:
                            raise first from None
                        return self.transport.query(command, retries=self.transport.retries - 1)
                    code = _error_code(err)
                    if code not in (None, 0):
                        raise InstrumentRefused(f"{self.name}: the instrument refused {command!r}: {err}") from None
                    return self.transport.query(command)
            except TransportError as exc:
                self._initialized = False  # re-send init after a reconnect
                raise type(exc)(f"{self.name}: {exc}") from exc

    def write(self, command: str) -> None:
        """Send a raw command."""
        from labframe.transport import TransportError

        with self._lock:
            try:
                self._ensure_init()
                self.transport.write(command)
            except TransportError as exc:
                self._initialized = False
                self._synced = False  # we no longer know what the device is set to
                raise type(exc)(f"{self.name}: {exc}") from exc

    def reconnect(self) -> None:
        with self._lock:
            self.transport.reconnect()
            self._initialized = False
            self._synced = False
            self._values.clear()

    def close(self) -> None:
        with self._lock:
            if self._transport is not None:
                self._transport.close()
            self._initialized = False
            self._synced = False

    # --- Instrument interface ---------------------------------------------------
    @property
    def model(self) -> str:  # type: ignore[override]
        if self._model is None and self.idn_query:
            try:
                self._model = self.query(self.idn_query)
            except Exception:
                return "unknown (no *IDN? response)"
        return self._model or "unknown"

    def channels(self) -> list[Channel]:
        return list(self._channels)

    def settings(self) -> list[Setting]:
        return list(self._settings)

    def read(self) -> dict[str, float]:
        out: dict[str, float] = {}
        with self._lock:
            for cname, spec in self._channel_specs.items():
                raw = self.query(spec["query"])
                try:
                    value = parse_number(raw)
                except ValueError as exc:
                    raise ValueError(f"{self.name}.{cname}: {exc}") from None
                out[cname] = value * float(spec.get("scale", 1.0))
        return out

    @staticmethod
    def _readback(raw: str, spec: dict[str, Any]) -> float:
        if "status_bit" in spec:
            word = int(raw.strip(), 16)
            if word < 0:
                raise ValueError("negative instrument status word")
            return float((word >> spec["status_bit"]) & 1)
        return parse_number(raw) * float(spec.get("scale", 1.0))

    def apply(self, setting: str, value: float) -> None:
        spec = self._setting_specs.get(setting)
        if spec is None:
            raise KeyError(f"{self.name} has no setting {setting!r} (settings: {', '.join(self._setting_specs) or 'none'})")
        device_value = float(value) / float(spec.get("scale", 1.0))
        write = spec["write"]
        if isinstance(write, dict):
            if float(value) not in write:
                raise ValueError(f"{self.name}.{setting}: {value} is not one of {sorted(write)}")
            command = write[float(value)]
        else:
            command = write.format(value=device_value)
        with self._lock:
            self.write(command)
            if self.verify_writes and spec.get("query"):
                # SCPI writes are unacknowledged: read back, so a dropped command, a device-side clamp,
                # or a half-dead link can't leave us believing a setting that isn't there.
                raw = self.query(spec["query"])
                try:
                    actual = self._readback(raw, spec)
                except ValueError:
                    actual = float("nan")
                tol = float(spec.get("tolerance", max(1e-6, 0.005 * abs(float(value)), 1e-3 * abs(float(spec.get("maximum") or 0)))))
                if not abs(actual - float(value)) <= tol:
                    self._synced = False
                    self._values.pop(setting, None)
                    raise WriteNotConfirmed(f"{self.name}.{setting}: wrote {value}, device reports {raw!r}")
                self._values[setting] = actual
                return
            self._values[setting] = float(value)

    def enable_setpoints(self, setting: str, value: float) -> dict[str, float]:
        """An output switch energizes the existing setpoints, even after a front-panel change."""
        if setting != "output" or value == 0:
            return {}
        fresh = {}
        with self._lock:
            for key, spec in self._setting_specs.items():
                if key == setting:
                    continue
                try:
                    raw = self.query(spec["query"])
                    actual = float(raw) * float(spec.get("scale", 1.0))
                    if as_finite(actual) is None:
                        raise ValueError("non-finite setpoint")
                except Exception as exc:
                    raise SafetyError(f"cannot enable {self.name}: no reliable readback of {key}",
                                      rule="unverified_setpoint") from exc
                self._values[key] = fresh[key] = actual
        return fresh

    def current_settings(self) -> dict[str, float]:
        """Settings as last written, or read back from the device the first time.

        Reading back matters for safety: the Bench's ``max_step`` check needs to
        know where the device is before the first change.
        """
        with self._lock:
            if not self._synced:
                self._synced = True
                for sname, spec in self._setting_specs.items():
                    if sname in self._values or not spec.get("query"):
                        continue
                    try:
                        raw = self.query(spec["query"])
                        self._values[sname] = self._readback(raw, spec)
                    except Exception:
                        self._synced = False  # try again next time (device may be off)
            return dict(self._values)
