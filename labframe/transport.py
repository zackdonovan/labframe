"""Transports: how commands physically reach an instrument.

Real hardware is slow, flaky, and unplugged at the worst moment. Every
transport here gives the same small interface (``write``, ``query``,
``close``) and the same robustness, so instruments don't each reinvent it:

* **timeouts** on every operation;
* **retries with reconnect**: a query that times out or hits a dropped
  connection is retried after reopening the link (queries are idempotent);
  a write is retried only if it failed before any byte was sent, since
  repeating a half-sent write could apply a setting twice;
* **rate limiting** (``min_interval_s``) for devices that drop commands
  sent too fast;
* **partial responses**: replies are accumulated until the read terminator
  arrives or the timeout expires;
* a clear :class:`DeviceDisconnected` once retries are exhausted, which the
  Bench turns into a safe state and a ledger entry.

Resource strings::

    tcp://192.168.1.50:5025            raw SCPI socket (stdlib only)
    TCPIP0::192.168.1.50::5025::SOCKET same, VISA syntax
    serial:///dev/ttyACM0?baud=115200  pyserial (USB-serial, Arduino, Pico)
    ASRL/dev/ttyUSB0::INSTR            same, VISA syntax
    COM3                               Windows serial port
    anything else                      PyVISA: USB0::...::INSTR, GPIB0::12::INSTR,
                                       TCPIP0::host::inst0::INSTR (VXI-11), ...
"""

from __future__ import annotations

import os
import re
import socket
import threading
import time
from abc import ABC, abstractmethod
from typing import Any
from urllib.parse import parse_qs, urlparse

# Last I/O time per device address, shared by every connection in this process, so pacing
# (min_interval_s) holds across reconnects and new connections, not just within one.
_LAST_IO: dict[str, float] = {}


class TransportError(OSError):
    """A communication failure (timeout, I/O error) that may be transient."""


class DeviceDisconnected(TransportError):
    """The device stopped responding and reconnecting didn't help."""


class _NotSent(TransportError):
    """Raised by a transport when a write failed before any byte left (safe to retry)."""


class Transport(ABC):
    kind = "transport"

    def __init__(
        self,
        resource: str,
        timeout_s: float = 2.0,
        retries: int = 2,
        retry_delay_s: float = 0.2,
        min_interval_s: float = 0.0,
        write_termination: str = "\n",
        read_termination: str = "\n",
        encoding: str = "ascii",
    ):
        self.resource = resource
        self.timeout_s = timeout_s
        self.retries = retries
        self.retry_delay_s = retry_delay_s
        self.min_interval_s = min_interval_s
        self.write_termination = write_termination
        self.read_termination = read_termination
        self.encoding = encoding
        self._lock = threading.RLock()
        self._last_io = 0.0
        self.stats = {"queries": 0, "writes": 0, "retries": 0, "reconnects": 0, "timeouts": 0}

    # --- what each transport implements ----------------------------------------------
    @abstractmethod
    def _connect(self) -> None: ...

    @abstractmethod
    def _disconnect(self) -> None: ...

    @property
    @abstractmethod
    def is_open(self) -> bool: ...

    @abstractmethod
    def _send(self, data: bytes) -> None:
        """Send bytes. Raise _NotSent if nothing was sent, TransportError otherwise."""

    @abstractmethod
    def _recv_until(self, terminator: bytes, deadline: float) -> bytes:
        """Read until ``terminator`` (excluded from the result) or raise TimeoutError at ``deadline``."""

    def _clear_input(self) -> None:  # drop stale bytes after a timeout, best effort
        pass

    # --- shared behaviour ----------------------------------------------------------------
    def open(self) -> None:
        with self._lock:
            if not self.is_open:
                try:
                    self._connect()
                except TransportError:
                    raise
                except Exception as exc:
                    raise TransportError(f"could not open {self.resource}: {exc}") from exc

    def close(self) -> None:
        with self._lock:
            try:
                self._disconnect()
            except Exception:
                pass

    def reconnect(self) -> None:
        with self._lock:
            self.close()
            self.stats["reconnects"] += 1
            self.open()

    def _pace(self) -> None:
        if self.min_interval_s > 0:
            last = max(self._last_io, _LAST_IO.get(self.resource, 0.0))
            wait = last + self.min_interval_s - time.monotonic()
            if wait > 0:
                time.sleep(wait)
        self._last_io = time.monotonic()
        _LAST_IO[self.resource] = self._last_io

    def _encode(self, command: str) -> bytes:
        return (command + self.write_termination).encode(self.encoding)

    def write(self, command: str) -> None:
        with self._lock:
            self.stats["writes"] += 1
            last: Exception | None = None
            for attempt in range(self.retries + 1):
                try:
                    self.open()
                    self._pace()
                    self._send(self._encode(command))
                    return
                except _NotSent as exc:  # nothing left the host: retrying can't double-apply
                    last = exc
                    self._after_failure(attempt)
                except TransportError as exc:
                    self.close()
                    raise DeviceDisconnected(f"{self.resource}: write {command!r} failed mid-send: {exc}") from exc
            raise DeviceDisconnected(f"{self.resource}: write {command!r} failed after {self.retries + 1} attempts: {last}") from last

    def query(self, command: str, retries: int | None = None) -> str:
        with self._lock:
            self.stats["queries"] += 1
            last: Exception | None = None
            term = self.read_termination.encode(self.encoding)
            n = self.retries if retries is None else retries
            for attempt in range(n + 1):
                try:
                    self.open()
                    self._pace()
                    self._send(self._encode(command))
                    raw = self._recv_until(term, time.monotonic() + self.timeout_s)
                    return raw.decode(self.encoding, errors="replace").strip()
                except TimeoutError as exc:
                    self.stats["timeouts"] += 1
                    last = exc
                    self._clear_input()
                    self._after_failure(attempt, n)
                except TransportError as exc:
                    last = exc
                    self._after_failure(attempt, n)
            raise DeviceDisconnected(f"{self.resource}: no reply to {command!r} after {n + 1} attempts ({last})") from last

    def _after_failure(self, attempt: int, retries: int | None = None) -> None:
        if attempt < (self.retries if retries is None else retries):
            self.stats["retries"] += 1
            time.sleep(self.retry_delay_s * (attempt + 1))
            try:
                self.reconnect()
            except TransportError:
                pass  # the next attempt reports it
        else:
            self.close()

    def identify(self, idn_query: str = "*IDN?") -> str:
        return self.query(idn_query)

    def __repr__(self) -> str:
        return f"<{type(self).__name__} {self.resource}>"


# --- raw TCP socket ------------------------------------------------------------------------


class SocketTransport(Transport):
    """Raw SCPI over TCP (port 5025 on most LAN instruments). Needs only the standard library."""

    kind = "tcp"

    def __init__(self, host: str, port: int = 5025, **kwargs: Any):
        super().__init__(f"tcp://{host}:{port}", **kwargs)
        self.host, self.port = host, int(port)
        self._sock: socket.socket | None = None
        self._buf = b""

    @property
    def is_open(self) -> bool:
        return self._sock is not None

    def _connect(self) -> None:
        try:
            self._sock = socket.create_connection((self.host, self.port), timeout=self.timeout_s)
        except OSError as exc:
            raise TransportError(f"cannot connect to {self.host}:{self.port}: {exc}") from exc
        self._sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self._buf = b""

    def _disconnect(self) -> None:
        if self._sock is not None:
            try:
                self._sock.close()
            finally:
                self._sock = None
                self._buf = b""

    def _send(self, data: bytes) -> None:
        if self._sock is None:
            raise _NotSent("not connected")
        try:
            sent = self._sock.send(data)
        except (BrokenPipeError, ConnectionResetError, OSError) as exc:
            self._disconnect()
            raise _NotSent(f"connection lost: {exc}") from exc
        if sent < len(data):
            try:
                self._sock.sendall(data[sent:])
            except OSError as exc:
                self._disconnect()
                raise TransportError(f"connection lost mid-send: {exc}") from exc

    def _recv_until(self, terminator: bytes, deadline: float) -> bytes:
        assert self._sock is not None
        while terminator not in self._buf:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(f"timed out waiting for a reply ({len(self._buf)} bytes received)")
            self._sock.settimeout(remaining)
            try:
                chunk = self._sock.recv(4096)
            except TimeoutError as exc:
                raise TimeoutError("timed out waiting for a reply") from exc
            except OSError as exc:
                self._disconnect()
                raise TransportError(f"connection lost: {exc}") from exc
            if not chunk:
                self._disconnect()
                raise TransportError("connection closed by the instrument")
            self._buf += chunk
        line, _, self._buf = self._buf.partition(terminator)
        return line.rstrip(b"\r")

    def _clear_input(self) -> None:
        self._buf = b""


# --- serial (pyserial) -----------------------------------------------------------------------


class SerialTransport(Transport):
    """USB-serial and RS-232 devices (Arduino, Raspberry Pi Pico, many bench supplies), via pyserial."""

    kind = "serial"

    def __init__(self, port: str, baudrate: int = 115200, open_delay_s: float = 0.0, **kwargs: Any):
        super().__init__(f"serial://{port}?baud={baudrate}", **kwargs)
        self.port, self.baudrate = port, int(baudrate)
        self.open_delay_s = open_delay_s  # Arduinos reset when the port opens; give them time to boot
        self._ser: Any = None
        self._buf = b""

    @property
    def is_open(self) -> bool:
        return self._ser is not None and self._ser.is_open

    def _connect(self) -> None:
        try:
            import serial
        except ImportError as exc:
            raise TransportError('serial devices need pyserial: pip install "labframe[serial]"') from exc
        try:
            self._ser = serial.Serial(self.port, self.baudrate, timeout=0.05, write_timeout=self.timeout_s)
        except Exception as exc:
            raise TransportError(f"cannot open serial port {self.port}: {exc}") from exc
        self._buf = b""
        if self.open_delay_s:
            time.sleep(self.open_delay_s)
        try:
            self._ser.reset_input_buffer()
        except Exception:
            pass

    def _disconnect(self) -> None:
        if self._ser is not None:
            try:
                self._ser.close()
            finally:
                self._ser = None
                self._buf = b""

    def _send(self, data: bytes) -> None:
        if not self.is_open:
            raise _NotSent("port not open")
        try:
            self._ser.write(data)
            self._ser.flush()
        except Exception as exc:
            self._disconnect()
            raise _NotSent(f"serial write failed (device unplugged?): {exc}") from exc

    def _recv_until(self, terminator: bytes, deadline: float) -> bytes:
        while terminator not in self._buf:
            if time.monotonic() >= deadline:
                raise TimeoutError(f"timed out waiting for a reply ({len(self._buf)} bytes received)")
            try:
                chunk = self._ser.read(self._ser.in_waiting or 1)
            except Exception as exc:
                self._disconnect()
                raise TransportError(f"serial read failed (device unplugged?): {exc}") from exc
            if chunk:
                self._buf += chunk
        line, _, self._buf = self._buf.partition(terminator)
        return line.rstrip(b"\r")

    def _clear_input(self) -> None:
        self._buf = b""
        try:
            if self._ser is not None:
                self._ser.reset_input_buffer()
        except Exception:
            pass


# --- PyVISA -------------------------------------------------------------------------------------


class VisaTransport(Transport):
    """Anything PyVISA reaches: USB-TMC, GPIB, VXI-11/HiSLIP over LAN, or a pyvisa-sim definition."""

    kind = "visa"

    def __init__(self, resource: str, backend: str | None = None, **kwargs: Any):
        super().__init__(resource, **kwargs)
        self.backend = backend
        self._rm: Any = None
        self._inst: Any = None

    @property
    def is_open(self) -> bool:
        return self._inst is not None

    def _connect(self) -> None:
        try:
            import pyvisa
        except ImportError as exc:
            raise TransportError('VISA instruments need pyvisa: pip install "labframe[visa]" (and pyvisa-py or NI-VISA)') from exc
        try:
            self._rm = pyvisa.ResourceManager(self.backend) if self.backend else pyvisa.ResourceManager()
            self._inst = self._rm.open_resource(self.resource)
        except Exception as exc:
            self._rm = self._inst = None
            raise TransportError(f"cannot open VISA resource {self.resource}{f' ({self.backend})' if self.backend else ''}: {exc}") from exc
        self._inst.timeout = int(self.timeout_s * 1000)
        self._inst.write_termination = self.write_termination
        self._inst.read_termination = self.read_termination

    def _disconnect(self) -> None:
        for obj in (self._inst, self._rm):
            if obj is not None:
                try:
                    obj.close()
                except Exception:
                    pass
        self._inst = self._rm = None

    def write(self, command: str) -> None:  # VISA handles framing itself
        with self._lock:
            self.stats["writes"] += 1
            try:
                self.open()
                self._pace()
                self._inst.write(command)
            except TransportError:
                raise
            except Exception as exc:
                self.close()
                raise DeviceDisconnected(f"{self.resource}: write {command!r} failed: {exc}") from exc

    def query(self, command: str, retries: int | None = None) -> str:
        with self._lock:
            self.stats["queries"] += 1
            last: Exception | None = None
            n = self.retries if retries is None else retries
            for attempt in range(n + 1):
                try:
                    self.open()
                    self._pace()
                    return str(self._inst.query(command)).strip()
                except Exception as exc:
                    if "timeout" in str(exc).lower():
                        self.stats["timeouts"] += 1
                    last = exc
                    self._after_failure(attempt, n)
            raise DeviceDisconnected(f"{self.resource}: no reply to {command!r} after {n + 1} attempts ({last})") from last

    def _send(self, data: bytes) -> None:  # pragma: no cover - VISA overrides write/query
        raise NotImplementedError

    def _recv_until(self, terminator: bytes, deadline: float) -> bytes:  # pragma: no cover
        raise NotImplementedError


# --- factory ---------------------------------------------------------------------------------------

_VISA_SOCKET = re.compile(r"^TCPIP\d*::([^:]+)::(\d+)::SOCKET$", re.IGNORECASE)
_VISA_ASRL = re.compile(r"^ASRL(.+?)(::INSTR)?$", re.IGNORECASE)


def parse_resource(resource: str) -> tuple[str, dict[str, Any]]:
    """Classify a resource string as ('tcp'|'serial'|'visa', options)."""
    r = resource.strip()
    if r.startswith("tcp://"):
        u = urlparse(r)
        return "tcp", {"host": u.hostname, "port": u.port or 5025}
    if r.startswith("serial://"):
        u = urlparse(r)
        q = parse_qs(u.query)
        port = (u.netloc + u.path) if u.netloc else u.path
        return "serial", {"port": port, "baudrate": int(q.get("baud", ["115200"])[0])}
    m = _VISA_SOCKET.match(r)
    if m:
        return "tcp", {"host": m.group(1), "port": int(m.group(2))}
    m = _VISA_ASRL.match(r)
    if m and not m.group(1).isdigit():
        return "serial", {"port": m.group(1)}
    if re.match(r"^COM\d+$", r, re.IGNORECASE) or r.startswith("/dev/") or (r.startswith("/") and os.path.exists(r)):
        return "serial", {"port": r}  # a device node, or a symlink to one (udev rules, virtual rigs)
    return "visa", {"resource": r}


def open_transport(resource: str, backend: str | None = None, baudrate: int | None = None, **kwargs: Any) -> Transport:
    """Build the right transport for a resource string (not yet opened)."""
    if backend:  # an explicit VISA backend (e.g. a pyvisa-sim file) means VISA, whatever the address looks like
        return VisaTransport(resource, backend=backend, **kwargs)
    kind, opts = parse_resource(resource)
    if kind == "tcp":
        return SocketTransport(opts["host"], opts["port"], **kwargs)
    if kind == "serial":
        return SerialTransport(opts["port"], baudrate or opts.get("baudrate", 115200), **kwargs)
    return VisaTransport(opts["resource"], **kwargs)
