"""A fake SCPI instrument served over a real TCP socket or pseudo-terminal, with fault injection.

Tests drive Labframe's real transport stack against it (sockets, pyserial,
termination handling, timeouts, reconnects) and pull the virtual cable at
chosen moments. It models a simple programmable power supply by default::

    *IDN?            -> "FAKECO,PSU-1,SN001,1.0"
    VOLT <v> / VOLT? -> output voltage setpoint
    OUTP 0|1 / OUTP? -> output enable
    MEAS:VOLT?       -> measured voltage (setpoint if output on, else 0)
    MEAS:CURR?       -> measured current (V / load)
    SYST:ERR?        -> error queue
"""

from __future__ import annotations

import os
import socket
import threading
import time
from collections.abc import Callable


class FakePsu:
    def __init__(self, idn: str = "FAKECO,PSU-1,SN001,1.0", load_ohm: float = 10.0):
        self.idn = idn
        self.load_ohm = load_ohm
        self.volt = 0.0
        self.output = 0
        self.errors: list[str] = []
        self.log: list[str] = []

    def handle(self, line: str) -> str | None:
        self.log.append(line)
        cmd, _, arg = line.strip().partition(" ")
        cmd = cmd.upper()
        try:
            if cmd == "*IDN?":
                return self.idn
            if cmd == "*RST":
                self.volt, self.output = 0.0, 0
                return None
            if cmd == "VOLT":
                self.volt = float(arg)
                return None
            if cmd == "VOLT?":
                return f"{self.volt:.4f}"
            if cmd == "OUTP":
                self.output = 1 if arg.strip().upper() in ("1", "ON") else 0
                return None
            if cmd == "OUTP?":
                return str(self.output)
            if cmd == "MEAS:VOLT?":
                return f"{self.volt if self.output else 0.0:.4f}"
            if cmd == "MEAS:CURR?":
                return f"{(self.volt / self.load_ohm) if self.output else 0.0:.5f}"
            if cmd == "SYST:ERR?":
                return self.errors.pop(0) if self.errors else '0,"No error"'
        except ValueError:
            self.errors.append('-224,"Illegal parameter value"')
            return None
        self.errors.append('-113,"Undefined header"')
        return None


class _Faults:
    def __init__(self) -> None:
        self.delay_s = 0.0
        self.partial = False
        self.drop_next_reply = False
        self.disconnect_after: int | None = None  # drop the link after N more commands
        self.garbage_next = False


class FakeScpiServer:
    """Serve a handler (``line -> reply | None``) over TCP or a pty, with injectable faults."""

    def __init__(self, handler: Callable[[str], str | None] | None = None):
        self.device = FakePsu() if handler is None else None
        self.handler = handler or self.device.handle  # type: ignore[union-attr]
        self.faults = _Faults()
        self.commands = 0
        self.connections = 0
        self._stop = threading.Event()
        self._threads: list[threading.Thread] = []
        self._sock: socket.socket | None = None
        self._client: socket.socket | None = None
        self._master: int | None = None
        self.port: int | None = None
        self.pty_path: str | None = None
        self.refuse_connections = False

    # --- faults -------------------------------------------------------------------------------
    def pull_cable(self) -> None:
        """Drop the current connection now, and refuse new ones until ``plug_in``."""
        self.refuse_connections = True
        self._drop()
        if self._sock is not None:  # stop listening, so connects are refused like an unplugged instrument
            self._sock.close()
            self._sock = None

    def plug_in(self) -> None:
        self.refuse_connections = False
        if self.port is not None and self._sock is None and self.pty_path is None:
            self._listen("127.0.0.1", self.port)

    def _drop(self) -> None:
        if self._client is not None:
            try:
                self._client.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            self._client.close()
            self._client = None

    def _reply(self, line: str) -> bytes | None:
        self.commands += 1
        if self.faults.disconnect_after is not None:
            if self.faults.disconnect_after <= 0:
                self.faults.disconnect_after = None
                raise ConnectionAbortedError("injected disconnect")
            self.faults.disconnect_after -= 1
        reply = self.handler(line)
        if reply is None:
            return None
        if self.faults.drop_next_reply:
            self.faults.drop_next_reply = False
            return None
        if self.faults.garbage_next:
            self.faults.garbage_next = False
            return b"\xff\xfe??\n"
        if self.faults.delay_s:
            time.sleep(self.faults.delay_s)
        return (reply + "\n").encode()

    def _send(self, write: Callable[[bytes], None], data: bytes) -> None:
        if self.faults.partial and len(data) > 2:
            write(data[: len(data) // 2])
            time.sleep(0.05)
            write(data[len(data) // 2 :])
        else:
            write(data)

    # --- TCP ------------------------------------------------------------------------------------
    def serve_tcp(self, host: str = "127.0.0.1", port: int = 0) -> int:
        self._listen(host, port)
        t = threading.Thread(target=self._accept_loop, daemon=True)
        t.start()
        self._threads.append(t)
        return self.port  # type: ignore[return-value]

    def _listen(self, host: str, port: int) -> None:
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind((host, port))
        sock.listen(4)
        sock.settimeout(0.1)
        self.port = sock.getsockname()[1]
        self._sock = sock

    def _accept_loop(self) -> None:
        while not self._stop.is_set():
            sock = self._sock
            if sock is None:
                time.sleep(0.05)
                continue
            try:
                conn, _ = sock.accept()
            except (TimeoutError, OSError):
                continue
            if self.refuse_connections:
                conn.close()
                continue
            self._drop()
            self._client = conn
            self.connections += 1
            self._serve_conn(conn)

    def _serve_conn(self, conn: socket.socket) -> None:
        conn.settimeout(0.1)
        buf = b""
        while not self._stop.is_set() and self._client is conn:
            try:
                chunk = conn.recv(4096)
            except TimeoutError:
                continue
            except OSError:
                break
            if not chunk:
                break
            buf += chunk
            while b"\n" in buf:
                raw, _, buf = buf.partition(b"\n")
                try:
                    out = self._reply(raw.decode(errors="replace").strip())
                except ConnectionAbortedError:
                    self._drop()
                    return
                if out is not None:
                    try:
                        self._send(conn.sendall, out)
                    except OSError:
                        return

    # --- pseudo-terminal (looks like /dev/ttyACM0 to pyserial) -----------------------------------------
    def serve_pty(self) -> str:
        import tty

        master, slave = os.openpty()
        tty.setraw(slave)
        self._master = master
        self._slave = slave
        self.pty_path = os.ttyname(slave)
        t = threading.Thread(target=self._pty_loop, daemon=True)
        t.start()
        self._threads.append(t)
        return self.pty_path

    def _pty_loop(self) -> None:
        import select

        buf = b""
        while not self._stop.is_set():
            master = self._master
            if master is None:
                break
            try:
                r, _, _ = select.select([master], [], [], 0.1)
                if not r:
                    continue
                chunk = os.read(master, 4096)
            except (OSError, ValueError, TypeError):
                break
            buf += chunk
            while b"\n" in buf:
                raw, _, buf = buf.partition(b"\n")
                if self.refuse_connections:
                    continue  # cable pulled: the device hears nothing
                try:
                    out = self._reply(raw.decode(errors="replace").strip())
                except ConnectionAbortedError:
                    self.refuse_connections = True
                    continue
                if out is not None and self._master is not None:
                    self._send(lambda d: os.write(self._master, d), out)  # type: ignore[arg-type]

    def stop(self) -> None:
        self._stop.set()
        self._drop()
        if self._sock is not None:
            self._sock.close()
        for fd in (self._master, getattr(self, "_slave", None)):
            if fd is not None:
                try:
                    os.close(fd)
                except OSError:
                    pass
        self._master = None
        for t in self._threads:
            t.join(timeout=1)

    def __enter__(self) -> FakeScpiServer:
        return self

    def __exit__(self, *exc: object) -> None:
        self.stop()
