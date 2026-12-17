"""A virtual Pico rig: the real firmware logic on simulated hardware, served like a USB device.

The protocol and safety logic are the firmware's own (:class:`labframe.rigs.labframe_rig.Rig`,
byte-identical to ``firmware/pico/labframe_rig.py``); only the hardware is simulated:
a TMP36 taped to a 22 ohm resistor heated by PWM, with first-order thermal physics.

Serve it so host code opens it exactly like a real board::

    sim = PicoSim(speed=10)
    path, stop = sim.serve_pty()      # e.g. /dev/pts/7: serial.Serial(path, 115200)
    port, stop = sim.serve_tcp()      # serial.serial_for_url(f"socket://127.0.0.1:{port}")

or from a shell: ``python -m labframe.rigs.pico_sim --pty`` (or ``--tcp 5025``).

Time: the heater physics runs at ``speed`` times real time, so heating curves are quick
to watch; the firmware's watchdog runs in real time, because the host is real.

Fault injection: ``sim.disconnect()`` drops the link (the host sees a pulled cable; for
TCP a new client may connect, for a PTY call ``sim.reconnect()``), ``sim.set_delay(s)``
delays every reply, ``sim.set_partial(True)`` sends replies in two chunks with a gap,
and ``sim.hw.sensor_connected = False`` unplugs the TMP36.
"""

from __future__ import annotations

import argparse
import contextlib
import math
import os
import random
import select
import socket
import sys
import threading
import time
from collections.abc import Callable
from typing import Any

from labframe.rigs.labframe_rig import ADC_CHANNELS, Rig

PARTIAL_GAP_S = 0.05


class SimRigHardware:
    """Simulated Pico board: TMP36 on a PWM-heated resistor, plus the on-chip sensor.

    The heater temperature relaxes towards ``ambient_c + max_rise_c * duty`` with time
    constant ``tau_s`` (heater power is proportional to duty). ``clock`` gives real
    seconds; simulated time advances ``speed`` times faster, and :meth:`advance` jumps it.
    """

    ADC_LSB_V = 3.3 / 4096  # the RP2040 ADC is 12-bit

    def __init__(
        self,
        speed: float = 1.0,
        ambient_c: float = 22.0,
        tau_s: float = 40.0,
        max_rise_c: float = 45.0,
        noise_v: float = 0.0008,
        seed: int | None = None,
        clock: Callable[[], float] = time.monotonic,
        uid: str = "00000000DEADBEEF",
    ):
        self.speed = float(speed)
        self.ambient_c = ambient_c
        self.tau_s = tau_s
        self.max_rise_c = max_rise_c
        self.noise_v = noise_v
        self.uid = uid
        self.sensor_connected = True
        self.duty = 0.0
        self.temperature_c = ambient_c
        self._clock = clock
        self._rng = random.Random(seed)
        self._lock = threading.RLock()
        self._last_real = clock()
        self._sim_time = 0.0

    # --- simulated time ------------------------------------------------------------
    def sim_time(self) -> float:
        """Simulated seconds since start."""
        with self._lock:
            self._update()
            return self._sim_time

    def advance(self, seconds: float) -> None:
        """Jump simulated time forward (the heater keeps its current duty meanwhile)."""
        with self._lock:
            self._update()
            self._integrate(seconds)

    def _update(self) -> None:
        now = self._clock()
        dt = max(0.0, now - self._last_real) * self.speed
        self._last_real = now
        self._integrate(dt)

    def _integrate(self, dt: float) -> None:
        if dt <= 0:
            return
        target = self.ambient_c + self.max_rise_c * self.duty
        self.temperature_c = target + (self.temperature_c - target) * math.exp(-dt / self.tau_s)
        self._sim_time += dt

    # --- the hw interface Rig expects --------------------------------------------------
    def read_adc_volts(self, ch: int) -> float:
        with self._lock:
            self._update()
            if ch == 0:
                v = 0.5 + self.temperature_c / 100.0 if self.sensor_connected else 0.0
            elif 0 < ch < ADC_CHANNELS:
                v = 0.0  # nothing wired: reads near ground
            else:
                raise IndexError(f"no ADC channel {ch}")
            v += self._rng.gauss(0.0, self.noise_v)
            v = min(max(v, 0.0), 3.3)
            return round(v / self.ADC_LSB_V) * self.ADC_LSB_V

    def read_internal_temp(self) -> float:
        with self._lock:
            self._update()
            # The die sits a couple of degrees above ambient and barely sees the heater.
            return self.ambient_c + 2.0 + 0.05 * (self.temperature_c - self.ambient_c) + self._rng.gauss(0.0, 0.3)

    def set_pwm(self, duty: float) -> None:
        with self._lock:
            self._update()
            self.duty = min(max(float(duty), 0.0), 1.0)

    def unique_id(self) -> str:
        return self.uid


class _PtyLink:
    """A pseudo-terminal whose slave end looks like /dev/ttyACM0 to pyserial."""

    def __init__(self, sim: PicoSim, link: str | None = None):
        self.sim = sim
        self.link = link
        self.path = ""
        self._fds: tuple[int, int] | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.open()

    def open(self) -> str:
        import tty

        if self._fds is not None:
            return self.path
        master, slave = os.openpty()
        tty.setraw(slave)  # no echo, no line editing, no \n -> \r\n translation
        os.set_blocking(master, False)
        self._fds = (master, slave)
        self.path = os.ttyname(slave)
        if self.link:
            tmp = f"{self.link}.{os.getpid()}.tmp"
            with contextlib.suppress(FileNotFoundError):
                os.unlink(tmp)
            os.symlink(self.path, tmp)
            os.replace(tmp, self.link)
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, args=(master, self._stop), name="pico-sim-pty", daemon=True)
        self._thread.start()
        return self.path

    def _run(self, master: int, stop: threading.Event) -> None:
        while not stop.is_set():
            try:
                ready, _, _ = select.select([master], [], [], 0.05)
            except (OSError, ValueError):
                return
            if not ready:
                continue
            try:
                data = os.read(master, 1024)
            except BlockingIOError:
                continue
            except OSError:
                return
            if not data:
                return
            self.sim._respond(data, lambda chunk, fd=master: self._write(fd, chunk))

    def _write(self, fd: int, data: bytes) -> None:
        deadline = time.monotonic() + 1.0
        while data and time.monotonic() < deadline:
            try:
                n = os.write(fd, data)
            except BlockingIOError:  # nobody is reading the port: drop rather than block
                time.sleep(0.01)
                continue
            except OSError:
                return
            data = data[n:]

    def drop(self) -> None:
        """Close both ends: an open pyserial handle now fails, as if the cable were pulled."""
        self._stop.set()
        if self._thread is not None and self._thread is not threading.current_thread():
            self._thread.join(timeout=2)
        if self._fds is not None:
            for fd in self._fds:
                with contextlib.suppress(OSError):
                    os.close(fd)
            self._fds = None

    def close(self) -> None:
        self.drop()
        if self.link and os.path.islink(self.link):
            with contextlib.suppress(OSError):
                os.unlink(self.link)


class _TcpLink:
    """A raw TCP socket speaking the same newline protocol; one client at a time."""

    def __init__(self, sim: PicoSim, host: str = "127.0.0.1", port: int = 0):
        self.sim = sim
        self._server = socket.create_server((host, port))
        self.host = host
        self.port = self._server.getsockname()[1]
        self._client: socket.socket | None = None
        self._client_lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="pico-sim-tcp", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                ready, _, _ = select.select([self._server], [], [], 0.05)
                if not ready:
                    continue
                conn, _ = self._server.accept()
            except OSError:
                return
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            with self._client_lock:
                self._client = conn
            try:
                self._serve(conn)
            finally:
                with self._client_lock:
                    self._client = None
                with contextlib.suppress(OSError):
                    conn.close()

    def _serve(self, conn: socket.socket) -> None:
        while not self._stop.is_set():
            try:
                ready, _, _ = select.select([conn], [], [], 0.05)
                if not ready:
                    continue
                data = conn.recv(1024)
            except (OSError, ValueError):
                return
            if not data:
                return
            self.sim._respond(data, lambda chunk: self._send(conn, chunk))

    @staticmethod
    def _send(conn: socket.socket, data: bytes) -> None:
        with contextlib.suppress(OSError):
            conn.sendall(data)

    def drop(self) -> None:
        """Close the current client's connection; the listener stays up for the next one."""
        with self._client_lock:
            conn = self._client
        if conn is not None:
            with contextlib.suppress(OSError):
                conn.shutdown(socket.SHUT_RDWR)

    def close(self) -> None:
        self._stop.set()
        self.drop()
        self._thread.join(timeout=2)
        with contextlib.suppress(OSError):
            self._server.close()


class PicoSim:
    """The firmware's :class:`Rig` on :class:`SimRigHardware`, ticking in the background."""

    def __init__(
        self,
        speed: float = 1.0,
        seed: int | None = None,
        hardware: Any = None,
        clock: Callable[[], float] = time.monotonic,
        tick_s: float = 0.02,
    ):
        self.hw = hardware if hardware is not None else SimRigHardware(speed=speed, seed=seed)
        self.rig = Rig(self.hw, clock)
        self.tick_s = tick_s
        self._lock = threading.RLock()
        self._delay_s = 0.0
        self._partial = False
        self._links: list[_PtyLink | _TcpLink] = []
        self._stop = threading.Event()
        self._ticker: threading.Thread | None = None

    # --- fault injection -----------------------------------------------------------------
    def set_delay(self, seconds: float) -> None:
        """Delay every reply by ``seconds`` (a slow or busy device)."""
        self._delay_s = max(0.0, float(seconds))

    def set_partial(self, enabled: bool = True) -> None:
        """Send each reply in two chunks with a short gap between them."""
        self._partial = bool(enabled)

    def disconnect(self) -> None:
        """Drop every link, as if the USB cable were pulled. The firmware keeps running."""
        for link in self._links:
            link.drop()

    def reconnect(self) -> str | None:
        """Bring PTY links back after :meth:`disconnect` (as a new device node); return its path.

        Pass ``link=`` to :meth:`serve_pty` for a stable symlink that follows reconnects.
        TCP links need nothing: the next client is accepted as usual.
        """
        path = None
        for link in self._links:
            if isinstance(link, _PtyLink):
                path = link.open()
        return path

    # --- serving ---------------------------------------------------------------------------
    def serve_pty(self, link: str | None = None) -> tuple[str, Callable[[], None]]:
        """Serve on a new pseudo-terminal; return (device path, stop function)."""
        pty_link = _PtyLink(self, link=link)
        self._add(pty_link)
        return (link or pty_link.path), lambda: self._remove(pty_link)

    def serve_tcp(self, host: str = "127.0.0.1", port: int = 0) -> tuple[int, Callable[[], None]]:
        """Serve on a TCP port (0 picks a free one); return (port, stop function)."""
        tcp_link = _TcpLink(self, host, port)
        self._add(tcp_link)
        return tcp_link.port, lambda: self._remove(tcp_link)

    def command(self, line: str) -> str | None:
        """Send one command directly, bypassing any link (handy in tests)."""
        with self._lock:
            return self.rig.handle(line)

    def close(self) -> None:
        """Stop every link and the background ticker (PWM is switched off)."""
        for link in list(self._links):
            self._remove(link)
        self._stop_ticker()

    # --- internals ---------------------------------------------------------------------
    def _add(self, link: _PtyLink | _TcpLink) -> None:
        self._links.append(link)
        if self._ticker is None:
            self._stop = threading.Event()
            self._ticker = threading.Thread(target=self._tick_loop, name="pico-sim-tick", daemon=True)
            self._ticker.start()

    def _remove(self, link: _PtyLink | _TcpLink) -> None:
        link.close()
        if link in self._links:
            self._links.remove(link)
        if not self._links:
            self._stop_ticker()

    def _stop_ticker(self) -> None:
        if self._ticker is not None:
            self._stop.set()
            self._ticker.join(timeout=2)
            self._ticker = None
        with self._lock:
            self.rig.handle("SOUR:PWM 0")  # the board is unplugged: heater off

    def _tick_loop(self) -> None:
        while not self._stop.wait(self.tick_s):
            with self._lock:
                self.rig.tick()

    def _respond(self, data: bytes, write: Callable[[bytes], None]) -> None:
        text = data.decode("ascii", "replace")
        with self._lock:
            replies = self.rig.feed(text)
        for reply in replies:
            if self._delay_s:
                time.sleep(self._delay_s)
            payload = (reply + "\n").encode("ascii", "replace")
            if self._partial and len(payload) > 1:
                half = len(payload) // 2
                write(payload[:half])
                time.sleep(PARTIAL_GAP_S)
                write(payload[half:])
            else:
                write(payload)


def serve_pty(sim: PicoSim | None = None, link: str | None = None, **kwargs: Any) -> tuple[str, Callable[[], None]]:
    """Serve a virtual Pico rig on a pseudo-terminal; return (device path, stop function)."""
    return (sim or PicoSim(**kwargs)).serve_pty(link=link)


def serve_tcp(host: str = "127.0.0.1", port: int = 0, sim: PicoSim | None = None, **kwargs: Any) -> tuple[int, Callable[[], None]]:
    """Serve a virtual Pico rig on a TCP port; return (port, stop function)."""
    return (sim or PicoSim(**kwargs)).serve_tcp(host, port)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m labframe.rigs.pico_sim",
        description="Run a virtual Labframe Pico rig (TMP36 + PWM heater) on a pseudo-terminal or TCP port.",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--pty", action="store_true", help="serve on a pseudo-terminal (default)")
    mode.add_argument("--tcp", type=int, metavar="PORT", help="serve on a TCP port instead (0 picks a free one)")
    parser.add_argument("--host", default="127.0.0.1", help="TCP address to listen on (default 127.0.0.1)")
    parser.add_argument("--speed", type=float, default=1.0, help="heater physics runs N times faster than real time")
    parser.add_argument("--link", help="also create this symlink to the PTY (e.g. /tmp/ttyLABFRAME0)")
    parser.add_argument("--seed", type=int, default=None, help="noise seed")
    args = parser.parse_args(argv)

    sim = PicoSim(speed=args.speed, seed=args.seed)
    if args.tcp is not None:
        port, stop = sim.serve_tcp(args.host, args.tcp)
        print(f"Virtual Pico rig on tcp://{args.host}:{port}  (pyserial: socket://{args.host}:{port})", flush=True)
    else:
        if not hasattr(os, "openpty"):
            parser.error("--pty needs a POSIX system; use --tcp PORT on Windows")
        path, stop = sim.serve_pty(link=args.link)
        print(f"Virtual Pico rig on {path}  (115200 8N1; speed x{args.speed:g})", flush=True)
    print("Try: *IDN?  MEAS:TEMP?  SOUR:PWM 0.3  SYST:ERR?   Ctrl-C to stop.", file=sys.stderr, flush=True)
    try:
        while True:
            time.sleep(3600)
    except KeyboardInterrupt:
        pass
    finally:
        stop()
        sim.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
