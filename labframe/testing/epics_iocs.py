"""EPICS IOCs served over real Channel Access, for testing Labframe against a beamline-like control system.

These are caproto servers (``caproto.server.PVGroup``) that expose the PVs a beamline
exposes, and that ophyd's ordinary EPICS devices talk to over the wire, exactly as they
would to a real IOC::

    LF:m1.VAL  .RBV  .DMOV  .MOVN  .HLM  .LLM  .HLS  .LLS  .LVIO  .STOP  .SPMG
    LF:m1.VELO .ACCL .EGU   .DESC  .PREC .OFF  .DIR  .FOFF .SET   .TDIR  .HOMF  .HOMR
    LF:det:counts  LF:det:gain              a counter seeing a Gaussian beam vs a motor's position
    LF:tc:SP       LF:tc:RBV                a temperature controller with first-order dynamics

``ophyd.EpicsMotor(prefix="LF:m1", name="m1")`` connects, reads, and moves (``set()``
completes on ``.DMOV``); ``EpicsSignal("LF:tc:SP")`` sets and reads back.

Motor record behaviour modelled (EPICS motor record reference, R7-x):

* a put to ``.VAL`` inside the soft limits starts a move at ``.VELO`` (units/s); ``.RBV``
  updates as it moves, ``.DMOV`` goes 0 and back to 1, ``.MOVN`` is 1 during it, ``.TDIR``
  is the direction. A put while moving retargets the move. A put to the current position
  still toggles ``.DMOV`` (0 then 1), so put-completion and ophyd's status both finish.
* a put outside ``.LLM``..``.HLM`` is *accepted at the CA level* (no put error, as for the real
  record) but refused by the record: ``.LVIO`` = 1, ``.VAL`` is restored to its previous value,
  nothing moves, and ``.DMOV`` stays 1. ``.HLM`` == ``.LLM`` disables the soft limits.
* the soft limits are also reported as ``.VAL``'s control limits (DBR_CTRL), which is where
  ophyd's ``EpicsMotor.limits`` comes from, and they are re-posted when ``.HLM``/``.LLM`` change.
* hard travel limits (the ends of the simulated axis) stop the move and raise ``.HLS``/``.LLS``,
  with a MAJOR alarm on ``.RBV``; ``.VAL`` is synced to ``.RBV``. ophyd fails the move status.
* ``.STOP`` = 1 stops at once (``.VAL`` <- ``.RBV``, ``.DMOV`` = 1) and resets to 0;
  ``.SPMG`` = Stop/Pause stops and inhibits motion until Go/Move.

Not modelled: acceleration ramps (``.ACCL`` is stored only), backlash, dial/user offsets
(``.OFF``/``.DIR``/``.SET`` are stored, user == dial), homing (``.HOMF``/``.HOMR`` are logged
only), retries/deadband (``.RDBD``), encoders, and the bare record name (``LF:m1`` without a
field). See docs/realistic-testing.md.

Isolation: :func:`configure_ca_environment` points both the servers and the CA client at
127.0.0.1 on free ports (``EPICS_CA_AUTO_ADDR_LIST=NO``, ``EPICS_CA_ADDR_LIST`` with an
explicit port per IOC, a private repeater/beacon port), so nothing is broadcast to a real
network and a real beamline's PVs can never be reached. libca reads these variables when
it creates its first channel, so call it before any EPICS channel exists in the process
(:func:`start_iocs` does).

Fault injection on the handle :func:`start_iocs` returns: ``kill(ioc)`` (the IOC process
dies: listening sockets close and every client circuit is cut, so clients see a
disconnect at once), ``restart(ioc)`` (a reboot: PVs come back with autosaved settings and
the axes where they physically are), ``pause(ioc)``/``resume(ioc)`` (a hung IOC: TCP stays up,
nothing answers, like SIGSTOP), ``set_stuck(motor)`` (the controller accepts moves but the
axis never moves and ``.DMOV`` never returns to 1), and ``trip_limit_switch(motor, side)``.
Every CA client write is recorded in ``handle.write_log`` (PV, value, time, outcome), so a
test can prove what did, and did not, reach the IOC.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import math
import os
import random
import socket
import threading
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from typing import Any

try:
    from caproto import AlarmSeverity, AlarmStatus
    from caproto.asyncio.server import Context as _AsyncioContext
    from caproto.asyncio.utils import _TransportWrapper
    from caproto.server import PVGroup, pvproperty
    from caproto.server.server import PvpropertyDouble, PvpropertyEnum, PvpropertyInteger, PvpropertyString
except ImportError as exc:  # pragma: no cover - exercised only without caproto
    raise ImportError('labframe.testing.epics_iocs needs caproto: pip install "labframe[epics]" (or `pip install caproto`)') from exc

__all__ = [
    "CaEnvironment",
    "IocHandle",
    "IocServer",
    "SimAxis",
    "SimDetector",
    "SimMotorRecord",
    "SimTemperatureController",
    "WriteLog",
    "configure_ca_environment",
    "free_port",
    "select_ca_client",
    "start_iocs",
]

logger = logging.getLogger("labframe.testing.epics")

IOC_SLOTS = ("motors", "detector", "tc")


# =========================================================================================
# Network isolation
# =========================================================================================


def free_port(host: str = "127.0.0.1") -> int:
    """A port number free for both TCP and UDP on ``host`` (CA servers use the same number for both)."""
    for _ in range(100):
        tcp = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        udp = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            tcp.bind((host, 0))
            port = tcp.getsockname()[1]
            udp.bind((host, port))
            return port
        except OSError:
            continue
        finally:
            tcp.close()
            udp.close()
    raise OSError("no free TCP+UDP port found")


@dataclass(frozen=True)
class CaEnvironment:
    """The loopback-only Channel Access set-up shared by every IOC and client in this process."""

    ports: dict[str, int]
    repeater_port: int

    @property
    def addr_list(self) -> str:
        return " ".join(f"127.0.0.1:{p}" for p in self.ports.values())


_ENV: CaEnvironment | None = None
_ENV_LOCK = threading.Lock()


def configure_ca_environment() -> CaEnvironment:
    """Point CA servers and clients at 127.0.0.1 on private ports, once per process.

    Each IOC slot (motors, detector, tc) gets its own UDP search/TCP port, listed with its
    port in ``EPICS_CA_ADDR_LIST`` (as you would list IOCs on different hosts), with
    ``EPICS_CA_AUTO_ADDR_LIST=NO`` so the client never broadcasts. Beacons and the repeater
    use another private port. A child process inherits the same set-up through
    ``LABFRAME_CA_PORTS``.
    """
    global _ENV
    with _ENV_LOCK:
        if _ENV is not None:
            return _ENV
        inherited = os.environ.get("LABFRAME_CA_PORTS")
        if inherited:
            parts = [int(p) for p in inherited.split(",")]
            ports, repeater = dict(zip(IOC_SLOTS, parts[: len(IOC_SLOTS)])), parts[len(IOC_SLOTS)]
        else:
            chosen: list[int] = []
            while len(chosen) < len(IOC_SLOTS) + 1:
                p = free_port()
                if p not in chosen:
                    chosen.append(p)
            ports, repeater = dict(zip(IOC_SLOTS, chosen[: len(IOC_SLOTS)])), chosen[-1]
        env = CaEnvironment(ports=ports, repeater_port=repeater)
        os.environ.update(
            {
                "LABFRAME_CA_PORTS": ",".join(str(p) for p in [*ports.values(), repeater]),
                # client
                "EPICS_CA_AUTO_ADDR_LIST": "NO",
                "EPICS_CA_ADDR_LIST": env.addr_list,
                "EPICS_CA_SERVER_PORT": str(ports["motors"]),
                "EPICS_CA_REPEATER_PORT": str(repeater),
                "EPICS_CA_MAX_SEARCH_PERIOD": "60",
                # servers (caproto)
                "EPICS_CAS_INTF_ADDR_LIST": "127.0.0.1",
                "EPICS_CAS_AUTO_BEACON_ADDR_LIST": "NO",
                "EPICS_CAS_BEACON_ADDR_LIST": "127.0.0.1",
                "EPICS_CAS_BEACON_PORT": str(repeater),
                # caproto's own client, if ophyd uses it
                "EPICS_PVA_AUTO_ADDR_LIST": "NO",
            }
        )
        _start_repeater(repeater)
        _ENV = env
        return env


def _start_repeater(port: int) -> None:
    """A CA repeater on the private port (caproto's), so libca registers with it and hears IOC beacons.

    Real hosts run ``caRepeater``; libca uses its forwarded beacons to notice an IOC that
    came back and reconnect at once instead of waiting for its search back-off.
    """
    try:
        from caproto.sync.repeater import _run_repeater
    except ImportError:  # pragma: no cover
        return
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM, socket.IPPROTO_UDP)
    try:
        sock.bind(("127.0.0.1", port))
    except OSError:  # one is already running on this port (another process of this test run)
        sock.close()
        return

    def run() -> None:
        try:
            _run_repeater(sock, ("127.0.0.1", port))
        except Exception as exc:  # pragma: no cover - the repeater is a convenience
            logger.debug("CA repeater stopped: %s", exc)

    threading.Thread(target=run, name="ca-repeater", daemon=True).start()


def _pyepics_has_channels() -> bool:
    try:
        import epics.ca as ca
    except Exception:
        return False
    return any(bool(v) for v in getattr(ca, "_cache", {}).values())


def select_ca_client(prefer: str = "pyepics") -> str:
    """Make ophyd talk Channel Access through pyepics (libca, as beamlines do) if it loads, else caproto.

    pyepics ships EPICS base's ``libca`` in its wheel, so ophyd's default control layer is
    the same C client a beamline runs. If libca can't be loaded here, fall back to
    caproto's pure-Python threading client (``ophyd.set_cl("caproto")``). Returns the
    layer name in use. Call :func:`configure_ca_environment` first.
    """
    import ophyd

    if prefer == "pyepics":
        try:
            import epics.ca

            epics.ca.find_libca()
            if getattr(ophyd.cl, "name", None) != "pyepics":
                ophyd.set_cl("pyepics")
            return "pyepics"
        except Exception as exc:  # no libca for this platform: caproto's client speaks the same protocol
            logger.info("pyepics/libca unavailable (%s); using caproto's CA client", exc)
    if getattr(ophyd.cl, "name", None) != "caproto":
        ophyd.set_cl("caproto")
    return "caproto"


# =========================================================================================
# Write log: what CA clients wrote to the IOCs
# =========================================================================================


@dataclass
class Write:
    t: float
    pv: str
    value: Any
    outcome: str = "accepted"


class WriteLog:
    """Every Channel Access client write any IOC received, in order (thread-safe)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._items: list[Write] = []

    def record(self, pv: str, value: Any) -> Write:
        w = Write(time.time(), pv, value)
        with self._lock:
            self._items.append(w)
        return w

    def entries(self, pv: str | None = None) -> list[Write]:
        with self._lock:
            return [w for w in self._items if pv is None or w.pv == pv]

    def values(self, pv: str, outcome: str | None = None) -> list[Any]:
        return [w.value for w in self.entries(pv) if outcome is None or w.outcome == outcome]

    def pvs(self) -> list[str]:
        return [w.pv for w in self.entries()]

    def clear(self) -> None:
        with self._lock:
            self._items.clear()

    def __len__(self) -> int:
        with self._lock:
            return len(self._items)

    def __iter__(self) -> Iterator[Write]:
        return iter(self.entries())


def _plain(data: Any) -> Any:
    """A CA write's payload as a plain Python value (scalars unwrapped, strings decoded)."""
    if isinstance(data, (bytes, bytearray)):
        return bytes(data).split(b"\0", 1)[0].decode("latin-1")
    try:
        if len(data) == 1 and not isinstance(data, str):
            data = data[0]
    except TypeError:
        pass
    if isinstance(data, (bytes, bytearray)):
        return bytes(data).split(b"\0", 1)[0].decode("latin-1")
    if hasattr(data, "item"):
        data = data.item()
    return data


class _Logged:
    """Mixin: record every write a CA client makes (``write_from_dbr`` is the wire path only)."""

    current_write: Write | None = None  # the CA write being processed, for the record to annotate

    async def write_from_dbr(self, data: Any, data_type: Any, metadata: Any, *, flags: int = 0) -> Any:
        log: WriteLog | None = getattr(getattr(self, "group", None), "write_log", None)
        entry = log.record(self.pvname, _plain(data)) if log is not None else None  # type: ignore[attr-defined]
        self.current_write = entry
        try:
            return await super().write_from_dbr(data, data_type, metadata, flags=flags)  # type: ignore[misc]
        except Exception as exc:
            if entry is not None:
                entry.outcome = f"error: {type(exc).__name__}: {exc}"
            raise
        finally:
            self.current_write = None


def _annotate(prop: Any, outcome: str) -> None:
    """Note what the record did with the CA write in progress (nothing, for a write made on the IOC itself)."""
    w = getattr(prop, "current_write", None)
    if w is not None:
        w.outcome = outcome


class LoggedDouble(_Logged, PvpropertyDouble):
    pass


class LoggedInteger(_Logged, PvpropertyInteger):
    pass


class LoggedEnum(_Logged, PvpropertyEnum):
    pass


class LoggedString(_Logged, PvpropertyString):
    pass


class _RecordDecides(LoggedDouble):
    """A setpoint whose record decides what to do with out-of-range puts (no CA-level refusal).

    caproto refuses a put outside a PV's control limits with a CA error; EPICS records don't:
    the motor record accepts the put and sets LVIO, an ao record clamps to DRVL/DRVH.
    """

    async def verify_value(self, value: Any) -> Any:
        if self.putter is not None:
            return await self.putter(self, value)
        return value


# =========================================================================================
# Motor record
# =========================================================================================


@dataclass
class SimAxis:
    """The physical axis behind a motor record: where it is and where its travel ends.

    It outlives the IOC: if the IOC is killed and restarted, the axis is where it was.
    """

    position: float = 0.0
    hard_low: float = -math.inf
    hard_high: float = math.inf
    stuck: bool = False  # the controller accepts moves but the axis never moves (DMOV never returns)


@dataclass
class _MotorSettings:
    """The settings an IOC restores from autosave on reboot."""

    hlm: float
    llm: float
    velo: float
    accl: float
    egu: str
    desc: str
    prec: int


class SimMotorRecord(PVGroup):
    """One EPICS motor record (the fields ophyd's ``EpicsMotor`` and beamline clients use)."""

    val = pvproperty(name=".VAL", value=0.0, dtype=_RecordDecides, precision=3, doc="User desired value (setpoint)")
    rbv = pvproperty(name=".RBV", value=0.0, read_only=True, precision=3, doc="User readback value")
    dmov = pvproperty(name=".DMOV", value=1, read_only=True, doc="Done moving to value (1 = done)")
    movn = pvproperty(name=".MOVN", value=0, read_only=True, doc="Motor is moving")
    hlm = pvproperty(name=".HLM", value=0.0, dtype=LoggedDouble, precision=3, doc="User high (soft) limit")
    llm = pvproperty(name=".LLM", value=0.0, dtype=LoggedDouble, precision=3, doc="User low (soft) limit")
    hls = pvproperty(name=".HLS", value=0, read_only=True, doc="At high limit switch")
    lls = pvproperty(name=".LLS", value=0, read_only=True, doc="At low limit switch")
    lvio = pvproperty(name=".LVIO", value=0, read_only=True, doc="Limit violation (last move refused)")
    tdir = pvproperty(name=".TDIR", value=0, read_only=True, doc="Direction of travel (1 = positive)")
    stop = pvproperty(name=".STOP", value=0, dtype=LoggedInteger, doc="Stop (write 1)")
    spmg = pvproperty(name=".SPMG", value="Go", dtype=LoggedEnum, enum_strings=("Stop", "Pause", "Move", "Go"), doc="Stop/Pause/Move/Go")
    velo = pvproperty(name=".VELO", value=1.0, dtype=LoggedDouble, precision=3, doc="Velocity (EGU/s)")
    accl = pvproperty(name=".ACCL", value=0.2, dtype=LoggedDouble, precision=3, doc="Seconds to velocity (stored only)")
    egu = pvproperty(name=".EGU", value="mm", dtype=LoggedString, doc="Engineering units")
    desc = pvproperty(name=".DESC", value="", dtype=LoggedString, doc="Description")
    prec = pvproperty(name=".PREC", value=3, dtype=LoggedInteger, doc="Display precision")
    off = pvproperty(name=".OFF", value=0.0, dtype=LoggedDouble, precision=3, doc="User offset (stored only)")
    dir = pvproperty(name=".DIR", value="Pos", dtype=LoggedEnum, enum_strings=("Pos", "Neg"), doc="User direction (stored only)")
    foff = pvproperty(name=".FOFF", value="Variable", dtype=LoggedEnum, enum_strings=("Variable", "Frozen"), doc="Offset freeze switch")
    set_ = pvproperty(name=".SET", value="Use", dtype=LoggedEnum, enum_strings=("Use", "Set"), doc="Set/Use switch")
    homf = pvproperty(name=".HOMF", value=0, dtype=LoggedInteger, doc="Home forward (logged only)")
    homr = pvproperty(name=".HOMR", value=0, dtype=LoggedInteger, doc="Home reverse (logged only)")

    def __init__(self, *args: Any, axis: SimAxis, settings: _MotorSettings, write_log: WriteLog, tick_s: float = 0.02, **kwargs: Any):
        super().__init__(*args, **kwargs)
        self.axis = axis
        self.settings = settings
        self.write_log = write_log
        self.tick_s = tick_s
        self._target: float | None = None
        self._lim_posted: tuple[int, int] | None = None
        # Initial values, set before the server starts (no clients yet, nothing to publish).
        pos = float(axis.position)
        for prop, value in (
            (self.val, pos),
            (self.rbv, pos),
            (self.hlm, settings.hlm),
            (self.llm, settings.llm),
            (self.velo, settings.velo),
            (self.accl, settings.accl),
            (self.egu, settings.egu),
            (self.desc, settings.desc),
            (self.prec, settings.prec),
        ):
            prop._data["value"] = value
        for prop in (self.val, self.rbv, self.hlm, self.llm):
            prop._data["precision"] = settings.prec
            prop._data["units"] = settings.egu
        self._set_ctrl_limits_now()

    # --- helpers ------------------------------------------------------------------------------
    @property
    def moving(self) -> bool:
        return self._target is not None

    def _soft_limits(self) -> tuple[float, float] | None:
        lo, hi = float(self.llm.value), float(self.hlm.value)
        return None if lo == hi else (min(lo, hi), max(lo, hi))

    def _set_ctrl_limits_now(self) -> None:
        lim = self._soft_limits() or (0.0, 0.0)
        for key in ("lower_ctrl_limit", "lower_disp_limit"):
            self.val._data[key] = lim[0]
        for key in ("upper_ctrl_limit", "upper_disp_limit"):
            self.val._data[key] = lim[1]

    async def _post_ctrl_limits(self) -> None:
        lim = self._soft_limits() or (0.0, 0.0)
        await self.val.write_metadata(lower_ctrl_limit=lim[0], upper_ctrl_limit=lim[1], lower_disp_limit=lim[0], upper_disp_limit=lim[1])

    async def _post_limit_switches(self) -> None:
        ax = self.axis
        hls, lls = int(ax.position >= ax.hard_high), int(ax.position <= ax.hard_low)
        if self._lim_posted != (hls, lls):
            self._lim_posted = (hls, lls)
            await self.hls.write(hls)
            await self.lls.write(lls)

    async def _post_rbv(self) -> None:
        ax = self.axis
        await self._post_limit_switches()
        if ax.position >= ax.hard_high:
            await self.rbv.write(ax.position, status=AlarmStatus.HIGH, severity=AlarmSeverity.MAJOR_ALARM)
        elif ax.position <= ax.hard_low:
            await self.rbv.write(ax.position, status=AlarmStatus.LOW, severity=AlarmSeverity.MAJOR_ALARM)
        else:
            await self.rbv.write(ax.position, status=AlarmStatus.NO_ALARM, severity=AlarmSeverity.NO_ALARM)

    async def _finish(self) -> None:
        """End the move where the axis is: VAL <- RBV only if it didn't arrive (stop, limit switch)."""
        target, self._target = self._target, None
        await self._post_rbv()
        if target is None or abs(self.axis.position - target) > 1e-12:
            await self.val.write(self.axis.position, verify_value=False)
        await self.movn.write(0)
        await self.dmov.write(1)

    # --- record processing --------------------------------------------------------------------
    @val.putter
    async def val(self, instance: Any, value: Any) -> Any:
        value = float(value)
        lim = self._soft_limits()
        if lim is not None and not (lim[0] <= value <= lim[1]):
            # Motor record: refuse the move, flag LVIO, restore VAL; no motion, DMOV unchanged.
            await self.lvio.write(1)
            _annotate(instance, f"rejected: LVIO (outside soft limits {lim[0]}..{lim[1]})")
            return instance.value
        if self.lvio.value:
            await self.lvio.write(0)
        if self.spmg.value in ("Stop", "Pause"):
            _annotate(instance, f"accepted, not moving: SPMG={self.spmg.value}")
            return value
        await self.tdir.write(1 if value >= self.axis.position else 0)
        if self._target is None:
            await self.dmov.write(0)
            await self.movn.write(1)
        self._target = value
        return value

    @hlm.putter
    async def hlm(self, instance: Any, value: Any) -> Any:
        self.settings.hlm = float(value)
        instance._data["value"] = float(value)  # so _post_ctrl_limits sees it before the HLM monitor goes out
        await self._post_ctrl_limits()
        return float(value)

    @llm.putter
    async def llm(self, instance: Any, value: Any) -> Any:
        self.settings.llm = float(value)
        instance._data["value"] = float(value)
        await self._post_ctrl_limits()
        return float(value)

    @velo.putter
    async def velo(self, instance: Any, value: Any) -> Any:
        self.settings.velo = max(float(value), 0.0)
        return self.settings.velo

    @stop.putter
    async def stop(self, instance: Any, value: Any) -> Any:
        if int(value) and self._target is not None:
            await self._finish()
        return 0  # the record resets STOP after processing it

    @spmg.putter
    async def spmg(self, instance: Any, value: Any) -> Any:
        if value in ("Stop", "Pause") and self._target is not None:
            await self._finish()
        return value

    @rbv.startup
    async def rbv(self, instance: Any, async_lib: Any) -> None:
        """The driver's poll loop: move the axis toward the target at VELO, update RBV, finish on arrival or a limit."""
        await self._post_rbv()
        while True:
            await async_lib.library.sleep(self.tick_s)
            target = self._target
            if target is None:
                continue
            ax = self.axis
            if ax.stuck:
                continue  # stalled: MOVN=1, DMOV=0, RBV frozen, forever (until STOP)
            step = max(float(self.velo.value), 0.0) * self.tick_s
            diff = target - ax.position
            new = target if abs(diff) <= step else ax.position + math.copysign(step, diff)
            hit = False
            if diff > 0 and new >= ax.hard_high:
                new, hit = ax.hard_high, True
            elif diff < 0 and new <= ax.hard_low:
                new, hit = ax.hard_low, True
            ax.position = new
            if hit or new == target:
                await self._finish()
            else:
                await self._post_rbv()


# =========================================================================================
# Detector and temperature controller
# =========================================================================================


class SimDetector(PVGroup):
    """A counter seeing a Gaussian beam profile as a function of one motor's (physical) position."""

    counts = pvproperty(name="counts", value=0.0, read_only=True, precision=2, units="counts", doc="Counts in the last read")
    gain = pvproperty(name="gain", value=1.0, dtype=LoggedDouble, precision=3, lower_ctrl_limit=0.0, upper_ctrl_limit=100.0, doc="Amplifier gain")

    def __init__(
        self,
        *args: Any,
        position: Callable[[], float],
        write_log: WriteLog,
        center: float = 0.0,
        sigma: float = 1.0,
        peak: float = 1000.0,
        background: float = 2.0,
        noise: float = 0.0,
        seed: int = 0,
        **kwargs: Any,
    ):
        super().__init__(*args, **kwargs)
        self.position = position
        self.write_log = write_log
        self.center, self.sigma, self.peak, self.background, self.noise = center, sigma, peak, background, noise
        self._rng = random.Random(seed)

    def expected(self, x: float | None = None, gain: float | None = None) -> float:
        x = self.position() if x is None else x
        g = float(self.gain.value) if gain is None else gain
        return g * (self.background + self.peak * math.exp(-((x - self.center) ** 2) / (2 * self.sigma**2)))

    def _sample(self) -> float:
        v = self.expected()
        if self.noise:
            v += self._rng.gauss(0.0, self.noise * math.sqrt(max(v, 1.0)))
        return max(v, 0.0)

    @counts.getter
    async def counts(self, instance: Any) -> float:
        return self._sample()

    @counts.scan(period=0.2)
    async def counts(self, instance: Any, async_lib: Any) -> None:
        await instance.write(self._sample())


class SimTemperatureController(PVGroup):
    """A temperature controller: setpoint ``SP`` (clamped to its drive limits, like an ao record) and ``RBV`` lagging it."""

    SP = pvproperty(name="SP", value=25.0, dtype=_RecordDecides, precision=2, units="degC", doc="Setpoint")
    RBV = pvproperty(name="RBV", value=25.0, read_only=True, precision=2, units="degC", doc="Measured temperature")

    def __init__(self, *args: Any, write_log: WriteLog, tau_s: float = 0.5, drive_limits: tuple[float, float] = (0.0, 150.0), start: float = 25.0, **kwargs: Any):
        super().__init__(*args, **kwargs)
        self.write_log = write_log
        self.tau_s = tau_s
        self.drive_limits = drive_limits
        self.temperature = start
        self.SP._data["value"] = start
        self.RBV._data["value"] = start
        for key, v in (("lower_ctrl_limit", drive_limits[0]), ("upper_ctrl_limit", drive_limits[1]), ("lower_disp_limit", drive_limits[0]), ("upper_disp_limit", drive_limits[1])):
            self.SP._data[key] = v

    @SP.putter
    async def SP(self, instance: Any, value: Any) -> Any:
        lo, hi = self.drive_limits
        clamped = min(max(float(value), lo), hi)
        if clamped != float(value):
            _annotate(instance, f"clamped to {clamped} (drive limits {lo}..{hi})")
        return clamped

    @RBV.scan(period=0.05)
    async def RBV(self, instance: Any, async_lib: Any) -> None:
        sp = float(self.SP.value)
        self.temperature += (sp - self.temperature) * (1 - math.exp(-0.05 / max(self.tau_s, 1e-6)))
        await instance.write(round(self.temperature, 4))


# =========================================================================================
# Running an IOC: a caproto server on its own port and event loop, with kill/pause
# =========================================================================================


class _Context(_AsyncioContext):
    """caproto's asyncio server, keeping hold of its listeners so a kill can close them like a dying process."""

    def __init__(self, pvdb: dict[str, Any], port: int):
        super().__init__(pvdb, ["127.0.0.1"])
        self.ca_server_port = port  # UDP search port and first TCP port tried (one per IOC here)
        self._listeners: list[asyncio.AbstractServer] = []
        self.ready = threading.Event()

    async def server_accept_loop(self, sock: socket.socket) -> None:
        def _new_client(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
            transport = _TransportWrapper(reader, writer)
            self.server_tasks.create(self.tcp_handler(transport, transport.getpeername()))

        self._listeners.append(await asyncio.start_server(_new_client, sock=sock))

    async def _announce_ready(self, async_lib: Any) -> None:
        # Runs once UDP is bound and the accept loops are scheduled; wait for every listener to be up.
        while len(self._listeners) < len(self.tcp_sockets):
            await asyncio.sleep(0.005)
        self.ready.set()

    async def die(self) -> None:
        """Close every socket at once, as the OS does when an IOC process is killed."""
        for srv in self._listeners:
            srv.close()
        for circuit in list(self.circuits):
            with contextlib.suppress(Exception):
                circuit.client.writer.transport.abort()
        for sock in list(self.udp_socks.values()):
            with contextlib.suppress(Exception):
                sock.close()


class IocServer:
    """One IOC: a set of PV groups served by caproto on a fixed port, in a background thread."""

    def __init__(self, name: str, port: int, build: Callable[[], dict[str, PVGroup]]):
        self.name = name
        self.port = port
        self.build = build
        self.groups: dict[str, PVGroup] = {}
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._ctx: _Context | None = None
        self._task: asyncio.Task[Any] | None = None
        self._resume = threading.Event()
        self._resume.set()
        self.paused = False

    @property
    def alive(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    @property
    def pvdb(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for g in self.groups.values():
            out.update(g.pvdb)
        return out

    def start(self, timeout: float = 5.0) -> IocServer:
        if self.alive:
            return self
        self.groups = self.build()
        pvdb = self.pvdb
        loop = asyncio.new_event_loop()
        self._loop = loop
        made = threading.Event()

        async def serve() -> None:
            ctx = _Context(pvdb, self.port)  # caproto's queues must be made inside their loop
            self._ctx = ctx
            made.set()
            await ctx.run(startup_hook=ctx._announce_ready)

        def run() -> None:
            asyncio.set_event_loop(loop)
            self._task = loop.create_task(serve())
            try:
                loop.run_until_complete(self._task)
            except (asyncio.CancelledError, Exception) as exc:  # killed, or a server error
                if not isinstance(exc, asyncio.CancelledError):
                    logger.debug("IOC %s exited: %s", self.name, exc)
            finally:
                made.set()
                with contextlib.suppress(Exception):
                    pending = [t for t in asyncio.all_tasks(loop) if not t.done()]
                    for t in pending:
                        t.cancel()
                    loop.run_until_complete(asyncio.gather(*pending, return_exceptions=True))
                loop.close()

        self._thread = threading.Thread(target=run, name=f"ioc-{self.name}", daemon=True)
        self._thread.start()
        made.wait(timeout)
        ctx = self._ctx
        if ctx is None or not ctx.ready.wait(timeout):
            raise RuntimeError(f"IOC {self.name} did not start on port {self.port} within {timeout}s")
        if ctx.port != self.port:
            logger.info("IOC %s: TCP port %d taken, serving on %d (searches still on %d)", self.name, self.port, ctx.port, self.port)
        return self

    def kill(self, timeout: float = 5.0) -> None:
        """The IOC dies: every socket closes at once and its PVs disconnect."""
        loop, ctx, task = self._loop, self._ctx, self._task
        if loop is None or ctx is None or not self.alive:
            return
        self.resume()

        async def _die() -> None:
            await ctx.die()
            if task is not None:
                task.cancel()

        with contextlib.suppress(RuntimeError):  # loop already closed
            asyncio.run_coroutine_threadsafe(_die(), loop)
        if self._thread is not None:
            self._thread.join(timeout)
        self._loop = self._ctx = self._task = None
        self._thread = None

    stop = kill

    def restart(self, timeout: float = 5.0) -> IocServer:
        """Reboot: kill if running, then start with fresh PVs (settings from autosave, axes where they are)."""
        self.kill()
        return self.start(timeout)

    def pause(self) -> None:
        """Hang the IOC (like SIGSTOP): its event loop blocks; TCP stays up, but nothing answers."""
        if self._loop is None or self.paused:
            return
        self._resume.clear()
        self.paused = True
        self._loop.call_soon_threadsafe(self._resume.wait)

    def resume(self) -> None:
        self.paused = False
        self._resume.set()

    def call(self, coro: Any, timeout: float = 5.0) -> Any:
        """Run a coroutine on the IOC's loop (like typing at the IOC shell) and return its result."""
        if self._loop is None:
            coro.close()
            raise RuntimeError(f"IOC {self.name} is not running")
        return asyncio.run_coroutine_threadsafe(coro, self._loop).result(timeout)


# =========================================================================================
# A small beamline
# =========================================================================================


@dataclass
class IocHandle:
    """The running IOCs from :func:`start_iocs`, with fault injection and the write log."""

    prefix: str
    env: CaEnvironment
    write_log: WriteLog
    servers: dict[str, IocServer]
    axes: dict[str, SimAxis]
    motor_settings: dict[str, _MotorSettings] = field(default_factory=dict)

    # --- names and live objects ------------------------------------------------------
    def motor_prefix(self, motor: str) -> str:
        return f"{self.prefix}{motor}"

    def motor(self, name: str) -> SimMotorRecord:
        return self.servers["motors"].groups[name]  # type: ignore[return-value]

    @property
    def detector(self) -> SimDetector:
        return self.servers["detector"].groups["det"]  # type: ignore[return-value]

    @property
    def tc(self) -> SimTemperatureController:
        return self.servers["tc"].groups["tc"]  # type: ignore[return-value]

    def _server_for(self, pvname: str) -> IocServer:
        for srv in self.servers.values():
            if pvname in srv.pvdb:
                return srv
        raise KeyError(f"no IOC serves {pvname!r}")

    # --- IOC shell ------------------------------------------------------------------------
    def put(self, pvname: str, value: Any, timeout: float = 5.0) -> None:
        """Write a PV on the IOC itself (``dbpf``): record processing runs, but it's not a CA client write."""
        srv = self._server_for(pvname)
        srv.call(srv.pvdb[pvname].write(value), timeout)

    def get(self, pvname: str) -> Any:
        return self._server_for(pvname).pvdb[pvname].value

    # --- faults -------------------------------------------------------------------------------
    def kill(self, ioc: str = "motors") -> None:
        self.servers[ioc].kill()

    def restart(self, ioc: str = "motors") -> None:
        self.servers[ioc].restart()

    def pause(self, ioc: str = "motors") -> None:
        self.servers[ioc].pause()

    def resume(self, ioc: str = "motors") -> None:
        self.servers[ioc].resume()

    def set_stuck(self, motor: str, stuck: bool = True) -> None:
        """The controller accepts moves but the axis doesn't move, so DMOV never returns to 1 (until STOP)."""
        self.axes[motor].stuck = stuck

    def trip_limit_switch(self, motor: str, side: str = "high", at: float | None = None) -> None:
        """Put the axis's hard travel limit at ``at`` (default: just past where it is), so a move that way hits the switch."""
        ax = self.axes[motor]
        if side == "high":
            ax.hard_high = ax.position + 1e-3 if at is None else at
        elif side == "low":
            ax.hard_low = ax.position - 1e-3 if at is None else at
        else:
            raise ValueError("side must be 'high' or 'low'")

    def stop(self) -> None:
        for srv in self.servers.values():
            srv.kill()

    def __enter__(self) -> IocHandle:
        return self

    def __exit__(self, *exc: object) -> None:
        self.stop()


def start_iocs(
    prefix: str = "LF:",
    motors: tuple[str, ...] | list[str] = ("m1",),
    *,
    detector: bool = True,
    temperature_controller: bool = True,
    velocity: float = 2.0,
    soft_limits: tuple[float, float] = (-10.0, 10.0),
    hard_limits: tuple[float, float] = (-12.0, 12.0),
    egu: str = "mm",
    precision: int = 3,
    start_positions: dict[str, float] | None = None,
    beam: dict[str, float] | None = None,
    detector_motor: str | None = None,
    tc_tau_s: float = 0.5,
    tc_drive_limits: tuple[float, float] = (0.0, 150.0),
    tick_s: float = 0.02,
    timeout: float = 5.0,
) -> IocHandle:
    """Start a motor IOC (one motor record per name), a detector IOC, and a temperature-controller IOC.

    Each IOC is its own caproto server on its own loopback port (see
    :func:`configure_ca_environment`, called here), in a background thread, so one can be
    killed or hung while the others keep running. PV names: ``{prefix}{motor}.VAL`` etc.,
    ``{prefix}det:counts``/``gain``, ``{prefix}tc:SP``/``RBV``. ``beam`` sets the detector's
    Gaussian (``center``, ``sigma``, ``peak``, ``background``, ``noise``) along
    ``detector_motor`` (default: the first motor).
    """
    env = configure_ca_environment()
    log = WriteLog()
    starts = dict(start_positions or {})
    axes = {m: SimAxis(position=float(starts.get(m, 0.0)), hard_low=hard_limits[0], hard_high=hard_limits[1]) for m in motors}
    settings = {
        m: _MotorSettings(hlm=soft_limits[1], llm=soft_limits[0], velo=velocity, accl=0.2, egu=egu, desc=f"Labframe sim motor {m}", prec=precision) for m in motors
    }
    handle = IocHandle(prefix=prefix, env=env, write_log=log, servers={}, axes=axes, motor_settings=settings)

    def build_motors() -> dict[str, PVGroup]:
        return {m: SimMotorRecord(prefix=f"{prefix}{m}", axis=axes[m], settings=settings[m], write_log=log, tick_s=tick_s) for m in motors}

    det_axis = axes[detector_motor or motors[0]] if motors else SimAxis()
    beam_kw = {"center": 0.0, "sigma": 1.0, "peak": 1000.0, "background": 2.0, "noise": 0.0, **(beam or {})}
    det_gain = {"value": 1.0}

    def build_detector() -> dict[str, PVGroup]:
        det = SimDetector(prefix=f"{prefix}det:", position=lambda: det_axis.position, write_log=log, **beam_kw)
        det.gain._data["value"] = det_gain["value"]
        return {"det": det}

    tc_state = {"temperature": 25.0}

    def build_tc() -> dict[str, PVGroup]:
        return {"tc": SimTemperatureController(prefix=f"{prefix}tc:", write_log=log, tau_s=tc_tau_s, drive_limits=tc_drive_limits, start=tc_state["temperature"])}

    try:
        if motors:
            handle.servers["motors"] = IocServer("motors", env.ports["motors"], build_motors).start(timeout)
        if detector:
            handle.servers["detector"] = IocServer("detector", env.ports["detector"], build_detector).start(timeout)
        if temperature_controller:
            handle.servers["tc"] = IocServer("tc", env.ports["tc"], build_tc).start(timeout)
    except Exception:
        handle.stop()
        raise
    return handle
