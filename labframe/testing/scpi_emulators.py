"""Protocol-level emulators of real bench instruments, written from their programming manuals.

Where :mod:`labframe.testing.fake_scpi` is a generic stand-in, these follow each
instrument's own command tree, reply formats, error queue, limits, and quirks, so the
profiles in ``labframe/profiles`` and the whole ``labframe connect`` / Bench path can be
checked against something that answers the way the real instrument does:

=========================  ======================  ==============================================
Emulator                   ``profile_id``          Modelled from
=========================  ======================  ==============================================
:class:`Keithley2400`      ``keithley-2400``       2400 Series SourceMeter User's Manual
                                                   (2400S-900-01): Sec. 18 SCPI command
                                                   reference, Appendix B error messages
:class:`SiglentSPD3303X`   ``siglent-spd3303``     SPD3303X/X-E Programming Guide
:class:`RigolDP832`        ``rigol-dp800``         DP800 Series Programming Guide
:class:`Keysight34461A`    ``keysight-344xx``      Truevolt 34460A/61A/65A/70A Operating and
                                                   Service Guide, SCPI reference
=========================  ======================  ==============================================

Each emulator is a ``line -> reply | None`` handler with a log of every command it
received (and whether it was a query), so tests can prove what reached the instrument.
:class:`EmulatorServer` serves one over TCP, or over a pseudo-terminal for the ones with
an RS-232 port (2400, DP832), using :class:`~labframe.testing.fake_scpi.FakeScpiServer`
(so its cable-pull, delay, and partial-reply faults apply too)::

    psu = SiglentSPD3303X(load_ohm=10.0)
    with EmulatorServer(psu) as srv:
        resource = srv.serve_tcp_resource()        # "tcp://127.0.0.1:<port>"
        labframe.hardware.connect(resource, "psu.yaml")

What they do not model: firmware bugs, real timing (beyond the Siglent pacing quirk and a
nominal DMM integration time), noise, thermal drift, front-panel state, GPIB/USB-TMC
framing (only line-terminated text), and most of each command tree beyond what bench
automation uses. Details that the manuals leave open are marked "assumption" below and in
docs/realistic-testing.md.
"""

from __future__ import annotations

import math
import os
import re
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass

from labframe.testing.fake_scpi import FakeScpiServer

__all__ = [
    "EmulatorServer",
    "Keithley2400",
    "Keysight34461A",
    "PsuChannel",
    "Received",
    "RigolDP832",
    "ScpiEmulator",
    "ScpiError",
    "SiglentSPD3303X",
    "EMULATORS",
]

# SCPI-99 standard error codes (Vol. 2, ch. 21), shared by all four instruments' error lists.
SCPI_ERRORS = {
    -100: "Command error",
    -101: "Invalid character",
    -102: "Syntax error",
    -104: "Data type error",
    -108: "Parameter not allowed",
    -109: "Missing parameter",
    -113: "Undefined header",
    -114: "Header suffix out of range",
    -120: "Numeric data error",
    -141: "Invalid character data",
    -200: "Execution error",
    -221: "Settings conflict",
    -222: "Data out of range",
    -224: "Illegal parameter value",
    -230: "Data corrupt or stale",
    -350: "Queue overflow",
    -410: "Query INTERRUPTED",
    -420: "Query UNTERMINATED",
}


class ScpiError(Exception):
    def __init__(self, code: int, message: str | None = None):
        super().__init__(f"{code}: {message or SCPI_ERRORS.get(code, 'Error')}")
        self.code = code
        self.message = message


@dataclass
class Received:
    """One line the instrument received."""

    t: float
    line: str
    query: bool
    dropped: bool = False


# --- SCPI header patterns ----------------------------------------------------------------------


def _pattern_regex(pattern: str) -> re.Pattern[str]:
    """Compile a manual-style header pattern (``[:SOURce[<n>]]:VOLTage[:LEVel]``) to a regex.

    Upper-case letters are the short form; the lower-case rest is optional as a whole (SCPI
    accepts the short or the long form, nothing in between). ``[...]`` is an optional node,
    ``<n>`` a numeric suffix captured as ``n``. Matching is case-insensitive; a leading ``:``
    is ignored; a trailing ``?`` (query) is matched separately. Write optional leading nodes as
    ``[SENSe:]VOLTage``.
    """
    pattern = pattern.lstrip(":")  # headers are matched without their leading colon
    out = []
    i = 0
    while i < len(pattern):
        c = pattern[i]
        if c == "[":
            out.append("(?:")
        elif c == "]":
            out.append(")?")
        elif c == "<":
            j = pattern.index(">", i)
            out.append(f"(?P<{pattern[i + 1 : j]}>\\d+)")
            i = j
        elif c in ":*":
            out.append(re.escape(c))
        elif c.isalpha():
            j = i
            while j < len(pattern) and pattern[j].isupper():
                j += 1
            k = j
            while k < len(pattern) and pattern[k].islower():
                k += 1
            short, rest = pattern[i:j], pattern[j:k]
            out.append(short + (f"(?:{rest.upper()})?" if rest else ""))
            i = k - 1
        else:
            out.append(re.escape(c))
        i += 1
    return re.compile(f"^{''.join(out)}(?P<q>\\?)?$", re.IGNORECASE)


def _split_compound(line: str) -> list[str]:
    """Split ``a;b`` at semicolons outside quotes."""
    parts, cur, quote = [], [], None
    for ch in line:
        if quote:
            cur.append(ch)
            if ch == quote:
                quote = None
        elif ch in "\"'":
            quote = ch
            cur.append(ch)
        elif ch == ";":
            parts.append("".join(cur).strip())
            cur = []
        else:
            cur.append(ch)
    parts.append("".join(cur).strip())
    return [p for p in parts if p]


_NUM = re.compile(r"^\s*([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)\s*([a-zA-Z]*)\s*$")
_UNIT_SCALE = {"": 1.0, "V": 1.0, "A": 1.0, "MV": 1e-3, "MA": 1e-3, "UV": 1e-6, "UA": 1e-6, "KV": 1e3, "OHM": 1.0, "S": 1.0, "MS": 1e-3}


def parse_numeric(arg: str, *, minimum: float | None = None, maximum: float | None = None, default: float | None = None) -> float:
    """An SCPI <numeric_value>: NRf with an optional unit suffix, or MIN/MAX/DEF."""
    a = arg.strip().strip('"').upper()
    if not a:
        raise ScpiError(-109)
    if a in ("MIN", "MINIMUM") and minimum is not None:
        return minimum
    if a in ("MAX", "MAXIMUM") and maximum is not None:
        return maximum
    if a in ("DEF", "DEFAULT") and default is not None:
        return default
    m = _NUM.match(a)
    if not m:
        raise ScpiError(-104)
    unit = m.group(2).upper()
    if unit not in _UNIT_SCALE:
        raise ScpiError(-104)
    return float(m.group(1)) * _UNIT_SCALE[unit]


def parse_bool(arg: str) -> int:
    a = arg.strip().upper()
    if a in ("1", "ON"):
        return 1
    if a in ("0", "OFF"):
        return 0
    raise ScpiError(-224 if a else -109)


# --- the emulator base ----------------------------------------------------------------------------


Handler = Callable[[str, bool, "re.Match[str]"], "str | None"]


class ScpiEmulator:
    """An SCPI instrument's command parser, error queue, and receive log. Subclasses add commands and state."""

    profile_id = ""
    idn = ""
    queue_size = 10
    no_error = '0,"No error"'
    error_format = '{code},"{message}"'
    error_messages: dict[int, str] = {}
    min_gap_s = 0.0  # commands arriving closer together than this are lost (a device that needs pacing)
    serial: bool = False  # has an RS-232 port
    serial_terminator = "\n"
    serial_baud: int | None = None

    def __init__(self) -> None:
        self.log: list[Received] = []
        self.errors: list[tuple[int, str]] = []
        self._commands: list[tuple[re.Pattern[str], Handler, bool, bool]] = []
        self._lock = threading.RLock()
        self._last_rx: float | None = None
        self.t0 = time.monotonic()
        self.command("*IDN", lambda a, q, m: self.idn, write=False)
        self.command("*RST", lambda a, q, m: self.reset(), query=False)
        self.command("*CLS", lambda a, q, m: self.errors.clear(), query=False)
        self.command("*OPC", lambda a, q, m: "1" if q else None)
        self.command("*WAI", lambda a, q, m: None, query=False)
        self.command("*ESR", lambda a, q, m: "0", write=False)
        self.command("*STB", lambda a, q, m: "0", write=False)
        self.command("*TST", lambda a, q, m: "0", write=False)
        self.command("SYSTem:ERRor[:NEXT]", self._syst_err, write=False)
        self.reset()

    # --- registration ------------------------------------------------------------------------
    def command(self, pattern: str, handler: Handler, *, query: bool = True, write: bool = True) -> None:
        self._commands.append((_pattern_regex(pattern), handler, query, write))

    # --- state -------------------------------------------------------------------------------------
    def reset(self) -> None:
        """*RST: the instrument's documented reset state (subclasses extend)."""

    def push_error(self, code: int, message: str | None = None) -> None:
        msg = message or self.error_messages.get(code) or SCPI_ERRORS.get(code, "Error")
        if len(self.errors) >= self.queue_size:
            self.errors[-1] = (-350, self.error_messages.get(-350, SCPI_ERRORS[-350]))
            return
        self.errors.append((code, msg))

    def format_error(self, code: int, message: str) -> str:
        return self.error_format.format(code=f"{code:+d}" if code > 0 else code, message=message)

    def _syst_err(self, args: str, query: bool, m: re.Match[str]) -> str:
        if not self.errors:
            return self.no_error
        code, msg = self.errors.pop(0)
        return self.format_error(code, msg)

    # --- the log -----------------------------------------------------------------------------------
    @property
    def queries(self) -> list[str]:
        return [r.line for r in self.log if r.query and not r.dropped]

    @property
    def writes(self) -> list[str]:
        """Lines with no query in them (settings changes, configuration, resets) that the instrument acted on."""
        return [r.line for r in self.log if not r.query and not r.dropped]

    @property
    def dropped(self) -> list[str]:
        return [r.line for r in self.log if r.dropped]

    def clear_log(self) -> None:
        with self._lock:
            self.log.clear()

    # --- parsing --------------------------------------------------------------------------------
    def handle(self, line: str) -> str | None:
        """Process one received line (possibly several ``;``-separated commands); return the reply, if any."""
        with self._lock:
            now = time.monotonic()
            line = line.strip()
            if not line:
                return None
            is_query = any(_header(c).endswith("?") for c in _split_compound(line))
            if self.min_gap_s and self._last_rx is not None and now - self._last_rx < self.min_gap_s:
                self.log.append(Received(time.time(), line, is_query, dropped=True))
                return None
            self._last_rx = now
            self.log.append(Received(time.time(), line, is_query))
            replies: list[str] = []
            path = ""
            for cmd in _split_compound(line):
                header = _header(cmd)
                args = cmd[len(header) :].strip()
                if not header.startswith((":", "*")):
                    header = path + header  # SCPI: a compound command continues at the previous node
                header = header.lstrip(":")
                try:
                    reply = self._dispatch(header, args)
                except ScpiError as exc:
                    self.push_error(exc.code, exc.message)
                    continue
                finally:
                    if not header.startswith("*"):
                        base = header.rstrip("?")
                        path = base[: base.rfind(":") + 1]
                if reply is not None:
                    replies.append(reply)
            return ";".join(replies) if replies else None

    def _dispatch(self, header: str, args: str) -> str | None:
        for rx, handler, allow_query, allow_write in self._commands:
            m = rx.match(header)
            if m is None:
                continue
            query = m.group("q") is not None
            if query and not allow_query:
                raise ScpiError(-113)  # a command with no query form
            if not query and not allow_write:
                raise ScpiError(-113)  # a query-only header sent as a command
            return handler(args, query, m)
        raise ScpiError(-113)


def _header(cmd: str) -> str:
    return cmd.split(None, 1)[0] if cmd.split() else ""


def _sci(v: float, digits: int = 6) -> str:
    return f"{v:+.{digits}E}"


# --- power supply output model -------------------------------------------------------------------------


@dataclass
class PsuChannel:
    """One output of a CV/CC bench supply, into a resistive load."""

    name: str
    vmax: float
    imax: float
    rating: str = ""
    vset: float = 0.0
    iset: float = 0.0
    output: int = 0
    load_ohm: float = math.inf

    def operating_point(self) -> tuple[float, float, str]:
        """(V, I, mode) at the terminals: constant voltage until the load would draw more than the limit, then constant current."""
        if not self.output:
            return 0.0, 0.0, "CV"
        r = self.load_ohm
        if r == math.inf:  # open circuit
            return self.vset, 0.0, "CV"
        if r <= 0:  # short: CC at the limit, 0 V
            return 0.0, self.iset, "CC"
        i = self.vset / r
        if i <= self.iset:
            return self.vset, i, "CV"
        return self.iset * r, self.iset, "CC"


def _apply_range(emu: ScpiEmulator, value: float, lo: float, hi: float, mode: str, current: float) -> float:
    """What a supply does with a setpoint outside its settable range: refuse (-222), clamp, or ignore."""
    if lo <= value <= hi:
        return value
    if mode == "clamp":
        return min(max(value, lo), hi)
    if mode == "ignore":
        return current
    raise ScpiError(-222)


# =========================================================================================
# Siglent SPD3303X / X-E
# =========================================================================================


class SiglentSPD3303X(ScpiEmulator):
    """Siglent SPD3303X(-E) triple-output supply (CH1/CH2 programmable, 0-32 V / 0-3.2 A), LAN or USB-TMC.

    Command set from the SPD3303X/X-E Programming Guide: ``*IDN?``, ``INSTrument {CH1|CH2}``,
    ``[{CH1|CH2}:]VOLTage <v>`` / ``?``, ``[{CH1|CH2}:]CURRent <a>`` / ``?``,
    ``MEASure:{VOLTage|CURRent|POWEr}? [CH1|CH2]``, ``OUTPut {CH1|CH2|CH3},{ON|OFF}``,
    ``OUTPut:TRACK {0|1|2}``, ``SYSTem:STATus?`` (hex: bit 0/1 = CH1/CH2 CC mode, bit 4/5 =
    CH1/CH2 output on), ``SYSTem:ERRor?``, ``SYSTem:VERSion?``. Setpoint queries answer with
    three decimals ("1.000"), as the front panel resolution (1 mV / 1 mA).

    Quirk: the SPD3303X loses commands that arrive too soon after the previous one (users and
    Siglent's own examples insert a delay between commands). Modelled as: a line arriving
    less than ``min_gap_s`` (20 ms) after the previous accepted one is dropped: a write does
    nothing, a query gets no reply. The profile's ``min_interval_s`` (50 ms) avoids it.

    Assumptions (not specified in the guide): an out-of-range setpoint is ignored (the
    previous value stays, nothing in the error queue) by default (``out_of_range="ignore"``;
    ``"clamp"`` and ``"error"`` are available); ``SYSTem:ERRor?`` uses the standard SCPI form.
    """

    profile_id = "siglent-spd3303"
    idn = "Siglent Technologies,SPD3303X,SPD3XIDD4R0001,1.01.01.02.05,V3.0"
    min_gap_s = 0.020

    def __init__(self, load_ohm: float = math.inf, out_of_range: str = "ignore", min_gap_s: float | None = None, loads: dict[int, float] | None = None):
        self.out_of_range = out_of_range
        self._loads = {1: load_ohm, 2: math.inf, **(loads or {})}
        if min_gap_s is not None:
            self.min_gap_s = min_gap_s
        super().__init__()
        c = self.command
        c("INSTrument[:SELect]", self._inst)
        c("CH<n>:VOLTage", lambda a, q, m: self._level(int(m.group("n")), "v", a, q))
        c("CH<n>:CURRent", lambda a, q, m: self._level(int(m.group("n")), "i", a, q))
        c("VOLTage", lambda a, q, m: self._level(self.selected, "v", a, q))
        c("CURRent", lambda a, q, m: self._level(self.selected, "i", a, q))
        c("MEASure:VOLTage", lambda a, q, m: self._meas(a, 0), write=False)
        c("MEASure:CURRent", lambda a, q, m: self._meas(a, 1), write=False)
        c("MEASure:POWEr", lambda a, q, m: self._meas(a, 2), write=False)
        c("OUTPut:TRACK", self._track, query=False)
        c("OUTPut", self._output, query=False)
        c("SYSTem:STATus", self._status, write=False)
        c("SYSTem:VERSion", lambda a, q, m: "1.01.01.02.05", write=False)

    def reset(self) -> None:
        self.ch = {
            1: PsuChannel("CH1", 32.0, 3.2, load_ohm=self._loads.get(1, math.inf)),
            2: PsuChannel("CH2", 32.0, 3.2, load_ohm=self._loads.get(2, math.inf)),
        }
        self.ch3_on = 0
        self.track = 0
        self.selected = 1

    def output_voltage(self, n: int = 1) -> float:
        return self.ch[n].operating_point()[0]

    def _channel(self, n: int) -> PsuChannel:
        if n not in self.ch:
            raise ScpiError(-114)
        return self.ch[n]

    def _inst(self, args: str, query: bool, m: re.Match[str]) -> str | None:
        if query:
            return f"CH{self.selected}"
        name = args.strip().upper()
        if name not in ("CH1", "CH2"):
            raise ScpiError(-224)
        self.selected = int(name[2])
        return None

    def _level(self, n: int, which: str, args: str, query: bool) -> str | None:
        ch = self._channel(n)
        if query:
            return f"{ch.vset if which == 'v' else ch.iset:.3f}"
        v = parse_numeric(args)
        if which == "v":
            ch.vset = round(_apply_range(self, v, 0.0, ch.vmax, self.out_of_range, ch.vset), 3)
        else:
            ch.iset = round(_apply_range(self, v, 0.0, ch.imax, self.out_of_range, ch.iset), 3)
        return None

    def _meas(self, args: str, idx: int) -> str:
        a = args.strip().upper()
        n = int(a[2]) if a in ("CH1", "CH2") else (self.selected if not a else 0)
        if not n:
            raise ScpiError(-224)
        v, i, _ = self._channel(n).operating_point()
        return f"{(v, i, v * i)[idx]:.3f}"

    def _output(self, args: str, query: bool, m: re.Match[str]) -> None:
        parts = [p.strip().upper() for p in args.split(",")]
        if len(parts) != 2 or parts[0] not in ("CH1", "CH2", "CH3"):
            raise ScpiError(-109 if len(parts) < 2 else -224)
        state = parse_bool(parts[1])
        if parts[0] == "CH3":
            self.ch3_on = state
        else:
            self.ch[int(parts[0][2])].output = state
        return None

    def _track(self, args: str, query: bool, m: re.Match[str]) -> None:
        v = args.strip()
        if v not in ("0", "1", "2"):
            raise ScpiError(-224)
        self.track = int(v)
        return None

    def _status(self, args: str, query: bool, m: re.Match[str]) -> str:
        word = 0
        for n, bit_cc, bit_on in ((1, 0, 4), (2, 1, 5)):
            ch = self.ch[n]
            if ch.output and ch.operating_point()[2] == "CC":
                word |= 1 << bit_cc
            if ch.output:
                word |= 1 << bit_on
        return f"0x{word:04X}"


# =========================================================================================
# Rigol DP832
# =========================================================================================


class RigolDP832(ScpiEmulator):
    """Rigol DP832 triple-output supply (CH1/CH2 0-32 V / 0-3.2 A, CH3 0-5.3 V / 0-3.2 A), LAN, USB-TMC, RS-232.

    From the DP800 Series Programming Guide (ch. 2): ``:SOURce[<n>]:VOLTage[:LEVel][:IMMediate][:AMPLitude]``
    and ``:CURRent...`` (and their queries), ``:MEASure[:VOLTage][:DC]? [CHn]``,
    ``:MEASure:CURRent[:DC]? [CHn]``, ``:MEASure:POWEr[:DC]?``, ``:MEASure:ALL[:DC]?``,
    ``:OUTPut[:STATe] [CHn,]{ON|OFF}`` and ``:OUTPut[:STATe]? [CHn]`` (answers ``ON``/``OFF``),
    ``:APPLy CHn,<volt>[,<curr>]`` and ``:APPLy? [CHn]`` (``CH1:30V/3A,5.000,1.000``),
    ``:INSTrument[:SELect] CHn`` / ``:INSTrument:NSELect n``, ``:SYSTem:ERRor?``. Settable
    ranges per Table 2-1; a value outside them is refused with -222 "Data out of range" and
    the setting is unchanged (``out_of_range`` can make it clamp instead). Setpoint queries
    answer with three decimals, measurements with four.
    """

    profile_id = "rigol-dp800"
    idn = "RIGOL TECHNOLOGIES,DP832,DP8C000000001,00.01.14"
    serial = True
    serial_baud = 9600
    queue_size = 20

    def __init__(self, load_ohm: float = math.inf, out_of_range: str = "error", loads: dict[int, float] | None = None):
        self.out_of_range = out_of_range
        self._loads = {1: load_ohm, **(loads or {})}
        super().__init__()
        c = self.command
        c(":SOURce[<n>]:VOLTage[:LEVel][:IMMediate][:AMPLitude]", lambda a, q, m: self._level(m, "v", a, q))
        c(":SOURce[<n>]:CURRent[:LEVel][:IMMediate][:AMPLitude]", lambda a, q, m: self._level(m, "i", a, q))
        c(":MEASure:ALL[:DC]", lambda a, q, m: self._meas(a, None), write=False)
        c(":MEASure:CURRent[:DC]", lambda a, q, m: self._meas(a, 1), write=False)
        c(":MEASure:POWEr[:DC]", lambda a, q, m: self._meas(a, 2), write=False)
        c(":MEASure[:VOLTage][:DC]", lambda a, q, m: self._meas(a, 0), write=False)
        c(":OUTPut[:STATe]", self._output)
        c(":APPLy", self._apply)
        c(":INSTrument:NSELect", self._nsel)
        c(":INSTrument[:SELect]", self._inst)

    def reset(self) -> None:
        self.ch = {
            1: PsuChannel("CH1", 32.0, 3.2, "30V/3A", iset=3.0, load_ohm=self._loads.get(1, math.inf)),
            2: PsuChannel("CH2", 32.0, 3.2, "30V/3A", iset=3.0, load_ohm=self._loads.get(2, math.inf)),
            3: PsuChannel("CH3", 5.3, 3.2, "5V/3A", iset=3.0, load_ohm=self._loads.get(3, math.inf)),
        }
        self.selected = 1

    def _channel(self, n: int) -> PsuChannel:
        if n not in self.ch:
            raise ScpiError(-114)
        return self.ch[n]

    def _which(self, args: str) -> int:
        a = args.strip().upper()
        if not a:
            return self.selected
        if re.fullmatch(r"CH[123]", a):
            return int(a[2])
        raise ScpiError(-224)

    def _level(self, m: re.Match[str], which: str, args: str, query: bool) -> str | None:
        ch = self._channel(int(m.group("n") or self.selected))
        if query:
            return f"{ch.vset if which == 'v' else ch.iset:.3f}"
        if which == "v":
            ch.vset = round(_apply_range(self, parse_numeric(args, minimum=0.0, maximum=ch.vmax), 0.0, ch.vmax, self.out_of_range, ch.vset), 3)
        else:
            ch.iset = round(_apply_range(self, parse_numeric(args, minimum=0.0, maximum=ch.imax), 0.0, ch.imax, self.out_of_range, ch.iset), 3)
        return None

    def _meas(self, args: str, idx: int | None) -> str:
        v, i, _ = self._channel(self._which(args)).operating_point()
        vals = (v, i, v * i)
        return ",".join(f"{x:.4f}" for x in vals) if idx is None else f"{vals[idx]:.4f}"

    def _output(self, args: str, query: bool, m: re.Match[str]) -> str | None:
        if query:
            return "ON" if self._channel(self._which(args)).output else "OFF"
        parts = [p.strip() for p in args.split(",")]
        if len(parts) == 1:
            self._channel(self.selected).output = parse_bool(parts[0])
        elif len(parts) == 2:
            self._channel(self._which(parts[0])).output = parse_bool(parts[1])
        else:
            raise ScpiError(-108)
        return None

    def _apply(self, args: str, query: bool, m: re.Match[str]) -> str | None:
        if query:
            ch = self._channel(self._which(args))
            return f"{ch.name}:{ch.rating},{ch.vset:.3f},{ch.iset:.3f}"
        parts = [p.strip() for p in args.split(",")]
        if not parts or not parts[0]:
            raise ScpiError(-109)
        ch = self._channel(self._which(parts[0]))
        values = [parse_numeric(p, minimum=0.0, maximum=lim) for p, lim in zip(parts[1:3], (ch.vmax, ch.imax))]
        new_v = _apply_range(self, values[0], 0.0, ch.vmax, self.out_of_range, ch.vset) if values else ch.vset
        new_i = _apply_range(self, values[1], 0.0, ch.imax, self.out_of_range, ch.iset) if len(values) > 1 else ch.iset
        ch.vset, ch.iset = round(new_v, 3), round(new_i, 3)
        return None

    def _inst(self, args: str, query: bool, m: re.Match[str]) -> str | None:
        if query:
            return f"CH{self.selected}"
        self.selected = self._which(args)
        return None

    def _nsel(self, args: str, query: bool, m: re.Match[str]) -> str | None:
        if query:
            return str(self.selected)
        n = int(parse_numeric(args))
        self._channel(n)
        self.selected = n
        return None


# =========================================================================================
# Keithley 2400 SourceMeter
# =========================================================================================

_K2400_ELEMENTS = ("VOLT", "CURR", "RES", "TIME", "STAT")  # Sec. 18, :FORMat:ELEMents: always sent in this order
_K2400_NAN = 9.91e37  # Sec. 18: the value returned for a reading that isn't available (NAN)


class Keithley2400(ScpiEmulator):
    """Keithley 2400 SourceMeter: source V or I into a resistive load, with real compliance. GPIB or RS-232.

    From the 2400 Series SourceMeter User's Manual, Sec. 18 (SCPI command reference):

    * ``:SOURce[1]:FUNCtion[:MODE] {VOLTage|CURRent}``; ``:SOURce[1]:VOLTage[:LEVel][:IMMediate][:AMPLitude]``
      (-210..210 V) and ``:CURRent...`` (-1.05..1.05 A), and queries (``+1.000000E+00``).
      Out of range: -222 "Parameter data out of range" (Appendix B), unchanged.
    * ``:SENSe[1]:FUNCtion[:ON] "CURR[:DC]",...`` (concurrent functions add), ``:SENSe[1]:FUNCtion:OFF``,
      ``:SENSe[1]:CURRent[:DC]:PROTection[:LEVel]`` (current compliance, *RST 105 uA, max 1.05 A) and
      ``:PROTection:TRIPped?``; ``:SENSe[1]:VOLTage[:DC]:PROTection[:LEVel]`` (voltage compliance, *RST 21 V).
    * Compliance (Sec. 6, "Compliance limit"): sourcing V into R, the current is limited to the compliance
      value: the 2400 then holds I = +-compliance and the terminal voltage drops to I*R. The status word
      (``STAT`` element) sets bit 3 (compliance), and ``:SENS:CURR:PROT:TRIP?`` answers 1.
    * ``:OUTPut[1][:STATe] {ON|OFF|1|0}`` and query (``0``/``1``).
    * ``:FORMat:ELEMents[:SENSe[1]] <list>`` of VOLT, CURR, RES, TIME, STAT (*RST: all five). ``:READ?``
      (= ``:INIT`` + ``:FETCh?``) answers the selected elements, comma separated, always in the order
      VOLT, CURR, RES, TIME, STAT, each as ``+d.ddddddE+dd``; an element not being measured (RES with
      the ohms function off) is 9.91e37.
    * ``:READ?``/``:FETCh?``/``:INIT`` with the output off: error +803 "Not permitted with OUTPUT off"
      (Appendix B) and no reply, so the query times out on the host. ``:MEASure?`` switches on auto
      output-off (``:SOUR:CLE:AUTO ON``), which turns the output on for the reading.
    * Error queue of 10 (``:SYSTem:ERRor[:NEXT]?``, ``-113,"Undefined header"``), *RST, *CLS.
    * RS-232: line terminator from the front panel (CR, LF, CRLF, LFCR; ``serial_terminator``, CR by
      default as shipped (assumption from the RS-232 menu defaults)), 9600 baud by default.
    """

    profile_id = "keithley-2400"
    idn = "KEITHLEY INSTRUMENTS INC.,MODEL 2400,4105197,C33   Mar 31 2015 09:32:39/A02  /S/H"
    serial = True
    serial_baud = 9600
    serial_terminator = "\r"
    error_messages = {
        -222: "Parameter data out of range",
        -224: "Illegal parameter value",
        -113: "Undefined header",
        803: "Not permitted with OUTPUT off",
    }

    def __init__(self, load_ohm: float = 1_000.0, serial_terminator: str | None = None, serial_baud: int | None = None):
        self.load_ohm = load_ohm
        if serial_terminator is not None:
            self.serial_terminator = serial_terminator
        if serial_baud is not None:
            self.serial_baud = serial_baud
        super().__init__()
        c = self.command
        c(":SOURce[1]:FUNCtion[:MODE]", self._sour_func)
        c(":SOURce[1]:VOLTage[:LEVel][:IMMediate][:AMPLitude]", lambda a, q, m: self._level("volt_level", a, q, 210.0))
        c(":SOURce[1]:CURRent[:LEVel][:IMMediate][:AMPLitude]", lambda a, q, m: self._level("curr_level", a, q, 1.05))
        c(":SOURce[1]:VOLTage:RANGe:AUTO", lambda a, q, m: self._flag("volt_range_auto", a, q))
        c(":SOURce[1]:VOLTage:RANGe", lambda a, q, m: self._level("volt_range", a, q, 210.0))
        c(":SOURce[1]:CLEar:AUTO", lambda a, q, m: self._flag("auto_output_off", a, q))
        c(":SENSe[1]:FUNCtion:OFF:ALL", self._sense_off_all, query=False)
        c(":SENSe[1]:FUNCtion:OFF", self._sense_off)
        c(":SENSe[1]:FUNCtion[:ON]", self._sense_on)
        c(":SENSe[1]:CURRent[:DC]:PROTection:TRIPped", lambda a, q, m: str(int(bool(self.output) and self._reading()[2] and self.source_func == "VOLT")), write=False)
        c(":SENSe[1]:CURRent[:DC]:PROTection[:LEVel]", lambda a, q, m: self._level("curr_prot", a, q, 1.05, absolute=True))
        c(":SENSe[1]:VOLTage[:DC]:PROTection[:LEVel]", lambda a, q, m: self._level("volt_prot", a, q, 210.0, absolute=True))
        c(":OUTPut[1][:STATe]", lambda a, q, m: self._flag("output", a, q))
        c(":FORMat:ELEMents[:SENSe[1]]", self._form_elem)
        c(":READ", self._read, write=False)
        c(":FETCh", self._read, write=False)
        c(":MEASure[:CURRent[:DC]]", self._measure, write=False)
        c(":INITiate[:IMMediate]", self._init, query=False)
        c(":ABORt", lambda a, q, m: None, query=False)
        c(":SYSTem:BEEPer[:STATe]", lambda a, q, m: "1" if q else None)
        c(":SYSTem:REMote", lambda a, q, m: None, query=False)
        c(":SYSTem:LOCal", lambda a, q, m: None, query=False)

    def reset(self) -> None:
        # *RST defaults (Sec. 18 tables): source V at 0, current compliance 105 uA, output off, all elements.
        self.source_func = "VOLT"
        self.volt_level = 0.0
        self.curr_level = 0.0
        self.volt_range = 21.0
        self.volt_range_auto = 1
        self.curr_prot = 105e-6
        self.volt_prot = 21.0
        self.output = 0
        self.auto_output_off = 0
        self.sense = ["CURR"]
        self.elements = list(_K2400_ELEMENTS)
        self.t0 = time.monotonic()

    # --- settings ---------------------------------------------------------------------------
    def _level(self, attr: str, args: str, query: bool, limit: float, absolute: bool = False) -> str | None:
        if query:
            return _sci(getattr(self, attr))
        v = parse_numeric(args, minimum=-limit if not absolute else 0.0, maximum=limit, default=0.0)
        if abs(v) > limit:
            raise ScpiError(-222)
        setattr(self, attr, abs(v) if absolute else v)
        return None

    def _flag(self, attr: str, args: str, query: bool) -> str | None:
        if query:
            return str(int(getattr(self, attr)))
        setattr(self, attr, parse_bool(args))
        return None

    def _sour_func(self, args: str, query: bool, m: re.Match[str]) -> str | None:
        if query:
            return self.source_func
        a = args.strip().upper()
        if re.fullmatch(r"VOLT(AGE)?", a):
            self.source_func = "VOLT"
        elif re.fullmatch(r"CURR(ENT)?", a):
            self.source_func = "CURR"
        else:
            raise ScpiError(-224)
        return None

    @staticmethod
    def _functions(args: str) -> list[str]:
        out = []
        for item in args.split(","):
            name = item.strip().strip('"').strip("'").upper()
            base = name.split(":")[0]
            for full, short in (("VOLTAGE", "VOLT"), ("CURRENT", "CURR"), ("RESISTANCE", "RES")):
                if base in (full, short):
                    out.append(short)
                    break
            else:
                raise ScpiError(-224)
        return out

    def _sense_on(self, args: str, query: bool, m: re.Match[str]) -> str | None:
        if query:
            return ",".join(f'"{f}:DC"' if f != "RES" else '"RES"' for f in self.sense)
        for f in self._functions(args):
            if f not in self.sense:
                self.sense.append(f)  # concurrent measurements (:SENS:FUNC:CONC ON, the default)
        return None

    def _sense_off(self, args: str, query: bool, m: re.Match[str]) -> str | None:
        if query:
            return ",".join(f'"{f}:DC"' for f in ("VOLT", "CURR") if f not in self.sense)
        for f in self._functions(args):
            if f in self.sense:
                self.sense.remove(f)
        return None

    def _sense_off_all(self, args: str, query: bool, m: re.Match[str]) -> None:
        self.sense = []
        return None

    def _form_elem(self, args: str, query: bool, m: re.Match[str]) -> str | None:
        if query:
            return ",".join(self.elements)
        chosen = set()
        for item in args.split(","):
            name = item.strip().upper()
            for full in ("VOLTAGE", "CURRENT", "RESISTANCE", "TIME", "STATUS"):
                short = {"VOLTAGE": "VOLT", "CURRENT": "CURR", "RESISTANCE": "RES", "TIME": "TIME", "STATUS": "STAT"}[full]
                if name in (full, short):
                    chosen.add(short)
                    break
            else:
                raise ScpiError(-224 if name else -109)
        self.elements = [e for e in _K2400_ELEMENTS if e in chosen]  # the listed order doesn't matter
        return None

    # --- measuring ------------------------------------------------------------------------------
    def _reading(self) -> tuple[float, float, bool]:
        """(terminal V, current, in compliance) with the output on, into ``load_ohm``."""
        r = self.load_ohm
        if self.source_func == "VOLT":
            v = self.volt_level
            i = v / r if r > 0 else math.copysign(math.inf, v or 1.0)
            if abs(i) > self.curr_prot:
                i = math.copysign(self.curr_prot, v or 1.0)
                return i * r, i, True
            return v, i, False
        i = self.curr_level
        v = i * r
        if abs(v) > self.volt_prot:
            v = math.copysign(self.volt_prot, i or 1.0)
            return v, v / r if r > 0 else 0.0, True
        return v, i, False

    def _format_reading(self, v: float, i: float, compliance: bool) -> str:
        values = {
            "VOLT": v,
            "CURR": i,
            "RES": (v / i if i else _K2400_NAN) if "RES" in self.sense else _K2400_NAN,
            "TIME": time.monotonic() - self.t0,
            "STAT": float((1 << 3) if compliance else 0),
        }
        return ",".join(_sci(values[e]) for e in self.elements)

    def _read(self, args: str, query: bool, m: re.Match[str]) -> str:
        if not self.output:
            raise ScpiError(803)  # Appendix B: +803 "Not permitted with OUTPUT off"; nothing is sent back
        return self._format_reading(*self._reading())

    def _init(self, args: str, query: bool, m: re.Match[str]) -> None:
        if not self.output:
            raise ScpiError(803)
        return None

    def _measure(self, args: str, query: bool, m: re.Match[str]) -> str:
        self.auto_output_off = 1  # :MEASure? does :CONFigure, which enables auto output-off
        return self._format_reading(*self._reading())


# =========================================================================================
# Keysight 34461A
# =========================================================================================

_DMM_RANGES = (0.1, 1.0, 10.0, 100.0, 1000.0)
_DMM_OVERLOAD = 9.9e37


class Keysight34461A(ScpiEmulator):
    """Keysight 34461A 6.5-digit DMM, DC volts. LAN or USB.

    From the Truevolt Operating and Service Guide SCPI reference: ``MEASure:VOLTage[:DC]? [{<range>|AUTO|MIN|MAX|DEF}
    [,{<resolution>|MIN|MAX|DEF}]]``, ``CONFigure[:VOLTage[:DC]] ...`` and ``CONFigure?``
    (``"VOLT +1.000000E+01,+3.000000E-06"``), ``READ?`` (= INIT + FETCh?), ``INITiate``,
    ``FETCh?``, ``[SENSe:]VOLTage[:DC]:RANGe[:AUTO]`` and ``:NPLC``, ``SYSTem:ERRor?``
    (``+0,"No error"``). Ranges 100 mV to 1000 V; on a fixed range a reading beyond 120 % of
    it is the overload value +9.9E+37. ``FETCh?`` before any reading: -230 "Data stale" and
    no reply. Readings take ``integration_s`` (a nominal 10 PLC at 50 Hz = 0.2 s, scaled
    down by default to keep tests fast). The input is a callable (e.g. a supply's output).
    """

    profile_id = "keysight-344xx"
    idn = "Keysight Technologies,34461A,MY57200001,A.03.01-03.15-03.01-00.52-02-01"
    no_error = '+0,"No error"'
    queue_size = 20
    error_messages = {-230: "Data stale"}

    def __init__(self, source: Callable[[], float] | float = 0.0, integration_s: float = 0.01):
        self.source = source if callable(source) else (lambda v=float(source): v)
        self.integration_s = integration_s
        super().__init__()
        c = self.command
        c("MEASure:VOLTage[:DC]", self._measure, write=False)
        c("CONFigure[:VOLTage[:DC]]", self._configure)
        c("READ", self._read, write=False)
        c("INITiate[:IMMediate]", self._initiate, query=False)
        c("FETCh", self._fetch, write=False)
        c("[SENSe:]VOLTage[:DC]:RANGe:AUTO", self._range_auto)
        c("[SENSe:]VOLTage[:DC]:RANGe", self._range)
        c("[SENSe:]VOLTage[:DC]:NPLC", self._nplc)

    def reset(self) -> None:
        self.range: float | None = None  # None = autorange
        self.resolution = 3e-6
        self.nplc = 10.0
        self.last: float | None = None

    def _sample(self) -> float:
        time.sleep(self.integration_s)
        v = float(self.source())
        rng = self.range
        if rng is not None and abs(v) > 1.2 * rng:
            return _DMM_OVERLOAD
        return v

    def _parse_range(self, arg: str) -> float | None:
        a = arg.strip().upper()
        if a in ("", "AUTO", "DEF", "DEFAULT"):
            return None
        v = parse_numeric(a, minimum=_DMM_RANGES[0], maximum=_DMM_RANGES[-1])
        for r in _DMM_RANGES:
            if abs(v) <= r * 1.2:
                return r
        raise ScpiError(-222)

    def _set_config(self, args: str) -> None:
        parts = [p for p in args.split(",")] if args.strip() else []
        self.range = self._parse_range(parts[0]) if parts else None
        if len(parts) > 1 and parts[1].strip().upper() not in ("DEF", "DEFAULT", "MIN", "MAX"):
            self.resolution = parse_numeric(parts[1])

    def _measure(self, args: str, query: bool, m: re.Match[str]) -> str:
        self._set_config(args)
        self.last = self._sample()
        return _sci(self.last, 8)

    def _configure(self, args: str, query: bool, m: re.Match[str]) -> str | None:
        if query:
            return f'"VOLT {_sci(self.range or 10.0)},{_sci(self.resolution)}"'
        self._set_config(args)
        return None

    def _read(self, args: str, query: bool, m: re.Match[str]) -> str:
        self.last = self._sample()
        return _sci(self.last, 8)

    def _initiate(self, args: str, query: bool, m: re.Match[str]) -> None:
        self.last = self._sample()
        return None

    def _fetch(self, args: str, query: bool, m: re.Match[str]) -> str:
        if self.last is None:
            raise ScpiError(-230)
        return _sci(self.last, 8)

    def _range(self, args: str, query: bool, m: re.Match[str]) -> str | None:
        if query:
            return _sci(self.range or 10.0)
        self.range = self._parse_range(args) if args.strip().upper() not in ("AUTO",) else None
        return None

    def _range_auto(self, args: str, query: bool, m: re.Match[str]) -> str | None:
        if query:
            return "1" if self.range is None else "0"
        if parse_bool(args):
            self.range = None
        else:
            self.range = self.range or 10.0
        return None

    def _nplc(self, args: str, query: bool, m: re.Match[str]) -> str | None:
        if query:
            return _sci(self.nplc)
        v = parse_numeric(args, minimum=0.02, maximum=100.0, default=10.0)
        if v not in (0.02, 0.06, 0.2, 1.0, 10.0, 100.0):
            raise ScpiError(-222)
        self.nplc = v
        return None


EMULATORS: dict[str, type[ScpiEmulator]] = {
    cls.profile_id: cls for cls in (Keithley2400, SiglentSPD3303X, RigolDP832, Keysight34461A)
}


# =========================================================================================
# Serving an emulator over TCP or a pseudo-terminal
# =========================================================================================


class EmulatorServer(FakeScpiServer):
    """Serve an emulator over TCP (LAN instruments, or a GPIB/serial-to-LAN gateway) or a pty (RS-232).

    Built on :class:`FakeScpiServer` (its fault injection applies). Over a pty it also behaves
    like an RS-232 port: lines end with the instrument's configured terminator (the 2400's
    CR by default), and if the host opened the port at a different baud rate than the
    instrument's, the instrument hears garbage and stays silent.
    """

    def __init__(self, emulator: ScpiEmulator):
        super().__init__(handler=emulator.handle)
        self.emulator = emulator
        self._term = "\n"

    def serve_tcp_resource(self) -> str:
        return f"tcp://127.0.0.1:{self.serve_tcp()}"

    def serve_pty(self) -> str:
        if not self.emulator.serial:
            raise ValueError(f"{type(self.emulator).__name__} has no RS-232 port")
        self._term = self.emulator.serial_terminator
        return super().serve_pty()

    def _reply(self, line: str) -> bytes | None:
        out = super()._reply(line)
        if out is not None and self._term != "\n" and out.endswith(b"\n"):
            out = out[:-1] + self._term.encode()
        return out

    def _baud_matches(self) -> bool:
        want = self.emulator.serial_baud
        slave = getattr(self, "_slave", None)
        if want is None or slave is None:
            return True
        try:
            import termios

            speed = getattr(termios, f"B{want}", None)
            attrs = termios.tcgetattr(slave)
        except Exception:
            return True
        return speed is None or attrs[5] == speed  # ospeed the host set on the port

    def _pty_loop(self) -> None:
        import select

        term = self.emulator.serial_terminator.encode()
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
            if not self._baud_matches():
                buf = b""  # framing errors at the wrong baud rate: the instrument hears noise
                continue
            buf += chunk
            while term in buf:
                raw, _, buf = buf.partition(term)
                if self.refuse_connections:
                    continue
                try:
                    out = self._reply(raw.decode(errors="replace").strip())
                except ConnectionAbortedError:
                    self.refuse_connections = True
                    continue
                if out is not None and self._master is not None:
                    self._send(lambda d: os.write(self._master, d), out)  # type: ignore[arg-type]
