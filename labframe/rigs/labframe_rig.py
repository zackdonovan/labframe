"""Labframe rig firmware: the protocol logic, shared by the real board and its virtual twin.

This file runs unchanged on MicroPython (Raspberry Pi Pico / Pico W / Pico 2) and on
CPython (Labframe's virtual rig and the tests). It only uses what both have: no
typing, dataclasses, or ``__future__`` imports, and only simple f-strings.

The canonical copy is ``labframe/rigs/labframe_rig.py``; ``firmware/pico/labframe_rig.py``
is a byte-identical copy for flashing (a test enforces this). Edit one, copy it over.

``Rig(hw, clock)`` speaks a small SCPI dialect, one command per line:

    *IDN?                 LABFRAME,PICO-RIG,<unique id hex>,<version>
    *RST                  PWM 0, watchdog 5 s, clear the error queue
    *CLS                  clear the error queue
    MEAS:TEMP?            heater temperature (TMP36 on ADC0), deg C, 2 decimals
    MEAS:TEMP:INT?        on-chip temperature sensor, deg C, 2 decimals
    MEAS:VOLT? <n>        ADC n (0..2) in volts, 3 decimals (n defaults to 0)
    SOUR:PWM <duty>       heater duty 0..1, clamped to SOUR:PWM:LIM
    SOUR:PWM?             duty, 4 decimals
    SOUR:PWM:LIM <duty>   firmware duty cap 0..1 (default 0.6); SOUR:PWM:LIM? 4 decimals
    SYST:WDOG <s>         host watchdog 1..60 s (default 5); SYST:WDOG? 1 decimal
    TEMP:LIM <C>          over-temperature cutoff 0..100 C (default 60); TEMP:LIM? 2 decimals
    SYST:ERR?             oldest error: <code>,"<message>" or 0,"No error"

Writes never reply; problems go to the error queue (max 10 entries). A query that
fails (bad header or parameter) also sends no reply, as in standard SCPI.
Headers are case-insensitive and long forms (MEASure:TEMPerature?, SOURce, SYSTem,
VOLTage, LIMit, WATChdog, ERRor[:NEXT]) are accepted.

Safety, independent of any host: duty is capped; if no command arrives for the
watchdog period while PWM > 0, PWM goes to 0 (-300); if the heater exceeds TEMP:LIM
(or the sensor reads implausibly, -302) PWM is forced to 0 (-301) and stays 0 until
the temperature is 5 C below the limit and a new SOUR:PWM arrives.
"""

VERSION = "0.1.0"

DEFAULT_PWM_LIMIT = 0.6
DEFAULT_WATCHDOG_S = 5.0
DEFAULT_TEMP_LIMIT_C = 60.0
REARM_MARGIN_C = 5.0
WATCHDOG_RANGE_S = (1.0, 60.0)
TEMP_LIMIT_RANGE_C = (0.0, 100.0)
# A TMP36 reads -40..125 C (0.1..1.75 V). Far outside that, the sensor is unplugged or shorted.
SENSOR_VALID_C = (-45.0, 150.0)
ERROR_QUEUE_MAX = 10
MAX_LINE = 128
TEMP_SAMPLES = 8
ADC_CHANNELS = 3

NO_ERROR = (0, "No error")
E_UNDEFINED_HEADER = (-113, "Undefined header")
E_DATA_OUT_OF_RANGE = (-222, "Data out of range")
E_TOO_MUCH_DATA = (-223, "Too much data")
E_ILLEGAL_PARAMETER = (-224, "Illegal parameter value")
E_WATCHDOG = (-300, "Watchdog: no host contact")
E_OVER_TEMPERATURE = (-301, "Over temperature")
E_SENSOR_FAULT = (-302, "Sensor fault")
E_QUEUE_OVERFLOW = (-350, "Queue overflow")

_LONG_FORMS = {
    "MEASURE": "MEAS",
    "TEMPERATURE": "TEMP",
    "INTERNAL": "INT",
    "VOLTAGE": "VOLT",
    "SOURCE": "SOUR",
    "LIMIT": "LIM",
    "SYSTEM": "SYST",
    "WATCHDOG": "WDOG",
    "WATC": "WDOG",
    "ERROR": "ERR",
}


def _finite(x):
    return (x - x) == 0  # False for nan and +/-inf


class Rig:
    """The rig's protocol and safety logic, independent of the board it runs on.

    ``hw`` provides ``read_adc_volts(ch)``, ``read_internal_temp()``, ``set_pwm(duty)``
    and ``unique_id()``; ``clock()`` returns monotonic seconds.
    """

    def __init__(self, hw, clock, model="PICO-RIG", version=VERSION):
        self.hw = hw
        self.clock = clock
        self.model = model
        self.version = version
        self.pwm = 0.0
        self.pwm_limit = DEFAULT_PWM_LIMIT
        self.watchdog_s = DEFAULT_WATCHDOG_S
        self.temp_limit = DEFAULT_TEMP_LIMIT_C
        self.errors = []
        self.trip = 0  # 0, or the code (-301/-302) that latched PWM off
        self.last_contact = clock()
        self._buf = ""
        self._discarding = False
        hw.set_pwm(0.0)

    # --- error queue ------------------------------------------------------------
    def push_error(self, err):
        if len(self.errors) < ERROR_QUEUE_MAX:
            self.errors.append(err)
        else:
            self.errors[-1] = E_QUEUE_OVERFLOW

    def pop_error(self):
        if self.errors:
            return self.errors.pop(0)
        return NO_ERROR

    # --- measurements -----------------------------------------------------------
    def temperature(self):
        """Heater temperature from the TMP36 on ADC0: T = (V - 0.5) * 100."""
        total = 0.0
        for _ in range(TEMP_SAMPLES):
            total += self.hw.read_adc_volts(0)
        return (total / TEMP_SAMPLES - 0.5) * 100.0

    # --- line input -------------------------------------------------------------
    def feed(self, text):
        """Accept raw characters from the host; return the replies for every complete line."""
        replies = []
        self._buf += text
        while True:
            i = self._buf.find("\n")
            if i < 0:
                break
            line = self._buf[:i]
            self._buf = self._buf[i + 1 :]
            if self._discarding:
                self._discarding = False
                continue
            reply = self.handle(line)
            if reply is not None:
                replies.append(reply)
        if len(self._buf) > MAX_LINE:
            self._buf = ""
            if not self._discarding:
                self._discarding = True
                self.push_error(E_TOO_MUCH_DATA)
        return replies

    def handle(self, line):
        """Run one command line; return the reply (without newline) or None."""
        line = line.strip()
        if not line:
            return None
        self.last_contact = self.clock()
        parts = line.split(None, 1)
        header = _normalize(parts[0])
        arg = parts[1].strip() if len(parts) > 1 else ""

        if header == "*IDN?":
            return f"LABFRAME,{self.model},{self.hw.unique_id()},{self.version}"
        if header == "*RST":
            self._apply_pwm(0.0)
            self.watchdog_s = DEFAULT_WATCHDOG_S
            self.errors = []
            return None
        if header == "*CLS":
            self.errors = []
            return None
        if header == "*OPC?":
            return "1"
        if header == "MEAS:TEMP?":
            return f"{self.temperature():.2f}"
        if header == "MEAS:TEMP:INT?":
            return f"{self.hw.read_internal_temp():.2f}"
        if header == "MEAS:VOLT?":
            ch = 0
            if arg:
                try:
                    ch = int(arg)
                except ValueError:
                    ch = -1
            if not 0 <= ch < ADC_CHANNELS:
                self.push_error(E_ILLEGAL_PARAMETER)
                return None
            return f"{self.hw.read_adc_volts(ch):.3f}"
        if header == "SOUR:PWM":
            self._set_pwm(arg)
            return None
        if header == "SOUR:PWM?":
            return f"{self.pwm:.4f}"
        if header == "SOUR:PWM:LIM":
            v = self._number(arg)
            if v is not None:
                if 0.0 <= v <= 1.0:
                    self.pwm_limit = v
                    if self.pwm > v:
                        self._apply_pwm(v)
                else:
                    self.push_error(E_DATA_OUT_OF_RANGE)
            return None
        if header == "SOUR:PWM:LIM?":
            return f"{self.pwm_limit:.4f}"
        if header == "SYST:WDOG":
            v = self._number(arg)
            if v is not None:
                if WATCHDOG_RANGE_S[0] <= v <= WATCHDOG_RANGE_S[1]:
                    self.watchdog_s = v
                else:
                    self.push_error(E_DATA_OUT_OF_RANGE)
            return None
        if header == "SYST:WDOG?":
            return f"{self.watchdog_s:.1f}"
        if header == "TEMP:LIM":
            v = self._number(arg)
            if v is not None:
                if TEMP_LIMIT_RANGE_C[0] <= v <= TEMP_LIMIT_RANGE_C[1]:
                    self.temp_limit = v
                else:
                    self.push_error(E_DATA_OUT_OF_RANGE)
            return None
        if header == "TEMP:LIM?":
            return f"{self.temp_limit:.2f}"
        if header == "SYST:ERR?":
            code, message = self.pop_error()
            return f'{code},"{message}"'
        self.push_error(E_UNDEFINED_HEADER)
        return None

    # --- safety -----------------------------------------------------------------
    def tick(self):
        """Run the watchdog and over-temperature checks. Call this often (every loop)."""
        if self.pwm > 0 and self.clock() - self.last_contact >= self.watchdog_s:
            self._apply_pwm(0.0)
            self.push_error(E_WATCHDOG)
        t = round(self.temperature(), 2)  # compare what MEAS:TEMP? would report
        fault = 0
        if not SENSOR_VALID_C[0] <= t <= SENSOR_VALID_C[1]:
            fault = E_SENSOR_FAULT
        elif t > self.temp_limit:
            fault = E_OVER_TEMPERATURE
        if fault:
            if self.pwm > 0:
                self._apply_pwm(0.0)
            if self.trip != fault[0]:
                self.trip = fault[0]
                self.push_error(fault)

    def _set_pwm(self, arg):
        v = self._number(arg)
        if v is None:
            return
        if self.trip:
            t = round(self.temperature(), 2)
            if SENSOR_VALID_C[0] <= t <= SENSOR_VALID_C[1] and t <= self.temp_limit - REARM_MARGIN_C:
                self.trip = 0
            else:
                if v > 0:
                    self.push_error(E_SENSOR_FAULT if self.trip == E_SENSOR_FAULT[0] else E_OVER_TEMPERATURE)
                self._apply_pwm(0.0)
                return
        if v < 0.0:
            self.push_error(E_DATA_OUT_OF_RANGE)
            v = 0.0
        if v > self.pwm_limit:
            self.push_error(E_DATA_OUT_OF_RANGE)
            v = self.pwm_limit
        self._apply_pwm(v)

    def _apply_pwm(self, duty):
        self.pwm = duty
        self.hw.set_pwm(duty)

    def _number(self, arg):
        try:
            v = float(arg)
        except ValueError:
            v = None
        if v is None or not _finite(v):
            self.push_error(E_ILLEGAL_PARAMETER)
            return None
        return v


def _normalize(header):
    """Uppercase a header, map long-form mnemonics to short ones, drop a leading colon."""
    h = header.upper()
    if h.startswith(":"):
        h = h[1:]
    if h.startswith("*"):
        return h
    query = h.endswith("?")
    if query:
        h = h[:-1]
    nodes = [_LONG_FORMS.get(n, n) for n in h.split(":")]
    if len(nodes) == 3 and nodes[0] == "SYST" and nodes[1] == "ERR" and nodes[2] == "NEXT":
        nodes = nodes[:2]
    h = ":".join(nodes)
    return h + "?" if query else h
