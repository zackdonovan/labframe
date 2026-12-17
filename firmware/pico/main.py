# Labframe rig firmware for the Raspberry Pi Pico / Pico W / Pico 2 (MicroPython 1.22+).
#
# Copy this file and labframe_rig.py to the board, then reset it:
#     mpremote cp firmware/pico/labframe_rig.py firmware/pico/main.py :
#     mpremote reset
# The rig then speaks Labframe's SCPI dialect over the USB serial port (115200 8N1,
# one command per line), e.g. "*IDN?" -> "LABFRAME,PICO-RIG,E6614C311B4A5B2F,0.1.0".
# Protocol details: labframe_rig.py. Build guide: docs/hardware-rig.md.
#
# Wiring (physical pin numbers of the Pico in parentheses):
#
#   Heater (22 ohm 5 W resistor switched by a logic-level N-MOSFET, e.g. IRLZ44N):
#     VBUS (40, USB 5 V) --- 22 ohm 5 W --- MOSFET drain
#     MOSFET source ---------------------- GND (38)
#     GP15 (20) --- 220 ohm --------------- MOSFET gate
#     MOSFET gate --- 10 kohm ------------- GND        (pulldown: heater off while booting)
#   Optional LED on the same PWM, for visible feedback:
#     GP15 (20) --- 330 ohm --- LED anode; LED cathode --- GND (18)
#   TMP36 (flat face towards you, legs down: left +Vs, middle Vout, right GND),
#   taped to the resistor with Kapton tape:
#     +Vs  --- 3V3(OUT) (36)
#     Vout --- GP26 / ADC0 (31)
#     GND  --- AGND (33)
#   Spare analog inputs: GP27 / ADC1 (32), GP28 / ADC2 (34), 0..3.3 V only.
#
# Safety is enforced here, independent of the host: duty cap (SOUR:PWM:LIM, default
# 0.6), host watchdog (SYST:WDOG, default 5 s) and over-temperature cutoff (TEMP:LIM,
# default 60 C). If this program stops for any reason, the heater is switched off.
#
# Untested on a physical board so far: tested against Labframe's virtual rig only.

import sys
import time

import machine

try:
    import select
except ImportError:
    import uselect as select

try:
    import binascii
except ImportError:
    import ubinascii as binascii

from labframe_rig import Rig

PWM_PIN = 15
PWM_FREQ_HZ = 1000
ADC_PINS = (26, 27, 28)
ADC_VREF = 3.3
MAX_BYTES_PER_LOOP = 256


class PicoHardware:
    def __init__(self):
        self._pwm = machine.PWM(machine.Pin(PWM_PIN))
        self._pwm.freq(PWM_FREQ_HZ)
        self._pwm.duty_u16(0)
        self._adc = [machine.ADC(pin) for pin in ADC_PINS]
        self._adc_temp = machine.ADC(getattr(machine.ADC, "CORE_TEMP", 4))
        self._uid = binascii.hexlify(machine.unique_id()).decode().upper()

    def read_adc_volts(self, ch):
        return self._adc[ch].read_u16() * ADC_VREF / 65535

    def read_internal_temp(self):
        v = self._adc_temp.read_u16() * ADC_VREF / 65535
        return 27.0 - (v - 0.706) / 0.001721  # RP2040 datasheet, section 4.9.5

    def set_pwm(self, duty):
        self._pwm.duty_u16(int(duty * 65535 + 0.5))

    def unique_id(self):
        return self._uid


class Clock:
    """Monotonic seconds that survive time.ticks_ms() wrapping around (every ~12 days)."""

    def __init__(self):
        self._ticks_ms = getattr(time, "ticks_ms", None)
        if self._ticks_ms is None:  # CPython, for testing this file off the board
            self._ticks_ms = lambda: int(time.monotonic() * 1000)
            self._diff = lambda a, b: a - b
        else:
            self._diff = time.ticks_diff
        self._last = self._ticks_ms()
        self._total_ms = 0

    def __call__(self):
        now = self._ticks_ms()
        self._total_ms += self._diff(now, self._last)
        self._last = now
        return self._total_ms / 1000


def main():
    hw = PicoHardware()
    rig = Rig(hw, Clock())
    stdin = getattr(sys.stdin, "buffer", sys.stdin)
    poller = select.poll()
    poller.register(sys.stdin, select.POLLIN)
    try:
        while True:
            if poller.poll(10):
                chars = []
                n = 0
                while n < MAX_BYTES_PER_LOOP and poller.poll(0):
                    b = stdin.read(1)
                    if not b:
                        break
                    c = b if isinstance(b, str) else chr(b[0])
                    if c < "\x80":
                        chars.append(c)
                    n += 1
                try:
                    replies = rig.feed("".join(chars))
                except Exception:  # a firmware bug: fail safe, report it, keep the safety loop alive
                    hw.set_pwm(0.0)
                    rig.pwm = 0.0
                    rig.push_error((-100, "Command error"))
                    replies = []
                for reply in replies:
                    sys.stdout.write(reply + "\n")
            rig.tick()
    finally:
        hw.set_pwm(0.0)


main()
