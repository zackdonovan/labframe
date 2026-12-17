"""Narrow model-specific drivers. Use Bench for recording and fault handling."""

from __future__ import annotations

import math

from labframe.instruments import Channel, Instrument
from labframe.transport import open_transport


class Keysight34461A(Instrument):
    """DC voltage acquisition using Truevolt SCPI. MEAS reconfigures the meter.

    Supply an explicit resource. A serial number additionally binds the driver
    to one unit. No output controls, arbitrary commands or setup scripts.
    """

    kind = "multimeter"
    model = "34461A"
    description = "Keysight 34461A DC voltage (auto range)"

    def __init__(self, name: str, resource: str, *, serial: str | None = None, timeout_s: float = 5.0) -> None:
        super().__init__(name)
        self.serial = serial
        self._io = open_transport(resource, timeout_s=timeout_s, retries=0)

    def channels(self) -> list[Channel]:
        return [Channel("voltage_v", "V", "DC voltage")]

    def read(self) -> dict[str, float]:
        identity = [part.strip().upper() for part in self._io.query("*IDN?").split(",")]
        if (
            len(identity) < 3
            or identity[0] not in {"KEYSIGHT TECHNOLOGIES", "AGILENT TECHNOLOGIES"}
            or identity[1] != self.model
            or (self.serial is not None and identity[2] != self.serial.upper())
        ):
            raise OSError("34461A identity mismatch")
        raw = self._io.query("MEAS:VOLT:DC?")
        try:
            value = float(raw)
        except ValueError as exc:
            raise OSError("invalid DC voltage reply") from exc
        if not math.isfinite(value) or abs(value) >= 9.9e37:
            raise OSError("non-finite or overload reading")
        return {"voltage_v": value}

    def close(self) -> None:
        self._io.close()
