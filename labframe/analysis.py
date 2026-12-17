"""Streaming analysis of instrument telemetry.

The analyzer watches every reading as it is taken and raises alerts that land
in the run ledger and are visible to agents (``get_alerts``), so an agent can
react to a drifting stage or a glitching sensor mid-experiment instead of
finding out afterwards.

It is aware of control actions: when a setting on an instrument changes, that
instrument's statistics restart and threshold rules wait out a settling time,
so a deliberate sweep isn't mistaken for an anomaly.

Detectors:
  * ``outlier``    robust (median/MAD) outliers among readings taken at one setting
  * ``stuck``      a noisy channel returning the exact same value repeatedly
  * ``threshold``  configurable limits, e.g. ``|error_c| > 0.3`` for 5 readings
"""

from __future__ import annotations

import statistics
from collections import defaultdict, deque
from dataclasses import dataclass
from typing import Any


@dataclass
class ThresholdRule:
    device: str
    metric: str
    max_abs: float | None = None
    minimum: float | None = None
    maximum: float | None = None
    for_samples: int = 3
    settle_s: float = 0.0
    severity: str = "warning"
    message: str = ""

    def violated(self, value: float) -> bool:
        if self.max_abs is not None and abs(value) > self.max_abs:
            return True
        if self.minimum is not None and value < self.minimum:
            return True
        if self.maximum is not None and value > self.maximum:
            return True
        return False

    def describe(self) -> str:
        parts = []
        if self.max_abs is not None:
            parts.append(f"|{self.metric}| > {self.max_abs}")
        if self.minimum is not None:
            parts.append(f"{self.metric} < {self.minimum}")
        if self.maximum is not None:
            parts.append(f"{self.metric} > {self.maximum}")
        return " or ".join(parts) + f" for {self.for_samples} readings"


class StreamAnalyzer:
    def __init__(
        self,
        rules: list[ThresholdRule] | None = None,
        outlier_k: float = 8.0,
        outlier_min_samples: int = 4,
        stuck_samples: int = 8,
        ignore_metrics: tuple[str, ...] = ("in_compliance",),
        outlier_rearm: int = 5,
    ):
        self.rules = list(rules or [])
        self.outlier_k = outlier_k
        self.outlier_min_samples = outlier_min_samples
        self.stuck_samples = stuck_samples
        self.ignore = set(ignore_metrics)
        self._window: dict[tuple[str, str], deque[float]] = defaultdict(lambda: deque(maxlen=30))
        self._last_change: dict[str, float] = {}
        self._streak: dict[int, int] = defaultdict(int)
        self._active: set[tuple[Any, ...]] = set()
        self._quiet: dict[tuple[Any, ...], int] = defaultdict(int)
        self.outlier_rearm = outlier_rearm

    def setting_changed(self, device: str, ts: float) -> None:
        self._last_change[device] = ts
        for key in list(self._window):
            if key[0] == device:
                self._window[key].clear()
        for key in [k for k in self._active if k[1] == device and k[0] == "outlier"]:
            self._active.discard(key)

    def observe(self, device: str, values: dict[str, Any], ts: float) -> list[dict[str, Any]]:
        alerts: list[dict[str, Any]] = []
        for metric, value in values.items():
            if metric in self.ignore or not isinstance(value, (int, float)) or isinstance(value, bool):
                continue
            window = self._window[(device, metric)]
            alerts.extend(self._check_outlier(device, metric, float(value), window, ts))
            alerts.extend(self._check_stuck(device, metric, float(value), window, ts))
            window.append(float(value))
        for idx, rule in enumerate(self.rules):
            if rule.device != device or rule.metric not in values:
                continue
            since_change = ts - self._last_change.get(device, float("-inf"))
            if since_change < rule.settle_s:
                self._streak[idx] = 0
                continue
            value = float(values[rule.metric])
            key = ("threshold", device, rule.metric, idx)
            if rule.violated(value):
                self._streak[idx] += 1
                if self._streak[idx] >= rule.for_samples and key not in self._active:
                    self._active.add(key)
                    alerts.append(
                        {
                            "type": "threshold",
                            "severity": rule.severity,
                            "device": device,
                            "metric": rule.metric,
                            "value": value,
                            "ts": ts,
                            "rule": rule.describe(),
                            "message": rule.message
                            or f"{device}.{rule.metric} = {value:.4g} violates {rule.describe()}",
                        }
                    )
            else:
                self._streak[idx] = 0
                self._active.discard(key)
        return alerts

    def _check_outlier(self, device: str, metric: str, value: float, window: deque[float], ts: float) -> list[dict[str, Any]]:
        if len(window) < self.outlier_min_samples:
            return []
        med = statistics.median(window)
        mad = statistics.median(abs(x - med) for x in window) * 1.4826
        scale = max(mad, 1e-6 * abs(med), 1e-15)
        score = abs(value - med) / scale
        key = ("outlier", device, metric)
        if score < self.outlier_k:
            # re-arm after a run of normal readings, so one episode gives one alert, not a flood
            self._quiet[key] += 1
            if self._quiet[key] >= self.outlier_rearm:
                self._active.discard(key)
            return []
        self._quiet[key] = 0
        if key in self._active:
            return []
        self._active.add(key)
        return [
            {
                "type": "outlier",
                "severity": "warning",
                "device": device,
                "metric": metric,
                "value": value,
                "expected": med,
                "score": round(score, 1),
                "ts": ts,
                "message": f"{device}.{metric} = {value:.4g} is an outlier (typical {med:.4g}, {score:.0f} MADs away)",
            }
        ]

    def _check_stuck(self, device: str, metric: str, value: float, window: deque[float], ts: float) -> list[dict[str, Any]]:
        key = ("stuck", device, metric)
        n = self.stuck_samples
        recent = list(window)[-(n - 1):]
        if len(recent) < n - 1 or any(x != value for x in recent):
            self._active.discard(key)
            return []
        if key in self._active or value == 0.0:
            return []
        self._active.add(key)
        return [
            {
                "type": "stuck",
                "severity": "critical",
                "device": device,
                "metric": metric,
                "value": value,
                "ts": ts,
                "message": f"{device}.{metric} has returned exactly {value} {n} times in a row; the sensor may be frozen",
            }
        ]


def rules_from_config(items: list[dict[str, Any]]) -> list[ThresholdRule]:
    return [ThresholdRule(**item) for item in items]


DEFAULT_SIM_RULES = [
    ThresholdRule(
        device="stage",
        metric="error_c",
        max_abs=0.3,
        for_samples=4,
        settle_s=40.0,
        severity="critical",
        message="",
    )
]
