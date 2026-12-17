"""The Bench: the one place instruments are controlled from.

Agents, scripts, the HTTP API, the MCP server, and people all act through a
Bench, which

1. checks every setting change against the instrument's safety envelope
   (range, max step, rate limit) and refuses what falls outside it;
2. holds changes in an approval-required region until a person approves them,
   granting a time-limited lease rather than a one-off exception;
3. writes every action, refusal, approval, alert, and protocol step to the
   active run's hash-chained ledger, attributed to whoever asked;
4. streams every reading through the analyzer, so alerts reach the ledger and
   the agent while the experiment is still running;
5. can build a simulated *twin* of itself, so a plan can be rehearsed before it
   runs on hardware.
"""

from __future__ import annotations

import copy
import importlib
import logging
import secrets
import tempfile
import threading
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import yaml

from labframe.analysis import DEFAULT_SIM_RULES, StreamAnalyzer, rules_from_config
from labframe.instruments import Instrument, SafetyError, as_finite, safe_repr
from labframe.ledger import Ledger
from labframe.runs import Run, RunStore
from labframe.sim import RealClock, SimClock, SimInstrument
from labframe.state import MAX_LEASE_S, Approval, BenchState

APPROVAL_LEASE_S = 15 * 60
MAX_PENDING_APPROVALS = 25  # an agent can't bury a person in approval requests
UNGATED_ACTORS = ("human", "script", "system")


def actor_kind(actor: str) -> str:
    """The principal kind of an actor string: ``"agent:claude"`` -> ``"agent"``."""
    return str(actor).split(":", 1)[0].strip().lower()


def is_person(actor: str) -> bool:
    """True for ``"human"`` and ``"human:<name>"`` exactly (not ``"humanoid:..."``)."""
    return actor == "human" or (isinstance(actor, str) and actor.startswith("human:"))

logger = logging.getLogger("labframe")


class InstrumentFault(RuntimeError):
    """An instrument stopped responding. The bench has gone to its safe state and recorded it."""

    def __init__(self, instrument: str, message: str, details: dict[str, Any] | None = None):
        super().__init__(message)
        self.instrument = instrument
        self.details = details or {}


IO_ERRORS = (OSError, ConnectionError, TimeoutError)


class ApprovalRequired(Exception):
    def __init__(self, approval: Approval):
        super().__init__(
            f"{approval.instrument}.{approval.setting}={approval.value} needs a person's approval "
            f"(request {approval.id}); ask them to approve it, then retry"
        )
        self.approval = approval


@dataclass
class Interlock:
    """Block a setting unless a condition on another instrument's reading holds.

    Example: keep the SMU's voltage at 0 unless the stage is within 2 C of its
    setpoint (``device=stage, metric=error_c, max_abs=2.0``).
    """

    block_device: str
    block_setting: str
    device: str
    metric: str
    above: float | None = None
    max_abs: float | None = None
    minimum: float | None = None
    maximum: float | None = None
    message: str = ""

    # A second direction is necessary for active-low controls such as disabling a gate.
    below: float | None = None

    def __post_init__(self) -> None:
        if self.above is not None and self.below is not None:
            raise ValueError("select either above or below for the interlock")
        if self.above is None and self.below is None:
            self.above = 0.0
        for limit in (self.above, self.below, self.minimum, self.maximum, self.max_abs):
            if limit is not None and as_finite(limit) is None:
                raise ValueError("interlock limits must be finite")

    def applies(self, value: float) -> bool:
        if self.below is not None:
            return value < self.below
        assert self.above is not None
        return value > self.above

    def condition_holds(self, value: float) -> bool:
        if as_finite(value) is None:  # NaN compares false with everything; never let it pass
            return False
        if self.max_abs is not None and abs(value) > self.max_abs:
            return False
        if self.minimum is not None and value < self.minimum:
            return False
        if self.maximum is not None and value > self.maximum:
            return False
        return True

    def describe(self) -> str:
        parts = []
        if self.max_abs is not None:
            parts.append(f"|{self.device}.{self.metric}| <= {self.max_abs}")
        if self.minimum is not None:
            parts.append(f"{self.device}.{self.metric} >= {self.minimum}")
        if self.maximum is not None:
            parts.append(f"{self.device}.{self.metric} <= {self.maximum}")
        trigger = f"< {self.below}" if self.below is not None else f"> {self.above}"
        return f"{self.block_device}.{self.block_setting} {trigger} requires " + " and ".join(parts)


def default_sim_config(seed: int = 0) -> dict[str, Any]:
    return {
        "name": "sim-diode-bench",
        "clock": "sim",
        "seed": seed,
        "instruments": {
            "stage": {"driver": "labframe.sim:ThermalStage"},
            "smu": {"driver": "labframe.sim:SourceMeter", "links": {"thermal_link": "stage"}},
        },
        "rules": [asdict(r) for r in DEFAULT_SIM_RULES],
        "watch": {"stage": 5.0},
        "interlocks": [
            {
                "block_device": "smu",
                "block_setting": "voltage_v",
                "above": 0.0,
                "device": "stage",
                "metric": "error_c",
                "max_abs": 2.0,
                "message": "no bias on the diode while the stage is more than 2 C from its setpoint",
            }
        ],
    }


def _load_signer(key_path: str | None) -> Any:
    """A signer from the config's ``signing_key`` or ``$LABFRAME_SIGNING_KEY`` (None if neither)."""
    from labframe.signing import Signer, default_signer

    return Signer.load(key_path) if key_path else default_signer()


def _import(spec: str) -> Any:
    module, _, attr = spec.partition(":")
    if not attr:
        module, _, attr = spec.rpartition(".")
    return getattr(importlib.import_module(module), attr)


def build_instruments(config: dict[str, Any], clock: Any) -> dict[str, Instrument]:
    seed = int(config.get("seed", 0))
    out: dict[str, Instrument] = {}
    for idx, (name, spec) in enumerate(config.get("instruments", {}).items()):
        cls = _import(spec["driver"])
        options = dict(spec.get("options", {}))
        for arg, target in spec.get("links", {}).items():
            if target not in out:
                raise ValueError(f"{name}: link {arg} -> {target} must refer to an instrument defined above it")
            options[arg] = out[target]
        if isinstance(cls, type) and issubclass(cls, SimInstrument):
            options.setdefault("seed", seed + idx)
            options.setdefault("clock", clock)
        out[name] = cls(name, **options)
        if spec.get("envelope"):
            out[name].set_envelope_overrides(spec["envelope"])
    return out


class Bench:
    def __init__(
        self,
        instruments: dict[str, Instrument],
        store: RunStore | str | Path = ".labframe",
        *,
        clock: Any = None,
        analyzer: StreamAnalyzer | None = None,
        config: dict[str, Any] | None = None,
        name: str = "bench",
        approval_actors: tuple[str, ...] = ("agent",),
        ungated_actors: tuple[str, ...] = UNGATED_ACTORS,
        approval_mode: str = "enforce",
        interlocks: list[Interlock] | None = None,
        signer: Any = None,
        watch: dict[str, float] | None = None,
        armed: bool = True,
        on_fault: str = "safe_state",
        heartbeat: dict[str, float] | None = None,
    ):
        self.instruments = instruments
        self.store = store if isinstance(store, RunStore) else RunStore(store)
        self.clock = clock or RealClock()
        self.analyzer = analyzer or StreamAnalyzer()
        self.config = config
        self.name = name
        self.approval_actors = approval_actors
        self.ungated_actors = ungated_actors
        self.approval_mode = approval_mode  # "enforce", or "record" on rehearsal twins
        self.active_run: Run | None = None
        self.state = BenchState(self.store.root)
        # Actions taken while no run is open still need a durable, attributed record.
        self.activity = Ledger(self.store.root / "bench" / "activity.ndjson")
        self.recovered = self.store.recover_interrupted()
        self._last_set: dict[tuple[str, str], float] = {}
        self._last_value: dict[tuple[str, str], float] = {}  # what this bench last applied, if the driver can't say
        self._alerts: list[dict[str, Any]] = []
        self._subscribers: list[Callable[[dict[str, Any]], None]] = []
        self._lock = threading.RLock()
        self.interlocks = list(interlocks or [])
        order = (config or {}).get("shutdown_order", list(instruments))
        if not isinstance(order, list) or len(order) != len(instruments) or set(order) != set(instruments):
            raise ValueError("shutdown_order must list each instrument exactly once")
        self.shutdown_order = tuple(order)
        self.signer = signer
        if not isinstance(armed, bool):
            raise ValueError("armed must be true or false")
        self.armed = armed
        self._local_stop: dict[str, Any] | None = None
        self.on_fault = on_fault  # "safe_state" (default) or "none"
        self.faults: dict[str, dict[str, Any]] = {}
        self.heartbeat = {k: float(v) for k, v in (heartbeat or {}).items() if float(v) > 0}
        self._hb_stop: threading.Event | None = None
        self.watch = {k: float(v) for k, v in (watch or {}).items() if float(v) > 0}
        self._last_watch: dict[str, float] = {}
        self._last_reading: dict[str, dict[str, float]] = {}
        for iname, inst in self.instruments.items():  # an unsound envelope makes every check meaningless
            for spec in inst.envelope_settings():
                spec.validate(iname)

    @property
    def stopped(self) -> dict[str, Any] | None:
        """Emergency-stop state, shared through the store, so it survives restarts and other processes see it."""
        if self._local_stop is not None:
            return self._local_stop
        self.state.sync()
        return self.state.stopped

    # --- construction ---------------------------------------------------------
    @classmethod
    def from_config(cls, config: dict[str, Any] | str | Path, store: RunStore | str | Path | None = None) -> Bench:
        if not isinstance(config, dict):
            config = yaml.safe_load(Path(config).read_text())
        config = copy.deepcopy(config)
        clock = SimClock() if config.get("clock", "real") == "sim" else RealClock()
        instruments = build_instruments(config, clock)
        rules = rules_from_config(config.get("rules", []))
        return cls(
            instruments,
            store if store is not None else config.get("store", ".labframe"),
            clock=clock,
            analyzer=StreamAnalyzer(rules=rules),
            interlocks=[Interlock(**i) for i in config.get("interlocks", [])],
            signer=_load_signer(config.get("signing_key")),
            watch=config.get("watch"),
            armed=config.get("armed", True),
            on_fault=config.get("on_fault", "safe_state"),
            heartbeat=config.get("heartbeat"),
            config=config,
            name=config.get("name", "bench"),
        )

    @classmethod
    def simulated(cls, store: RunStore | str | Path = ".labframe", seed: int = 0, signing_key: str | None = None) -> Bench:
        cfg = default_sim_config(seed)
        if signing_key:
            cfg["signing_key"] = signing_key
        return cls.from_config(cfg, store=store)

    def twin(self, store: RunStore | str | Path | None = None) -> Bench:
        """A simulated copy of this bench in its current state, for rehearsals.

        Simulated instruments are rebuilt from config; real ones are replaced by
        the ``twin:`` driver their config names. Faults are not copied: the twin
        shows what *should* happen.
        """
        if self.config is None:
            raise ValueError("this bench was not built from a config, so it has no twin")
        cfg = copy.deepcopy(self.config)
        for name, spec in cfg.get("instruments", {}).items():
            driver = _import(spec["driver"])
            if not (isinstance(driver, type) and issubclass(driver, SimInstrument)):
                if "twin" not in spec:
                    raise ValueError(f"instrument {name!r} is real and its config names no twin")
                cfg["instruments"][name] = {**spec["twin"], "links": spec["twin"].get("links", spec.get("links", {}))}
        cfg["clock"] = "sim"
        twin = Bench.from_config(cfg, store=store or tempfile.mkdtemp(prefix="labframe-twin-"))
        twin.clock.sleep(self.clock.now() - twin.clock.now())
        for name, inst in self.instruments.items():
            target = twin.instruments[name]
            if hasattr(target, "sync_from"):
                target.sync_from(inst)
        twin.name = f"{self.name} (twin)"
        return twin

    # --- instruments ------------------------------------------------------------
    def instrument(self, name: str) -> Instrument:
        try:
            return self.instruments[name]
        except KeyError:
            raise KeyError(f"no instrument {name!r} (instruments: {', '.join(self.instruments)})") from None

    def list_instruments(self) -> list[dict[str, Any]]:
        return [
            {"name": n, "kind": i.kind, "model": i.model, "simulated": i.simulated, "description": i.description}
            for n, i in self.instruments.items()
        ]

    def describe(self, name: str) -> dict[str, Any]:
        return self.instrument(name).describe()

    def snapshot(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "simulated_clock": bool(getattr(self.clock, "simulated", False)),
            "stopped": self.stopped,
            "armed": self.armed,
            "faults": self.faults,
            "interlocks": [i.describe() for i in self.interlocks],
            "instruments": {n: i.describe() for n, i in self.instruments.items()},
        }

    def subscribe(self, callback: Callable[[dict[str, Any]], None]) -> Callable[[], None]:
        self._subscribers.append(callback)

        def unsubscribe() -> None:
            if callback in self._subscribers:
                self._subscribers.remove(callback)

        return unsubscribe

    def _emit(self, record: dict[str, Any]) -> None:
        for cb in list(self._subscribers):
            try:
                cb(record)
            except Exception:  # a broken subscriber must not stop the experiment
                logger.exception("telemetry/event subscriber %r failed", cb)

    def _log(self, type: str, data: dict[str, Any], actor: str = "system") -> None:
        """Record an event in the active run's ledger, or, with no run open, in the bench's
        hash-chained activity ledger (``<store>/bench/activity.ndjson``), so skipping
        ``start_run`` doesn't keep an action out of the record."""
        if self.active_run is not None:
            self.store.append_event(self.active_run.run_id, type, data, actor=actor, ts=self.clock.now())
        else:
            self.activity.append(type, data, actor=actor, ts=self.clock.now())
        run_id = self.active_run.run_id if self.active_run is not None else None
        self._emit({"kind": "event", "type": type, "actor": actor, "data": data, "ts": self.clock.now(), "run_id": run_id})

    def log_event(self, type: str, data: dict[str, Any], actor: str = "system") -> None:
        """Record an event in the active run's ledger (and the live stream), for integrations."""
        with self._lock:
            self._log(type, data, actor=actor)

    def read(self, name: str, actor: str = "script") -> dict[str, float]:
        with self._lock:
            if name in self.faults:
                raise InstrumentFault(name, f"{name} is faulted ({self.faults[name]['error']}); reconnect it first", self.faults[name])
            try:
                values = self.instrument(name).read()
            except IO_ERRORS as exc:
                raise self._fault(name, exc, actor, during="read") from exc
            self._last_reading[name] = values
            ts = self.clock.now()
            record = {"ts": ts, "device": name, "values": values}
            if self.active_run is not None:
                record["run_id"] = self.active_run.run_id
                self.store.append_telemetry(self.active_run.run_id, record)
            self._emit({"kind": "telemetry", **record})
            for alert in self.analyzer.observe(name, values, ts):
                self._raise_alert(alert)
            return values

    def _raise_alert(self, alert: dict[str, Any]) -> None:
        if self.active_run is not None:
            alert["run_id"] = self.active_run.run_id
            self.active_run.alerts += 1
            self.store.save(self.active_run)
        self._alerts.append(alert)
        self._log("alert", alert, actor="analyzer")

    def sample(self, name: str, n: int = 5, interval_s: float = 0.2, actor: str = "script") -> list[dict[str, float]]:
        out = []
        for i in range(n):
            out.append(self.read(name, actor=actor))
            if i < n - 1:
                self.clock.sleep(interval_s)
        return out

    def wait(self, seconds: float, actor: str = "script", reason: str | None = None) -> None:
        seconds = as_finite(seconds)  # type: ignore[assignment]
        if seconds is None or seconds < 0 or seconds > 24 * 3600:
            raise ValueError("wait must be a number of seconds between 0 and 24 h")
        self._log("action.wait", {"seconds": seconds, "reason": reason}, actor=actor)
        if not self.watch:
            self.clock.sleep(seconds)
            return
        # Keep watching instruments while the caller idles, so alerts fire even if nobody reads.
        step = min(self.watch.values())
        remaining = seconds
        while remaining > 1e-9:
            dt = min(step, remaining)
            self.clock.sleep(dt)
            remaining -= dt
            now = self.clock.now()
            for name, every in self.watch.items():
                if now - self._last_watch.get(name, float("-inf")) >= every - 1e-9:
                    self._last_watch[name] = now
                    self.read(name, actor="watch")

    # --- control -------------------------------------------------------------------
    def set(self, name: str, setting: str, value: float, actor: str = "script", reason: str | None = None) -> dict[str, Any]:
        """Change a setting, enforcing its safety envelope and approval policy.

        Raises :class:`SafetyError` if refused, :class:`ApprovalRequired` if a
        person must approve first. Either way the attempt is in the ledger.
        """
        with self._lock:
            inst = self.instrument(name)
            spec = inst.setting(setting)
            current = as_finite(inst.current_settings().get(setting))
            if current is None:  # the driver can't say; fall back to what this bench last applied
                current = self._last_value.get((name, setting))
            now = self.clock.now()
            as_number = as_finite(value)
            attempt = {"instrument": name, "setting": setting, "value": safe_repr(value) if as_number is None else as_number, "previous": current, "reason": reason}
            try:
                self._check_writable(name)
                spec.check(value, current)
                value = float(value)
                if current is None and spec.max_step is not None and value != spec.default:
                    raise SafetyError(
                        f"{name}.{setting}: its current value is unknown, so the max step of {spec.max_step}{spec.unit} can't "
                        f"be checked; only its safe default ({spec.default}) may be set until the value is known",
                        rule="max_step_unknown_current",
                        details={"max_step": spec.max_step, "default": spec.default, "requested": value},
                    )
                self._check_interlocks(name, setting, value)
                dependencies = inst.enable_setpoints(setting, value)
                for key, actual in dependencies.items():
                    inst.setting(key).check(actual, None)
                    self._check_interlocks(name, key, actual)
                if dependencies:
                    attempt["enabled_setpoints"] = dependencies
                # Interlocks and instrument queries may take seconds. Recheck
                # shared state and use the current lease time after that I/O.
                self._check_writable(name)
                now = self.clock.now()
                for key, actual in dependencies.items():
                    if inst.setting(key).needs_approval(actual) and self.requires_approval(actor):
                        self.request_approval(name, key, actual, actor, reason or f"enable {name}.{setting}")
                last = self._last_set.get((name, setting))
                if spec.min_interval_s and last is not None and now - last < spec.min_interval_s:
                    raise SafetyError(
                        f"{name}.{setting} was changed {now - last:.1f}s ago; wait {spec.min_interval_s}s between changes",
                        rule="rate_limit",
                    )
            except SafetyError as exc:
                self._log("action.refused", {**attempt, "rule": exc.rule, "message": str(exc)}, actor=actor)
                raise
            if spec.needs_approval(value) and self.requires_approval(actor):
                if not self._lease_allows(name, setting, value, now):
                    if self.approval_mode == "record":
                        self._log("approval.would_require", attempt, actor=actor)
                    else:
                        try:
                            approval = self._request_approval(name, setting, value, actor, reason, now)
                        except SafetyError as exc:
                            self._log("action.refused", {**attempt, "rule": exc.rule, "message": str(exc)}, actor=actor)
                            raise
                        raise ApprovalRequired(approval)
            try:
                inst.apply(setting, value)
            except IO_ERRORS as exc:
                raise self._fault(name, exc, actor, during=f"set {setting}={value}") from exc
            self._last_value[(name, setting)] = value
            self._last_set[(name, setting)] = now
            self.analyzer.setting_changed(name, now)
            self._log("action.set", attempt, actor=actor)
            return {"status": "applied", **attempt, "unit": spec.unit}

    def _check_writable(self, name: str) -> None:
        self.state.sync()
        if self.state.tampered:
            raise SafetyError(
                f"the bench state ledger failed verification ({self.state.tampered}); approvals and stops can't be "
                "trusted, so every change is refused until a person inspects and restores it",
                rule="state_tampered",
            )
        if not self.armed:
            raise SafetyError(
                "the bench is not armed: it is read-only until a person runs `labframe arm` after reviewing its config",
                rule="not_armed",
            )
        if name in self.faults:
            raise SafetyError(
                f"{name} is faulted ({self.faults[name]['error']}); a person must reconnect it first",
                rule="instrument_fault",
                details=self.faults[name],
            )
        stopped = self.stopped
        if stopped is not None:
            raise SafetyError(
                f"the bench is emergency-stopped ({stopped['reason']}); a person must reset it first",
                rule="emergency_stop",
                details=stopped,
            )

    def requires_approval(self, actor: str) -> bool:
        """Whether ``actor``'s requests above an approval threshold wait for a person.

        Default-deny: every actor is gated unless its kind (the part before ``:``) is in
        ``ungated_actors`` (``human``, ``script``, ``system``) and not in
        ``approval_actors``. So ``agent:x``, ``Agent:x``, ``agentx``, and ``zack`` are all
        gated. In-process Python callers choose their own actor string (they are trusted
        code); the MCP and HTTP surfaces derive it from the transport instead.
        """
        kind = actor_kind(actor)
        return kind in {k.lower() for k in self.approval_actors} or kind not in {k.lower() for k in self.ungated_actors}

    def _lease_allows(self, name: str, setting: str, value: float, now: float) -> bool:
        self.state.sync()
        return self.state.lease_allows(name, setting, value, now)

    def _record_state(self, type: str, data: dict[str, Any], actor: str) -> None:
        """Persist a safety decision in the bench ledger, and mirror it into the active run's."""
        self.state.record(type, data, actor=actor, ts=self.clock.now())
        self._log(type, data, actor=actor)

    def _request_approval(self, name: str, setting: str, value: float, actor: str, reason: str | None, now: float) -> Approval:
        self.state.sync()
        pending = [a for a in self.state.approvals.values() if a.status == "pending"]
        for a in pending:
            if (a.instrument, a.setting) == (name, setting) and value <= a.value:
                return a
        if len(pending) >= MAX_PENDING_APPROVALS:
            raise SafetyError(
                f"{len(pending)} approval requests are already waiting for a person; wait for them to be decided",
                rule="too_many_pending_approvals",
            )
        approval = Approval(
            id=f"apr-{secrets.token_hex(3)}",
            instrument=name,
            setting=setting,
            value=value,
            actor=actor,
            reason=reason,
            created_at=now,
            run_id=self.active_run.run_id if self.active_run else None,
        )
        self._record_state("approval.requested", approval.to_dict(), actor=actor)
        return self.state.approvals[approval.id]

    def request_approval(self, name: str, setting: str, value: float, actor: str = "agent", reason: str | None = None) -> dict[str, Any]:
        """Ask for approval of a value ahead of time, without applying anything.

        Lets an agent get a whole plan approved (e.g. a sweep up to 0.9 V) before it starts,
        instead of being interrupted mid-run. Raises :class:`ApprovalRequired` while pending.
        """
        with self._lock:
            spec = self.instrument(name).setting(setting)
            spec.check(value, None)  # range only; the step limit applies when it's actually set
            value = float(value)
            now = self.clock.now()
            if not spec.needs_approval(value) or not self.requires_approval(actor):
                return {"status": "not_needed", "instrument": name, "setting": setting, "value": value}
            if self._lease_allows(name, setting, value, now):
                return {"status": "approved", "instrument": name, "setting": setting, "value": value}
            raise ApprovalRequired(self._request_approval(name, setting, value, actor, reason, now))

    def approvals(self, status: str | None = "pending") -> list[dict[str, Any]]:
        self.state.sync()
        return [a.to_dict() for a in self.state.approvals.values() if status is None or a.status == status]

    def _pending(self, approval_id: str) -> Approval:
        self.state.sync()
        if self.state.tampered:
            raise ValueError(f"the bench state ledger failed verification ({self.state.tampered}); refusing to decide on it")
        a = self.state.approvals[approval_id]
        if a.status != "pending":
            raise ValueError(f"approval {approval_id} is already {a.status}")
        return a

    def approve(self, approval_id: str, by: str = "human", lease_s: float = APPROVAL_LEASE_S) -> dict[str, Any]:
        with self._lock:
            self._require_person(by)
            lease = as_finite(lease_s)
            if lease is None or not 0 < lease <= MAX_LEASE_S:
                raise ValueError(f"lease_s must be a number of seconds in (0, {MAX_LEASE_S:g}]")
            a = self._pending(approval_id)
            now = self.clock.now()
            data = {**a.to_dict(), "status": "approved", "decided_by": by, "decided_at": now, "expires_at": now + lease}
            self._record_state("approval.granted", data, actor=by)
            return self._decided(approval_id, "approved")

    def deny(self, approval_id: str, by: str = "human", reason: str | None = None) -> dict[str, Any]:
        with self._lock:
            self._require_person(by)
            a = self._pending(approval_id)
            data = {**a.to_dict(), "status": "denied", "decided_by": by, "decided_at": self.clock.now(), "why": reason}
            self._record_state("approval.denied", data, actor=by)
            return self._decided(approval_id, "denied")

    def _decided(self, approval_id: str, expected: str) -> dict[str, Any]:
        """The approval after a decision; if another process decided it first, theirs stands."""
        a = self.state.approvals[approval_id]
        if a.status != expected:
            raise ValueError(f"approval {approval_id} was already {a.status} (decided elsewhere first)")
        return a.to_dict()

    def _check_interlocks(self, name: str, setting: str, value: float) -> None:
        """Fail closed: a faulted, unreadable, missing, non-numeric, or non-finite reading blocks the change."""
        for lock in self.interlocks:
            if (lock.block_device, lock.block_setting) != (name, setting) or not lock.applies(value):
                continue
            observed: Any = None
            problem = None
            if lock.device in self.faults:
                problem = f"{lock.device} is faulted"
            else:
                try:
                    reading = self.instrument(lock.device).read()  # fresh reading: never trust a stale one for safety
                    self._last_reading[lock.device] = reading
                    observed = reading.get(lock.metric)
                except Exception as exc:  # an unreadable sensor never satisfies an interlock
                    problem = f"{lock.device} could not be read ({type(exc).__name__}: {exc})"
            value_ok = as_finite(observed)
            if problem is None and value_ok is None:
                problem = f"{lock.device}.{lock.metric} is {safe_repr(observed)}"
            if problem is not None or not lock.condition_holds(value_ok):  # type: ignore[arg-type]
                raise SafetyError(
                    f"interlock: {lock.message or lock.describe()} ({problem or f'{lock.device}.{lock.metric} is {observed}'})",
                    rule="interlock",
                    details={"interlock": lock.describe(), "observed": safe_repr(observed)},
                )

    def start_heartbeat(self) -> bool:
        """Read heartbeat instruments in the background, so devices with a watchdog stay fed,
        alerts keep firing while agents idle, and a dropped cable is noticed within seconds."""
        if not self.heartbeat or self._hb_stop is not None:
            return False
        stop = threading.Event()
        self._hb_stop = stop

        def loop() -> None:
            last: dict[str, float] = {}
            while not stop.wait(0.2):
                now = time.monotonic()
                for name, every in self.heartbeat.items():
                    if name in self.faults or now - last.get(name, 0.0) < every:
                        continue
                    last[name] = now
                    try:
                        self.read(name, actor="heartbeat")
                    except Exception:
                        pass  # a fault is already recorded by read()

        threading.Thread(target=loop, name="labframe-heartbeat", daemon=True).start()
        return True

    def stop_heartbeat(self) -> None:
        if self._hb_stop is not None:
            self._hb_stop.set()
            self._hb_stop = None

    def _fault(self, name: str, exc: BaseException, actor: str, during: str) -> InstrumentFault:
        """An instrument failed mid-operation: record it, go to the safe state, and refuse it until reconnected."""
        info = {"instrument": name, "error": str(exc), "error_type": type(exc).__name__, "during": during, "at": self.clock.now()}
        self.faults[name] = info
        logger.error("instrument %s faulted during %s: %s", name, during, exc)
        self._safety_log("instrument.fault", info, actor="system")
        if self.active_run is not None:
            self.active_run.alerts += 1
            try:
                self.store.save(self.active_run)
            except OSError:
                logger.exception("Unable to update the faulted run")
        applied: list[dict[str, Any]] = []
        if self.on_fault == "safe_state":
            applied = self.safe_state(actor="system", reason=f"{name} faulted: {exc}", skip=(name,))
        self._alerts.append({"type": "instrument_fault", "severity": "critical", "device": name, "message": f"{name} stopped responding during {during}: {exc}", "ts": self.clock.now(), "run_id": self.active_run.run_id if self.active_run else None})
        return InstrumentFault(
            name,
            f"{name} stopped responding during {during} ({exc}). A person must reconnect {name}."
            f"{' Check the safe state record for the outcome of each attempted default.' if applied else ''}",
            {**info, "safe_state": applied},
        )

    def reconnect(self, name: str, by: str = "human") -> dict[str, Any]:
        """Reopen a faulted instrument's link, re-read its state, and clear the fault (people only)."""
        with self._lock:
            self._require_person(by, "reconnect an instrument")
            inst = self.instrument(name)
            try:
                if hasattr(inst, "reconnect"):
                    inst.reconnect()
                values = inst.read()
                inst.current_settings()
            except IO_ERRORS as exc:
                self._log("instrument.reconnect_failed", {"instrument": name, "error": str(exc)}, actor=by)
                raise InstrumentFault(name, f"{name} still isn't responding: {exc}") from exc
            was = self.faults.pop(name, None)
            self._log("instrument.reconnected", {"instrument": name, "was": was, "reading": values}, actor=by)
            return {"instrument": name, "reconnected": True, "reading": values}

    def emergency_stop(self, actor: str = "human", reason: str = "emergency stop") -> dict[str, Any]:
        """Drive every instrument to its safe defaults and refuse all changes until :meth:`reset`.

        Anyone (including an agent) may stop the bench; only a person may reset it. The stop
        is persisted, so a bench restarted on the same store comes back stopped.
        """
        with self._lock:
            stop = {"by": actor, "reason": reason, "at": self.clock.now()}
            # Latch locally first. Neither a torn state ledger nor a full
            # filesystem may suppress the abort notification or the defaults.
            self._local_stop = {**stop, "persisted": False}
            try:
                self.state.record("bench.emergency_stop", stop, actor=actor, ts=stop["at"])
            except Exception:
                logger.exception("Emergency stop is LOCAL ONLY. Check the store and stop other processes.")
            else:
                self._local_stop = None
            persisted = self._local_stop is None
            self._safety_log("bench.emergency_stop", {**stop, "persisted": persisted}, actor)
            applied = self.safe_state(actor=actor, reason=reason)
            return {"stopped": True, **stop, "persisted": persisted, "applied": applied}

    def _safety_log(self, kind: str, data: dict[str, Any], actor: str) -> None:
        try:
            self._log(kind, data, actor=actor)
        except Exception:
            logger.exception("Unable to persist %s to the activity/run ledger", kind)
            self._emit({"kind": "event", "type": kind, "actor": actor, "data": data,
                        "ts": self.clock.now(), "run_id": self.active_run.run_id if self.active_run else None})

    def reset(self, by: str = "human") -> dict[str, Any]:
        with self._lock:
            self._require_person(by, "reset an emergency stop")
            was = self.stopped
            self._record_state("bench.reset", {"was": was}, actor=by)
            self._local_stop = None
            return {"stopped": False, "was": was}

    def _require_person(self, by: str, what: str = "decide approvals") -> None:
        """Approvals and resets are decisions for people, never for the actors they gate.

        In-process callers are trusted to name themselves honestly; the HTTP API only
        passes a ``human:`` actor here for a request carrying the operator token.
        """
        if not is_person(by) or actor_kind(by) in self.approval_actors:
            raise PermissionError(f"only a person (actor 'human:<name>') can {what}; got {by!r}")

    def safe_state(self, actor: str = "system", reason: str = "safe state", skip: tuple[str, ...] = ()) -> list[dict[str, Any]]:
        """Return every setting to its declared default (e.g. after an abort)."""
        applied = []
        with self._lock:
            if not self.armed:
                self._safety_log("action.safe_state", {"reason": reason, "applied": [], "skipped": "not_armed"}, actor)
                return []
            for name in self.shutdown_order:
                inst = self.instruments[name]
                if name in skip:
                    continue
                try:
                    settings = inst.envelope_settings()
                except Exception as exc:
                    applied.append({"instrument": name, "error": f"{type(exc).__name__}: {exc}"})
                    continue
                for spec in settings:
                    if spec.default is None:
                        continue
                    entry: dict[str, Any] = {"instrument": name, "setting": spec.name, "value": spec.default}
                    try:  # one failing instrument must not keep the others from reaching safety
                        inst.apply_default(spec.name, spec.default)
                        self._last_value[(name, spec.name)] = float(spec.default)
                        self.analyzer.setting_changed(name, self.clock.now())
                    except Exception as exc:
                        logger.exception("safe state: %s.%s failed", name, spec.name)
                        entry["error"] = f"{type(exc).__name__}: {exc}"
                    applied.append(entry)
            self._safety_log("action.safe_state", {"reason": reason, "applied": applied}, actor)
        return applied

    # --- faults (simulation only) --------------------------------------------------
    def inject_fault(self, name: str, kind: str, actor: str = "human", **params: Any) -> dict[str, Any]:
        inst = self.instrument(name)
        if not isinstance(inst, SimInstrument):
            raise ValueError(f"{name} is a real instrument; faults can only be injected into simulations")
        fault = inst.inject_fault(kind, **params)
        self._log("sim.fault_injected", {"instrument": name, **fault.to_dict()}, actor=actor)
        return fault.to_dict()

    def clear_faults(self) -> None:
        for inst in self.instruments.values():
            if isinstance(inst, SimInstrument):
                inst.clear_faults()

    # --- runs ------------------------------------------------------------------------
    def start_run(
        self,
        experiment: str,
        *,
        params: dict[str, Any] | None = None,
        project: str | None = None,
        notes: list[str] | None = None,
        tags: list[str] | None = None,
        parent_run_id: str | None = None,
        rerun_of: str | None = None,
        actor: str = "script",
    ) -> Run:
        with self._lock:
            if self.active_run is not None:
                raise RuntimeError(f"run {self.active_run.run_id} is still active; end it first")
            run = self.store.create(
                experiment,
                params=params,
                project=project,
                notes=notes or [],
                tags=tags or [],
                parent_run_id=parent_run_id,
                rerun_of=rerun_of,
                bench=self.snapshot(),
                now=self.clock.now(),
            )
            self.active_run = run
            started: dict[str, Any] = {"experiment": experiment, "params": params or {}, "project": project}
            if self.signer is not None:  # so deleting signature.json later doesn't pass as "never signed"
                started["signer"] = self.signer.fingerprint
            self._log("run.started", started, actor=actor)
            return run

    def end_run(
        self,
        status: str | None = None,
        results: dict[str, Any] | None = None,
        actor: str = "script",
        note: str | None = None,
    ) -> Run:
        with self._lock:
            run = self._require_run()
            if results:
                run.results.update(results)
            if note:
                run.notes.append(note)
            run.status = status or ("flagged" if run.alerts else "completed")
            run.ended_at = self.clock.now()
            self.store.save(run)
            self._log("run.ended", {"status": run.status, "results": run.results}, actor=actor)
            self.active_run = None
            if self.signer is not None:
                from labframe.signing import sign_run

                sign_run(self.store, run.run_id, self.signer)
            return run

    def annotate(self, text: str, actor: str = "human") -> None:
        with self._lock:
            run = self._require_run()
            run.notes.append(text)
            self.store.save(run)
            self._log("note", {"text": text}, actor=actor)

    def record_results(self, results: dict[str, Any], actor: str = "script") -> None:
        with self._lock:
            run = self._require_run()
            run.results.update(results)
            self.store.save(run)
            self._log("results", results, actor=actor)

    def record_table(self, name: str, rows: list[dict[str, Any]], actor: str = "script") -> str:
        with self._lock:
            run = self._require_run()
            rel = self.store.write_table(run.run_id, name, rows)
            run.files = self.store.get(run.run_id).files
            self._log("data.table", {"file": rel, "rows": len(rows)}, actor=actor)
            return rel

    def alerts(self, since_run_start: bool = True) -> list[dict[str, Any]]:
        if since_run_start and self.active_run is not None:
            return [a for a in self._alerts if a.get("run_id") == self.active_run.run_id]
        return list(self._alerts)

    def _require_run(self) -> Run:
        if self.active_run is None:
            raise RuntimeError("no active run; start one with start_run")
        return self.active_run

    def run_protocol(self, name: str, args: dict[str, Any] | None = None, actor: str = "script") -> dict[str, Any]:
        """Run a named protocol (see :mod:`labframe.protocols`) inside the active run.

        If no run is active, one is started for the protocol and ended after it.
        """
        from labframe.protocols import get_protocol

        proto = get_protocol(name)
        args = dict(args or {})
        own_run = self.active_run is None
        if own_run:
            self.start_run(proto.experiment, params=args, actor=actor)
        run = self._require_run()
        entry = {"name": name, "args": args, "started": self.clock.now(), "status": "running"}
        run.protocols.append(entry)
        self.store.save(run)
        self._log("protocol.started", {"name": name, "args": args}, actor=actor)
        try:
            result = proto.fn(self, actor=actor, **args)
        except Exception as exc:
            entry.update(status="failed", ended=self.clock.now(), error=str(exc))
            self.store.save(run)
            self._log("protocol.failed", {"name": name, "error": str(exc), "error_type": type(exc).__name__}, actor=actor)
            if own_run:
                self.end_run(status="failed", actor=actor, note=f"{name} failed: {exc}")
            raise
        entry.update(status="completed", ended=self.clock.now())
        self.store.save(run)
        self._log("protocol.completed", {"name": name, "results": result.get("results", {})}, actor=actor)
        if own_run:
            self.end_run(results=result.get("results"), actor=actor)
        result["run_id"] = run.run_id
        return result

    def close(self) -> None:
        self.stop_heartbeat()
        for inst in self.instruments.values():
            inst.close()
