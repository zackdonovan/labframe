"""Expose a LabFrame bench as MHS devices over Device Connect.

Device Connect is the open-source networking layer Arm contributed to the Model Hardware
Standard (discover / invoke / subscribe). This gateway runs one Device Connect device per
LabFrame instrument, plus one ``lab_bench`` device for runs and protocols, all backed by the
same :class:`labframe.bench.Bench`. Every write an agent sends over MHS goes through the bench,
so LabFrame's envelopes, interlocks, approvals, emergency stop and ledger hold on the device
side, below the agent, as MHS intends ("each device enforces its own limits").

What is deliberately *not* exposed over MHS: approving requests, resetting an emergency stop,
reconnecting a faulted instrument, changing envelopes. Those need LabFrame's operator token,
which agents never see (use ``labframe approve`` or the dashboard on the same store).

Caller identity: Device Connect passes the calling agent's id as ``source_device`` when it has
one. LabFrame records the caller as ``agent:<id>``; nothing that arrives over MHS is ever
treated as a person.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any

from device_connect_edge import DeviceRuntime
from device_connect_edge.drivers import DeviceDriver, emit, rpc
from device_connect_edge.types import DeviceIdentity, DeviceStatus

from labframe.agent.tools import ToolDispatcher, agent_actor
from labframe.bench import Bench
from labframe_mhs import protocols as _protocols  # noqa: F401  (registers the magnetometer protocols)
from labframe_mhs.reference import reference_file
from labframe_mhs.sim import apply_as_built

logger = logging.getLogger("labframe_mhs")

CATEGORY = {"camera": "camera", "laser": "actuator", "coil_driver": "actuator", "function_generator": "actuator"}


def _event_route(record: dict[str, Any]) -> tuple[str | None, str | None, dict[str, Any]]:
    """Map a bench ledger record to (instrument, event name, payload) for MHS subscribers."""
    rtype = record.get("type", "")
    data = record.get("data", {}) or {}
    actor = record.get("actor", "")
    if rtype == "action.refused":
        return data.get("instrument"), "safety_refused", {"setting": data.get("setting"), "value": data.get("value"),
                                                        "rule": data.get("rule"), "message": data.get("message"), "by": actor}
    if rtype == "approval.requested":
        return data.get("instrument"), "approval_required", {"setting": data.get("setting"), "value": data.get("value"),
                                                           "approval_id": data.get("id"), "by": actor}
    if rtype == "alert":
        return data.get("device"), "alert", {"metric": data.get("metric"), "value": data.get("value"),
                                             "severity": data.get("severity"), "message": data.get("message") or data.get("rule")}
    if rtype == "bench.emergency_stop":
        return "*", "emergency_stop", {"reason": data.get("reason"), "by": actor}
    return None, None, {}


class _Base(DeviceDriver):
    """Shared plumbing: identity, caller attribution, running bench calls off the event loop."""

    def __init__(self, gateway: Gateway):
        super().__init__()
        self.gw = gateway
        self._caller: str | None = None

    async def invoke(self, method: str, **params: Any) -> Any:  # type: ignore[override]
        self._caller = params.pop("source_device", None)
        return await super().invoke(method, **params)

    @property
    def actor(self) -> str:
        return agent_actor(f"mhs:{self._caller}" if self._caller else "mhs")

    async def _tool(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        actor = self.actor
        return await asyncio.to_thread(self.gw.call, name, args, actor)

    async def connect(self) -> None:
        pass

    async def disconnect(self) -> None:
        pass


class InstrumentDevice(_Base):
    """One LabFrame instrument as an MHS device: describe / read / set / request_approval."""

    def __init__(self, gateway: Gateway, name: str):
        super().__init__(gateway)
        self.name = name
        inst = gateway.bench.instrument(name)
        self.inst = inst
        self.device_type = inst.kind
        self.labels = {
            "category": CATEGORY.get(inst.kind, "sensor"),
            "lab": gateway.lab,
            "safety": "labframe",
            "simulated": "true" if inst.simulated else "false",
        }

    @property
    def identity(self) -> DeviceIdentity:
        return DeviceIdentity(
            device_type=self.inst.kind,
            manufacturer="LabFrame simulation" if self.inst.simulated else "lab instrument via LabFrame",
            model=self.inst.model,
            description=self.inst.description + " (writes are checked by LabFrame; call describe for limits)",
        )

    @property
    def status(self) -> DeviceStatus:
        b = self.gw.bench
        availability = "unavailable" if (b.stopped or self.name in b.faults) else "available"
        return DeviceStatus(availability=availability, location=self.gw.lab)

    @rpc(labels={"direction": "read", "safety": "informational"})
    async def describe(self) -> dict:
        """Reference file: what this device measures, what can be adjusted, and the safety limits LabFrame enforces."""
        return await asyncio.to_thread(reference_file, self.gw.bench, self.name, self.gw.device_id(self.name))

    @rpc(labels={"direction": "read", "safety": "informational"})
    async def read(self, samples: int = 1) -> dict:
        """Read every measured quantity (samples > 1 returns several readings).

        Args:
            samples: Number of readings to take (1-50)
        """
        return await self._tool("read_instrument", {"name": self.name, "samples": int(samples)})

    @rpc(labels={"direction": "write", "safety": "critical"})
    async def set(self, setting: str, value: float, reason: str = "") -> dict:
        """Change one setting. LabFrame checks range, max step, interlocks and approval thresholds first;
        a refusal comes back with the rule and limit, and values above an approval threshold wait for a person.

        Args:
            setting: Setting name (see describe)
            value: New value, in the setting's unit
            reason: Why the agent is making this change (recorded in the ledger)
        """
        args: dict[str, Any] = {"name": self.name, "setting": setting, "value": value}
        if reason:
            args["reason"] = reason
        return await self._tool("set_instrument", args)

    @rpc(labels={"direction": "write", "safety": "informational"})
    async def request_approval(self, setting: str, value: float, reason: str) -> dict:
        """Ask a person to approve a value above the setting's approval threshold (agents cannot approve).

        Args:
            setting: Setting name
            value: The highest value the plan needs
            reason: What the value is for (shown to the person approving)
        """
        return await self._tool("request_approval", {"name": self.name, "setting": setting, "value": value, "reason": reason})

    @emit()
    async def safety_refused(self, setting: str, value: Any, rule: str, message: str, by: str):
        """A write was refused by LabFrame before it reached the instrument."""

    @emit()
    async def approval_required(self, setting: str, value: Any, approval_id: str, by: str):
        """A write is waiting for a person's approval."""

    @emit()
    async def alert(self, metric: str, value: Any, severity: str, message: str):
        """A monitored reading crossed an alert rule."""


class BenchDevice(_Base):
    """The bench as an MHS device: runs, protocols (rehearse first), alerts, ledger checks, emergency stop."""

    device_type = "lab_bench"

    def __init__(self, gateway: Gateway):
        super().__init__(gateway)
        self.labels = {"category": "hub", "lab": gateway.lab, "safety": "labframe"}

    @property
    def identity(self) -> DeviceIdentity:
        return DeviceIdentity(device_type="lab_bench", manufacturer="LabFrame", model="labframe-bench",
                              description=f"LabFrame bench '{self.gw.bench.name}': runs, protocols, rehearsal on a simulated twin, "
                                          "alerts, tamper-evident ledger, emergency stop")

    @property
    def status(self) -> DeviceStatus:
        return DeviceStatus(availability="unavailable" if self.gw.bench.stopped else "available", location=self.gw.lab)

    @rpc(labels={"direction": "read"})
    async def overview(self) -> dict:
        """Instruments (with their MHS device ids), interlocks, emergency-stop state and the active run."""
        b = self.gw.bench
        return {
            "bench": b.name,
            "devices": {n: self.gw.device_id(n) for n in b.instruments},
            "interlocks": [i.describe() for i in b.interlocks],
            "stopped": b.stopped,
            "active_run": b.active_run.run_id if b.active_run else None,
            "pending_approvals": b.approvals("pending"),
        }

    @rpc(labels={"direction": "read"})
    async def list_protocols(self) -> dict:
        """Protocols this bench can run, with their argument schemas."""
        return await self._tool("list_protocols", {})

    @rpc(labels={"direction": "read"})
    async def rehearse_protocol(self, name: str, args: dict = None) -> dict:  # noqa: RUF013
        """Dry-run a protocol on a simulated twin of the bench: would it succeed, which steps need approval, what it found.

        Args:
            name: Protocol name
            args: Protocol arguments
        """
        return await self._tool("rehearse_protocol", {"name": name, "args": args or {}})

    @rpc(labels={"direction": "write", "safety": "critical"})
    async def run_protocol(self, name: str, args: dict = None) -> dict:  # noqa: RUF013
        """Run a protocol on the real bench inside the active run. Every step is checked and logged.

        Args:
            name: Protocol name
            args: Protocol arguments
        """
        return await self._tool("run_protocol", {"name": name, "args": args or {}})

    @rpc(labels={"direction": "write"})
    async def start_run(self, experiment: str, hypothesis: str = "", params: dict = None) -> dict:  # noqa: RUF013
        """Open a run: everything that happens until end_run is recorded in its ledger.

        Args:
            experiment: Experiment name
            hypothesis: What the run is testing
            params: Planned parameters
        """
        args: dict[str, Any] = {"experiment": experiment, "params": params or {}}
        if hypothesis:
            args["hypothesis"] = hypothesis
        return await self._tool("start_run", args)

    @rpc(labels={"direction": "write"})
    async def end_run(self, conclusion: str, status: str = "completed", results: dict = None) -> dict:  # noqa: RUF013
        """Close the active run with a conclusion (status: completed, failed, flagged, aborted).

        Args:
            conclusion: What the run showed
            status: completed, failed, flagged or aborted
            results: Results to record
        """
        args: dict[str, Any] = {"conclusion": conclusion, "status": status}
        if results:
            args["results"] = results
        return await self._tool("end_run", args)

    @rpc(labels={"direction": "write"})
    async def annotate(self, text: str) -> dict:
        """Add a note to the active run's ledger.

        Args:
            text: The note
        """
        return await self._tool("annotate_run", {"text": text})

    @rpc(labels={"direction": "read"})
    async def get_alerts(self) -> dict:
        """Alerts raised since the active run started."""
        return await self._tool("get_alerts", {})

    @rpc(labels={"direction": "read"})
    async def approvals(self) -> dict:
        """Approval requests and their status (pending, approved, denied)."""
        b = self.gw.bench
        return {"pending": b.approvals("pending"), "approved": b.approvals("approved")}

    @rpc(labels={"direction": "write"})
    async def wait(self, seconds: float, reason: str = "") -> dict:
        """Let bench time pass (instruments keep being monitored).

        Args:
            seconds: How long
            reason: Why
        """
        return await self._tool("wait", {"seconds": seconds, **({"reason": reason} if reason else {})})

    @rpc(labels={"direction": "read"})
    async def verify_run(self, run_id: str) -> dict:
        """Check a run's hash-chained ledger (and signature, if signed).

        Args:
            run_id: Run id (any unambiguous part)
        """
        return await self._tool("verify_run", {"run_id": run_id})

    @rpc(labels={"direction": "write", "safety": "critical"})
    async def emergency_stop(self, reason: str) -> dict:
        """Drive every instrument to its safe default and refuse changes until a person resets the bench.

        Args:
            reason: Why
        """
        return await self._tool("emergency_stop", {"reason": reason})

    @emit()
    async def emergency_stopped(self, reason: str, by: str):
        """The bench was emergency-stopped."""


class Gateway:
    """One LabFrame bench, many MHS devices."""

    def __init__(self, bench: Bench, lab: str = "sim-bench", prefix: str | None = None):
        if any(not inst.simulated for inst in bench.instruments.values()):
            raise ValueError("The experimental Device Connect gateway accepts simulated instruments only")
        self.bench = bench
        apply_as_built(bench)
        # Spectra sweep the camera's signal by design; outlier alerts on it would only be noise.
        bench.analyzer.ignore |= {"roi_signal", "peak_adu", "saturated"}
        self.lab = lab
        self.prefix = prefix or bench.name.replace(" ", "-")
        self.dispatcher = ToolDispatcher(bench, actor="agent:mhs")
        self.instrument_devices = {n: InstrumentDevice(self, n) for n in bench.instruments}
        self.bench_device = BenchDevice(self)
        self._loop: asyncio.AbstractEventLoop | None = None
        bench.subscribe(self._on_record)

    def device_id(self, name: str) -> str:
        return f"{self.prefix}-{name}"

    @property
    def bench_device_id(self) -> str:
        return f"{self.prefix}-bench"

    def call(self, tool: str, args: dict[str, Any], actor: str) -> dict[str, Any]:
        return self.dispatcher.call(tool, args, actor=actor)  # agent principal, always (trusted=False)

    # --- events -----------------------------------------------------------------------------
    def _on_record(self, record: dict[str, Any]) -> None:
        if self._loop is None or record.get("kind") == "telemetry":
            return
        name, event, payload = _event_route(record)
        if event is None:
            return
        if name == "*":
            coro = self.bench_device.emergency_stopped(reason=str(payload.get("reason")), by=str(payload.get("by")))
        elif name in self.instrument_devices:
            coro = getattr(self.instrument_devices[name], event)(**payload)
        else:
            return
        try:
            asyncio.run_coroutine_threadsafe(coro, self._loop)
        except RuntimeError:
            coro.close()

    # --- run --------------------------------------------------------------------------------
    def runtimes(self, **runtime_kwargs: Any) -> list[DeviceRuntime]:
        out = [DeviceRuntime(driver=dev, device_id=self.device_id(n), **runtime_kwargs) for n, dev in self.instrument_devices.items()]
        out.append(DeviceRuntime(driver=self.bench_device, device_id=self.bench_device_id, **runtime_kwargs))
        return out

    async def serve(self, **runtime_kwargs: Any) -> None:
        self._loop = asyncio.get_running_loop()
        runtime_kwargs.setdefault("allow_insecure", True)
        await asyncio.gather(*(rt.run() for rt in self.runtimes(**runtime_kwargs)))
