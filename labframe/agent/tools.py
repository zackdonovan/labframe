"""The agent tool surface: one definition, every agent framework.

Each tool has a name, a description written for a model, and a JSON schema for
its arguments. :class:`ToolDispatcher` executes them against a Bench and always
returns JSON: a refused or approval-gated action comes back as a structured
error the model can read and act on, never as a crash.

The same tools are served over MCP (``labframe mcp``), over HTTP
(``POST /api/tools/<name>``), and can be exported in OpenAI or Anthropic
tool-calling formats with :meth:`ToolDispatcher.schemas`.

**Who is calling.** This is the agent surface: every call runs as an *agent*
principal (``agent:<label>``), whatever actor string it was given, so envelope
approvals always gate it. A label such as ``human:zack`` becomes
``agent:human-zack``. Code that is trusted to act as a person (an operator's own
script) passes ``trusted=True``; the HTTP server does that only for requests
carrying the operator token. Arguments are validated against each tool's schema
(and protocol arguments against the protocol's schema) before anything runs.
"""

from __future__ import annotations

import logging
import math
import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from labframe.instruments import SafetyError
from labframe.protocols import SchemaError, list_protocols, validate, validate_protocol_args
from labframe.runs import compare_runs

logger = logging.getLogger("labframe")

_LABEL = re.compile(r"[^A-Za-z0-9._@+-]+")


def _label(text: str) -> str:
    return _LABEL.sub("-", text.strip()).strip("-")[:64]


def agent_actor(label: object = None) -> str:
    """An agent principal from a self-declared label: always ``agent`` or ``agent:<label>``.

    ``"agent:claude"`` stays as it is; ``"human:zack"`` becomes ``"agent:human-zack"``;
    anything outside ``[A-Za-z0-9._@+-]`` is replaced, and labels are cut at 64 chars.
    """
    text = "" if label is None else str(label)
    if text.strip().lower() == "agent":
        return "agent"
    if text.lower().startswith("agent:"):
        text = text[6:]
    return f"agent:{_label(text) or 'anonymous'}"


def human_actor(label: object = None, default: str = "human:operator") -> str:
    """A person's actor string for an *authenticated* operator: ``human:<label>``."""
    text = "" if label is None else str(label)
    if text.lower().startswith("human:"):
        text = text[6:]
    name = _label(text)
    return f"human:{name}" if name else default

if TYPE_CHECKING:
    from labframe.bench import Bench


@dataclass
class Tool:
    name: str
    description: str
    schema: dict[str, Any]
    handler: Callable[..., Any]
    mutates: bool = False


def _obj(properties: dict[str, Any] | None = None, required: list[str] | None = None) -> dict[str, Any]:
    return {"type": "object", "properties": properties or {}, "required": required or [], "additionalProperties": False}


def _jsonable(value: Any) -> Any:
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    return value


class ToolDispatcher:
    """Executes tools for an agent. ``trusted=True`` keeps actor strings as given (for
    code acting for a person); otherwise every actor is normalized to an agent."""

    def __init__(self, bench: Bench, actor: str = "agent", *, trusted: bool = False):
        self.bench = bench
        self.trusted = trusted
        self.actor = actor if trusted else agent_actor(actor)
        self.tools: dict[str, Tool] = {t.name: t for t in self._build()}

    # --- export --------------------------------------------------------------------
    def schemas(self, style: str = "mcp") -> list[dict[str, Any]]:
        out = []
        for t in self.tools.values():
            if style == "openai":
                out.append({"type": "function", "function": {"name": t.name, "description": t.description, "parameters": t.schema}})
            elif style == "anthropic":
                out.append({"name": t.name, "description": t.description, "input_schema": t.schema})
            else:
                out.append({"name": t.name, "description": t.description, "inputSchema": t.schema})
        return out

    # --- execution -----------------------------------------------------------------
    def call(self, name: str, args: dict[str, Any] | None = None, actor: str | None = None, *, trusted: bool | None = None) -> dict[str, Any]:
        """Run a tool. ``trusted`` (default: the dispatcher's setting) keeps ``actor`` as given;
        otherwise it is normalized to an agent principal."""
        from labframe.bench import ApprovalRequired, InstrumentFault

        actor = actor or self.actor
        if not (self.trusted if trusted is None else trusted):
            actor = agent_actor(actor)
        tool = self.tools.get(name) if isinstance(name, str) else None
        if tool is None:
            return {"ok": False, "error_type": "unknown_tool", "error": f"no tool {str(name)[:100]!r}; tools: {', '.join(self.tools)}"}
        if args is not None and not isinstance(args, dict):
            return {"ok": False, "error_type": "invalid_arguments", "error": "arguments must be a JSON object"}
        try:
            args = validate(tool.schema, dict(args or {}), path=name)
        except SchemaError as exc:
            return {"ok": False, "error_type": "invalid_arguments", "error": str(exc)}
        try:
            # The stop records itself. It must work even when logging fails.
            if self.bench.active_run is not None and tool.mutates and name != "emergency_stop":
                self.bench.log_event("tool.call", {"tool": name, "args": args}, actor=actor)
            result = tool.handler(actor=actor, **args)
            return {"ok": True, "result": _jsonable(result)}
        except ApprovalRequired as exc:
            return {
                "ok": False,
                "error_type": "approval_required",
                "error": str(exc),
                "approval": exc.approval.to_dict(),
                "hint": "A person must approve this in the Labframe dashboard or with `labframe approve`. "
                "Continue with other work or wait, then retry the same call.",
            }
        except InstrumentFault as exc:
            return {
                "ok": False,
                "error_type": "instrument_fault",
                "error": str(exc),
                "details": exc.details,
                "hint": "Check the safe state results. Tell the user and stop "
                "using this instrument until a person reconnects it.",
            }
        except SafetyError as exc:
            return {
                "ok": False,
                "error_type": "safety_refused",
                "rule": exc.rule,
                "error": str(exc),
                "details": exc.details,
                "hint": "The bench refused this to protect the hardware. Choose a value inside the envelope "
                "(see describe_instrument) rather than retrying.",
            }
        except TypeError as exc:
            return {"ok": False, "error_type": "invalid_arguments", "error": str(exc)}
        except SchemaError as exc:
            return {"ok": False, "error_type": "invalid_arguments", "error": str(exc)}
        except (KeyError, ValueError, RuntimeError, TimeoutError, FileNotFoundError, PermissionError) as exc:
            msg = exc.args[0] if isinstance(exc, KeyError) and exc.args else str(exc)
            return {"ok": False, "error_type": type(exc).__name__, "error": str(msg)}
        except Exception as exc:  # never crash the transport (HTTP 500 / MCP internal error) on bad input
            logger.exception("tool %s failed", name)
            return {"ok": False, "error_type": "internal_error", "error": f"{type(exc).__name__}: {exc}"}

    # --- tool definitions ------------------------------------------------------------
    def _build(self) -> list[Tool]:
        b = self.bench
        from labframe.context import export_context
        from labframe.rehearsal import rehearse, rerun

        def list_instruments(actor: str) -> Any:
            return {"bench": b.name, "instruments": b.list_instruments(), "active_run": b.active_run.run_id if b.active_run else None}

        def describe_instrument(actor: str, name: str) -> Any:
            return b.describe(name)

        def read_instrument(actor: str, name: str, samples: int = 1) -> Any:
            samples = max(1, min(int(samples), 100))
            reads = b.sample(name, n=samples, interval_s=0.1, actor=actor)
            return reads[0] if samples == 1 else {"samples": reads}

        def set_instrument(actor: str, name: str, setting: str, value: float, reason: str | None = None) -> Any:
            return b.set(name, setting, value, actor=actor, reason=reason)

        def request_approval(actor: str, name: str, setting: str, value: float, reason: str) -> Any:
            return b.request_approval(name, setting, value, actor=actor, reason=reason)

        def wait(actor: str, seconds: float, reason: str | None = None) -> Any:
            b.wait(float(seconds), actor=actor, reason=reason)
            return {"waited_s": seconds, "clock": "simulated" if getattr(b.clock, "simulated", False) else "real"}

        def protocols(actor: str) -> Any:
            return list_protocols()

        def run_protocol(actor: str, name: str, args: dict[str, Any] | None = None) -> Any:
            return b.run_protocol(name, validate_protocol_args(name, args), actor=actor)

        def rehearse_protocol(actor: str, name: str, args: dict[str, Any] | None = None) -> Any:
            return rehearse(b, name, validate_protocol_args(name, args), actor=actor)

        def start_run(
            actor: str,
            experiment: str,
            hypothesis: str | None = None,
            params: dict[str, Any] | None = None,
            project: str | None = None,
        ) -> Any:
            notes = [f"Hypothesis: {hypothesis}"] if hypothesis else []
            run = b.start_run(experiment, params=params, project=project, notes=notes, actor=actor)
            return {"run_id": run.run_id, "experiment": experiment}

        def end_run(actor: str, conclusion: str | None = None, status: str | None = None, results: dict[str, Any] | None = None) -> Any:
            note = f"Conclusion: {conclusion}" if conclusion else None
            if status is not None and status not in ("completed", "flagged", "failed", "aborted"):
                raise ValueError("status must be completed, flagged, failed, or aborted")
            return b.end_run(status=status, results=results, actor=actor, note=note).summary()

        def annotate_run(actor: str, text: str) -> Any:
            b.annotate(text, actor=actor)
            return {"noted": True}

        def get_alerts(actor: str) -> Any:
            return {"alerts": b.alerts(), "pending_approvals": b.approvals("pending")}

        def list_runs(actor: str, experiment: str | None = None, limit: int = 20) -> Any:
            return [r.summary() for r in b.store.list(experiment=experiment)[: max(1, min(int(limit), 200))]]

        def get_run(actor: str, run_id: str) -> Any:
            run = b.store.get(run_id)
            events = b.store.events(run.run_id)
            return {**run.summary(), "notes": run.notes, "protocols": run.protocols, "files": run.files, "events": len(events)}

        def read_run_data(actor: str, run_id: str, file: str, max_rows: int = 200) -> Any:
            rows = b.store.read_table(run_id, file)
            return {"file": file, "rows": len(rows), "data": rows[: max(1, min(int(max_rows), 2000))]}

        def compare(actor: str, run_a: str, run_b: str) -> Any:
            return compare_runs(b.store.get(run_a), b.store.get(run_b))

        def export(actor: str, run_id: str, compare_to: str | None = None) -> Any:
            return export_context(b.store, run_id, compare_to=compare_to)

        def verify(actor: str, run_id: str) -> Any:
            return b.store.verify(b.store.resolve(run_id))

        def emergency_stop(actor: str, reason: str) -> Any:
            return b.emergency_stop(actor=actor, reason=reason)

        def rerun_tool(actor: str, run_id: str) -> Any:
            for p in b.store.get(run_id).protocols:  # a replay is held to the same schemas as a direct call
                validate_protocol_args(p.get("name", ""), p.get("args", {}))
            return rerun(b, run_id, actor=actor)

        name_prop = {"name": {"type": "string", "description": "Instrument name from list_instruments"}}
        args_prop = {
            "name": {"type": "string", "description": "Protocol name from list_protocols"},
            "args": {"type": "object", "description": "Protocol arguments (see list_protocols for each schema)"},
        }
        run_prop = {"run_id": {"type": "string", "description": "Run id, or an unambiguous part of one"}}
        return [
            Tool("list_instruments", "List the instruments on this bench and the active run, if any.", _obj(), list_instruments),
            Tool(
                "describe_instrument",
                "Show an instrument's measurable channels, its writable settings with their safety envelopes "
                "(min, max, max step, approval threshold), and current settings. Check this before setting anything.",
                _obj(name_prop, ["name"]),
                describe_instrument,
            ),
            Tool(
                "read_instrument",
                "Take readings of every channel of an instrument. Readings are recorded in the active run.",
                _obj({**name_prop, "samples": {"type": "integer", "minimum": 1, "maximum": 100, "default": 1}}, ["name"]),
                read_instrument,
            ),
            Tool(
                "set_instrument",
                "Change one setting on an instrument. The bench enforces the setting's safety envelope: requests outside "
                "it are refused, and values above its approval threshold wait for a person to approve. Always give a reason; "
                "it is recorded in the run ledger.",
                _obj(
                    {
                        **name_prop,
                        "setting": {"type": "string"},
                        "value": {"type": "number"},
                        "reason": {"type": "string", "description": "Why, for the record"},
                    },
                    ["name", "setting", "value"],
                ),
                set_instrument,
                mutates=True,
            ),
            Tool(
                "request_approval",
                "Ask a person to approve a value above a setting's approval threshold before you need it, so a planned "
                "sweep isn't interrupted. Nothing is applied. Returns not_needed, approved, or approval_required (pending).",
                _obj(
                    {**name_prop, "setting": {"type": "string"}, "value": {"type": "number"}, "reason": {"type": "string"}},
                    ["name", "setting", "value", "reason"],
                ),
                request_approval,
                mutates=True,
            ),
            Tool(
                "wait",
                "Let time pass (e.g. for a temperature to settle). Instant on a simulated bench.",
                _obj({"seconds": {"type": "number", "minimum": 0, "maximum": 86400}, "reason": {"type": "string"}}, ["seconds"]),
                wait,
                mutates=True,
            ),
            Tool("list_protocols", "List the reusable experiment protocols this bench can run, with their argument schemas.", _obj(), protocols),
            Tool(
                "rehearse_protocol",
                "Dry-run a protocol on the bench's simulated twin. Reports whether it would succeed, any steps the safety "
                "envelope would refuse or that would need approval, alerts, duration, and predicted results. Touches no "
                "real instrument. Use before run_protocol on real hardware.",
                _obj(args_prop, ["name"]),
                rehearse_protocol,
            ),
            Tool(
                "run_protocol",
                "Run a protocol on the real bench. Inside the active run if there is one; otherwise in a new run of its own.",
                _obj(args_prop, ["name"]),
                run_protocol,
                mutates=True,
            ),
            Tool(
                "start_run",
                "Start a run to group what you do next. State the hypothesis you are testing; it is recorded.",
                _obj(
                    {
                        "experiment": {"type": "string"},
                        "hypothesis": {"type": "string"},
                        "params": {"type": "object"},
                        "project": {"type": "string"},
                    },
                    ["experiment"],
                ),
                start_run,
                mutates=True,
            ),
            Tool(
                "end_run",
                "End the active run with your conclusion and any results. Status defaults to flagged if alerts fired, else completed.",
                _obj(
                    {
                        "conclusion": {"type": "string"},
                        "status": {"type": "string", "enum": ["completed", "flagged", "failed", "aborted"]},
                        "results": {"type": "object"},
                    }
                ),
                end_run,
                mutates=True,
            ),
            Tool("annotate_run", "Add an observation to the active run's notes.", _obj({"text": {"type": "string"}}, ["text"]), annotate_run, mutates=True),
            Tool("get_alerts", "Alerts raised by streaming analysis in the active run, and pending approval requests.", _obj(), get_alerts),
            Tool(
                "list_runs",
                "Past runs, newest first.",
                _obj({"experiment": {"type": "string"}, "limit": {"type": "integer", "default": 20, "minimum": 1, "maximum": 200}}),
                list_runs,
            ),
            Tool("get_run", "A run's parameters, results, notes, protocols, and data files.", _obj(run_prop, ["run_id"]), get_run),
            Tool(
                "read_run_data",
                "Read a data table (CSV) recorded in a run.",
                _obj({**run_prop, "file": {"type": "string"}, "max_rows": {"type": "integer", "default": 200, "minimum": 1, "maximum": 2000}}, ["run_id", "file"]),
                read_run_data,
            ),
            Tool(
                "compare_runs",
                "Differences in parameters and results between two runs, with deltas.",
                _obj({"run_a": {"type": "string"}, "run_b": {"type": "string"}}, ["run_a", "run_b"]),
                compare,
            ),
            Tool(
                "export_context",
                "A run's full context package: params, protocols, who did what, alerts, data previews, provenance.",
                _obj({**run_prop, "compare_to": {"type": "string"}}, ["run_id"]),
                export,
            ),
            Tool(
                "emergency_stop",
                "Immediately return every instrument to its safe defaults and refuse further changes until a person resets "
                "the bench. Use it if something looks dangerous or out of control.",
                _obj({"reason": {"type": "string"}}, ["reason"]),
                emergency_stop,
                mutates=True,
            ),
            Tool("verify_run", "Check that a run's ledger is intact (hash chain unbroken).", _obj(run_prop, ["run_id"]), verify),
            Tool(
                "rerun",
                "Reproduce a past run: replay its protocols with the same arguments as a new linked run and report "
                "whether the results agree within 2%.",
                _obj(run_prop, ["run_id"]),
                rerun_tool,
                mutates=True,
            ),
        ]
