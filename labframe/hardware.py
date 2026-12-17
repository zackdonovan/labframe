"""Finding, identifying, and bringing up real instruments.

``labframe scan``      lists serial ports, VISA resources, and LAN hosts, and asks each ``*IDN?``.
``labframe connect``   identifies one instrument, matches a profile, probes it after profile initialization, writes a
                       bench config with a conservative envelope (``armed: false``), and dry-runs it.
``labframe arm``       after a person has reviewed the config, lets the bench change settings.

Nothing here changes an instrument's output settings: identification and probing only query,
and a new config starts disarmed, so the first setting change happens only after a person arms
it. One exception, by design: a profile's ``init`` commands (measurement configuration such as a
Keithley's ``:FORM:ELEM CURR``, never outputs or setpoints) are sent before probing, because
without them readings would be wrong.
"""

from __future__ import annotations

import concurrent.futures as cf
import copy
import ipaddress
import re
import socket
import time
from pathlib import Path
from typing import Any

import yaml

from labframe.profiles import get_profile, match_profile
from labframe.transport import TransportError, open_transport

# --- discovery ---------------------------------------------------------------------------------


def list_serial_ports(include_all: bool = False) -> list[dict[str, Any]]:
    """USB serial ports (Arduino, Pico, USB-RS232 adapters, many bench supplies).

    Built-in legacy ports with no USB device behind them (``/dev/ttyS*``) are skipped
    unless ``include_all``; probing dozens of empty ports just wastes time.
    """
    try:
        from serial.tools import list_ports
    except ImportError:
        return []
    out = []
    for p in list_ports.comports():
        if not include_all and p.vid is None and re.match(r"^/dev/ttyS\d+$", p.device):
            continue
        out.append(
            {
                "resource": p.device,
                "transport": "serial",
                "description": " ".join(x for x in (p.manufacturer, p.product or p.description) if x and x != "n/a"),
                "usb": f"{p.vid:04x}:{p.pid:04x}" if p.vid is not None else None,
            }
        )
    return out


def list_visa_resources(backend: str | None = None) -> list[dict[str, Any]]:
    try:
        import pyvisa
    except ImportError:
        return []
    try:
        rm = pyvisa.ResourceManager(backend) if backend else pyvisa.ResourceManager()
    except Exception:
        try:
            rm = pyvisa.ResourceManager("@py")  # pyvisa-py, if installed
        except Exception:
            return []
    try:
        resources = rm.list_resources()
    except Exception:
        resources = ()
    finally:
        try:
            rm.close()
        except Exception:
            pass
    # serial ports are covered by list_serial_ports
    return [{"resource": r, "transport": "visa", "description": ""} for r in resources if not r.upper().startswith("ASRL")]


def _port_open(host: str, port: int, timeout: float) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def list_lan(hosts: list[str], port: int = 5025, timeout: float = 0.3) -> list[dict[str, Any]]:
    """Hosts (names, IPs, or CIDR ranges like 192.168.1.0/24) with an open SCPI socket port."""
    targets: list[str] = []
    for h in hosts:
        if "/" in h:
            targets.extend(str(ip) for ip in ipaddress.ip_network(h, strict=False).hosts())
        else:
            host, _, p = h.partition(":")
            targets.append(f"{host}:{p}" if p else host)
    found = []
    with cf.ThreadPoolExecutor(max_workers=64) as pool:
        futs = {}
        for t in targets:
            host, _, p = t.partition(":")
            futs[pool.submit(_port_open, host, int(p or port), timeout)] = (host, int(p or port))
        for fut in cf.as_completed(futs):
            host, prt = futs[fut]
            if fut.result():
                found.append({"resource": f"tcp://{host}:{prt}", "transport": "tcp", "description": "SCPI socket"})
    return sorted(found, key=lambda d: d["resource"])


def identify(resource: str, baudrate: int | None = None, timeout_s: float = 1.0, backend: str | None = None, idn_query: str = "*IDN?") -> dict[str, Any]:
    """Ask one resource ``*IDN?`` (query only) and match it to a profile.

    For a serial port with no baud rate given, tries 115200 (USB-serial boards) then 9600
    (the RS-232 default of most bench instruments).
    """
    from labframe.transport import parse_resource

    if baudrate is None and backend is None and parse_resource(resource)[0] == "serial":
        first: dict[str, Any] = {}
        for baud in (115200, 9600):
            r = identify(resource, baudrate=baud, timeout_s=timeout_s, idn_query=idn_query)
            if not r["error"]:
                r["baudrate"] = baud
                return r
            first = first or r
        return first
    t = open_transport(resource, backend=backend, baudrate=baudrate, timeout_s=timeout_s, retries=0)
    started = time.monotonic()
    try:
        idn = t.identify(idn_query)
    except TransportError as exc:
        return {"resource": resource, "idn": None, "profile": None, "error": str(exc)}
    finally:
        t.close()
    prof = match_profile(idn)
    return {
        "resource": resource,
        "idn": idn,
        "profile": prof["id"] if prof else None,
        "profile_name": prof.get("name") if prof else None,
        "latency_ms": round((time.monotonic() - started) * 1000, 1),
        "error": None,
    }


def scan(
    serial: bool = True,
    visa: bool = True,
    lan: list[str] | None = None,
    timeout_s: float = 1.0,
    baudrate: int = 115200,
    identify_found: bool = True,
    extra: list[str] | None = None,
    all_ports: bool = False,
) -> list[dict[str, Any]]:
    found: list[dict[str, Any]] = [{"resource": r, "transport": "given", "description": ""} for r in (extra or [])]
    if serial:
        found += list_serial_ports(include_all=all_ports)
    if visa:
        found += list_visa_resources()
    if lan:
        found += list_lan(lan)
    if identify_found:
        with cf.ThreadPoolExecutor(max_workers=8) as pool:
            results = list(pool.map(lambda d: identify(d["resource"], baudrate=baudrate if d["transport"] in ("serial", "given") else None, timeout_s=timeout_s), found))
        for d, r in zip(found, results):
            d.update({k: v for k, v in r.items() if k != "resource"})
    return found


# --- bring-up ---------------------------------------------------------------------------------------


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")[:24] or "instrument"


def instrument_spec(profile: dict[str, Any], resource: str, backend: str | None = None, baudrate: int | None = None, envelope: dict[str, dict[str, Any]] | None = None) -> dict[str, Any]:
    """The bench-config entry for one instrument, built from its profile."""
    from labframe.transport import parse_resource

    tr = dict(profile.get("transport") or {})
    kind = "serial" if backend is None and parse_resource(resource)[0] == "serial" else "other"
    tr.update(tr.pop("serial", {}) if kind == "serial" else {})  # per-transport overrides, e.g. RS-232 terminators
    tr.pop("serial", None)
    options: dict[str, Any] = {
        "resource": resource,
        "kind": profile.get("kind", "scpi"),
        "description": profile.get("name", ""),
        "channels": copy.deepcopy(profile.get("channels") or {}),
        "settings": copy.deepcopy(profile.get("settings") or {}),
    }
    for key in ("timeout_ms", "write_termination", "read_termination", "min_interval_s", "open_delay_s", "retries"):
        if key in tr:
            options[key] = tr[key]
    if baudrate or tr.get("baudrate"):
        options["baudrate"] = baudrate or tr["baudrate"]
    if backend:
        options["backend"] = backend
    if profile.get("init"):
        options["init"] = list(profile["init"])
    for setting, fields in (envelope or {}).items():
        if setting not in options["settings"]:
            raise KeyError(f"profile {profile['id']} has no setting {setting!r}")
        options["settings"][setting].update(fields)
    spec: dict[str, Any] = {"driver": "labframe.scpi:ScpiInstrument", "options": options}
    if profile.get("twin"):
        spec["twin"] = copy.deepcopy(profile["twin"])
    return spec


def probe(bench: Any, name: str, samples: int = 3) -> dict[str, Any]:
    """Read-only checks on a freshly connected instrument: readings, current settings, latency."""
    inst = bench.instrument(name)
    out: dict[str, Any] = {"readings": [], "current_settings": {}, "errors": []}
    for _ in range(samples):
        t0 = time.monotonic()
        try:
            out["readings"].append(inst.read())
        except Exception as exc:
            out["errors"].append(f"read: {exc}")
            break
        out.setdefault("read_ms", []).append(round((time.monotonic() - t0) * 1000, 1))
    try:
        out["current_settings"] = inst.current_settings()
    except Exception as exc:
        out["errors"].append(f"settings: {exc}")
    out["outside_envelope"] = []
    for spec in inst.envelope_settings():
        cur = out["current_settings"].get(spec.name)
        if cur is None:
            continue
        if (spec.minimum is not None and cur < spec.minimum) or (spec.maximum is not None and cur > spec.maximum):
            out["outside_envelope"].append({"setting": spec.name, "current": cur, "minimum": spec.minimum, "maximum": spec.maximum})
    return out


def dry_run(bench: Any, name: str) -> dict[str, Any]:
    """Exercise the envelope on the simulated twin (nothing is written to the real instrument)."""
    from labframe.instruments import SafetyError

    if not any("twin" in s for s in (bench.config or {}).get("instruments", {}).values()):
        return {"ran": False, "reason": "this profile names no simulated twin"}
    twin = bench.twin()
    twin.armed = True
    checks = []
    for spec in twin.instrument(name).envelope_settings():
        lo = spec.minimum if spec.minimum is not None else 0.0
        hi = spec.maximum if spec.maximum is not None else lo + 1.0
        mid = round(lo + (hi - lo) * 0.25, 6)
        try:
            twin.set(name, spec.name, mid, actor="human:connect")
            ok = True
        except SafetyError as exc:
            ok = exc.rule in ("max_step", "interlock")  # expected limits, not a broken envelope
        refused = False
        try:
            twin.set(name, spec.name, hi * 2 + 1, actor="human:connect")
        except SafetyError:
            refused = True
        checks.append({"setting": spec.name, "in_envelope_accepted": ok, "out_of_envelope_refused": refused})
    try:
        twin.safe_state(actor="human:connect")
    except Exception:
        pass
    return {"ran": True, "checks": checks, "ok": all(c["out_of_envelope_refused"] for c in checks)}


def connect(
    resource: str,
    output: str | Path,
    name: str | None = None,
    profile: str | None = None,
    backend: str | None = None,
    baudrate: int | None = None,
    envelope: dict[str, dict[str, Any]] | None = None,
    store: str = ".labframe",
    timeout_s: float = 2.0,
) -> dict[str, Any]:
    """Identify, match, initialize and probe, write a disarmed config, and dry-run it on the twin."""
    from labframe.bench import Bench

    ident = identify(resource, baudrate=baudrate, timeout_s=timeout_s, backend=backend)
    baudrate = baudrate or ident.get("baudrate")
    if ident["error"] and not profile:
        raise ConnectionError(f"no reply from {resource}: {ident['error']}")
    prof = get_profile(profile) if profile else match_profile(ident["idn"] or "")
    if prof is None:
        raise LookupError(f"no profile matches {ident['idn']!r}; pass --profile")
    name = name or _slug(prof.get("kind", "instrument"))
    spec = instrument_spec(prof, resource, backend=backend, baudrate=baudrate, envelope=envelope)
    config: dict[str, Any] = {
        "name": f"{name}-bench",
        "clock": "real",
        "armed": False,
        "store": store,
        "on_fault": "safe_state",
        "instruments": {name: spec},
    }
    if prof.get("heartbeat"):
        config["heartbeat"] = {name: prof["heartbeat"]}
    rules = [{**r, "device": name} for r in prof.get("rules", [])]
    if rules:
        config["rules"] = rules

    bench = Bench.from_config(copy.deepcopy(config), store=store)
    try:
        report = probe(bench, name)
        dr = dry_run(bench, name)
    finally:
        bench.close()

    header = (
        f"# Labframe bench config written by `labframe connect` on {time.strftime('%Y-%m-%d %H:%M')}.\n"
        f"# Instrument: {ident['idn'] or 'unidentified'} at {resource}\n"
        f"# Profile: {prof['id']} ({prof.get('verified', 'unverified')})\n"
        "#\n"
        "# Review the envelope under each setting (minimum, maximum, max_step, approval_above, default)\n"
        "# for YOUR device under test, then run `labframe arm <this file>`. Until then the bench is\n"
        "# read-only: it reads and records, but refuses every setting change.\n"
    )
    Path(output).write_text(header + yaml.safe_dump(config, sort_keys=False, width=120))
    return {"config": str(output), "identity": ident, "profile": prof["id"], "verified": prof.get("verified"), "probe": report, "dry_run": dr, "name": name}


def arm(config_path: str | Path, by: str = "human") -> dict[str, Any]:
    """Mark a reviewed config as armed (keeps the file's comments), and record who armed it."""
    path = Path(config_path)
    text = path.read_text()
    cfg = yaml.safe_load(text)
    if cfg.get("armed", True) is True and re.search(r"^armed:\s*true", text, re.MULTILINE):
        return {"config": str(path), "armed": True, "changed": False}
    new, n = re.subn(r"^armed:\s*false\s*$", f"armed: true  # armed by {by} on {time.strftime('%Y-%m-%d %H:%M')}", text, flags=re.MULTILINE)
    if n == 0:
        new = text.rstrip("\n") + f"\narmed: true  # armed by {by} on {time.strftime('%Y-%m-%d %H:%M')}\n"
    path.write_text(new)
    from labframe.state import BenchState

    BenchState(cfg.get("store", ".labframe")).record("bench.armed", {"config": str(path.resolve()), "by": by}, actor=by, ts=time.time())
    return {"config": str(path), "armed": True, "changed": True}
