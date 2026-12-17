"""``labframe`` command line."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

import yaml

from labframe import __version__
from labframe.bench import ApprovalRequired, Bench
from labframe.instruments import SafetyError
from labframe.runs import RunStore, compare_runs

DEFAULT_STORE = os.environ.get("LABFRAME_STORE", ".labframe")


def _bench(args: argparse.Namespace) -> Bench:
    if getattr(args, "config", None):
        return Bench.from_config(args.config, store=args.store)
    return Bench.simulated(store=args.store or DEFAULT_STORE, seed=getattr(args, "seed", 0))


def _parse_kv(pairs: list[str]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for pair in pairs or []:
        if "=" not in pair:
            raise SystemExit(f"expected key=value, got {pair!r}")
        k, v = pair.split("=", 1)
        try:
            out[k] = json.loads(v)
        except json.JSONDecodeError:
            out[k] = v
    return out


def _print(obj: Any) -> None:
    print(json.dumps(obj, indent=2, default=str))


def _ago(ts: float) -> str:
    return time.strftime("%Y-%m-%d %H:%M", time.localtime(ts))


# --- commands ---------------------------------------------------------------------------


def cmd_demo(args: argparse.Namespace) -> int:
    from labframe.agent.scripted import ScriptedAgent, Transcript
    from labframe.agent.tools import ToolDispatcher

    store = Path(args.store)
    bench = Bench.simulated(store=store, seed=args.seed)
    print(f"Labframe {__version__} demo: an agent characterizes a diode on a simulated bench")
    print(f"(stage + source-measure unit; physics model, simulated clock; records in {store}/runs)")
    t0 = time.time()
    agent = ScriptedAgent(ToolDispatcher(bench), Transcript(verbose=not args.quiet))
    out = agent.run_study(with_fault=not args.no_fault)
    print(f"\nDone in {time.time() - t0:.1f} s of wall time. Runs:")
    for rid in out["runs"]:
        r = bench.store.get(rid)
        print(f"  {r.run_id}  {r.status:<9} {r.experiment:<30} alerts={r.alerts}")
    print("\nNext:")
    print(f"  labframe serve --store {store}      # browse runs, ledgers, and plots at http://127.0.0.1:8000")
    print(f"  labframe show {out['main_run']} --store {store}")
    print("  labframe mcp --sim                   # let Claude or any MCP client drive the bench")
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    bench = _bench(args)
    try:
        out = bench.run_protocol(args.protocol, _parse_kv(args.arg), actor=f"human:{os.environ.get('USER', 'cli')}")
    except ApprovalRequired as exc:
        print(f"needs approval: {exc}", file=sys.stderr)
        return 3
    except SafetyError as exc:
        print(f"refused by safety envelope: {exc}", file=sys.stderr)
        return 2
    _print({"run_id": out["run_id"], "results": out.get("results")})
    return 0


def cmd_rehearse(args: argparse.Namespace) -> int:
    from labframe.rehearsal import rehearse

    _print(rehearse(_bench(args), args.protocol, _parse_kv(args.arg)))
    return 0


def cmd_runs(args: argparse.Namespace) -> int:
    store = RunStore(args.store)
    runs = store.list(experiment=args.experiment)
    if args.json:
        _print([r.summary() for r in runs])
        return 0
    if not runs:
        print(f"no runs in {store.root}. Try: labframe demo")
        return 0
    for r in runs[: args.limit]:
        tag = f"  rerun of {r.rerun_of}" if r.rerun_of else ""
        print(f"{r.run_id}  {_ago(r.created_at)}  {r.status:<9} {r.experiment:<30} alerts={r.alerts}{tag}")
    return 0


def cmd_show(args: argparse.Namespace) -> int:
    store = RunStore(args.store)
    run = store.get(args.run)
    if args.json:
        _print(run.to_dict())
        return 0
    v = store.verify(run.run_id)
    print(f"{run.run_id}  {run.experiment}  [{run.status}]  ledger {'intact' if v['ok'] else 'BROKEN: ' + v['error']}")
    if run.rerun_of:
        print(f"rerun of {run.rerun_of}")
    for n in run.notes:
        print(f"  note: {n}")
    if run.params:
        print("params:  " + json.dumps(run.params, default=str))
    if run.results:
        print("results:")
        for k, val in run.results.items():
            print(f"  {k}: {json.dumps(val, default=str)}")
    if run.files:
        print("files:   " + ", ".join(run.files))
    events = store.events(run.run_id)
    print(f"ledger ({len(events)} events, last {min(len(events), args.tail)}):")
    for e in events[-args.tail :]:
        print("  " + _event_line(e))
    return 0


def _event_line(e: dict[str, Any]) -> str:
    d = e["data"]
    if e["type"] in ("action.set", "action.refused"):
        s = f"{d['instrument']}.{d['setting']} = {d['value']}"
        if e["type"] == "action.refused":
            s += f"  REFUSED ({d.get('rule')})"
    elif e["type"] == "alert":
        s = d.get("message", "")
    elif e["type"] == "note":
        s = d.get("text", "")
    elif e["type"].startswith("approval."):
        s = f"{d.get('instrument')}.{d.get('setting')} = {d.get('value')}"
    elif e["type"].startswith("protocol."):
        s = d.get("name", d.get("protocol", ""))
    else:
        s = json.dumps(d, default=str)[:90]
    return f"#{e['seq']:<4} {e['type']:<20} {e['actor']:<22} {s}"


def cmd_ledger(args: argparse.Namespace) -> int:
    store = RunStore(args.store)
    for e in store.events(args.run, type_prefix=args.type):
        print(json.dumps(e, default=str) if args.json else _event_line(e))
    return 0


def cmd_verify(args: argparse.Namespace) -> int:
    store = RunStore(args.store)
    ids = [r.run_id for r in store.list()] if args.run == "all" else [store.resolve(args.run)]
    bad = 0
    trusted = _trusted(args.trust)
    for rid in ids:
        v = store.verify(rid)
        line = f"{rid}: {'intact' if v['ok'] else 'BROKEN - ' + v['error']} ({v['events']} events)"
        sig = v.get("signature")
        if sig and sig.get("valid") and trusted is not None:
            from labframe.signing import verify_run_signature

            sig = verify_run_signature(store, rid, trusted=trusted)
        if sig and sig.get("valid"):
            who = "trusted key" if sig.get("trusted") else ("UNTRUSTED key" if trusted is not None else "key")
            line += f", signed by {sig['signer']} ({who} {sig['fingerprint']})"
            if not sig.get("files_signed"):
                line += ", legacy signature (tables and telemetry unverified)"
            if trusted is not None and not sig.get("trusted"):
                v["ok"] = False
        elif trusted is not None and not sig:
            line += ", NOT SIGNED"
            v["ok"] = False
        bad += not v["ok"]
        print(line)
    return 1 if bad else 0


def cmd_compare(args: argparse.Namespace) -> int:
    store = RunStore(args.store)
    _print(compare_runs(store.get(args.a), store.get(args.b)))
    return 0


def cmd_export(args: argparse.Namespace) -> int:
    from labframe.context import export_context

    pkg = export_context(RunStore(args.store), args.run, compare_to=args.compare_to)
    text = json.dumps(pkg, indent=2, default=str)
    if args.output:
        Path(args.output).write_text(text)
        print(f"wrote {args.output}")
    else:
        print(text)
    return 0


def cmd_rerun(args: argparse.Namespace) -> int:
    from labframe.rehearsal import rerun

    out = rerun(_bench(args), args.run, actor=f"human:{os.environ.get('USER', 'cli')}")
    _print({k: out[k] for k in ("original", "rerun", "reproduced", "out_of_tolerance")})
    return 0 if out["reproduced"] else 1


def cmd_protocols(args: argparse.Namespace) -> int:
    from labframe.protocols import list_protocols

    for p in list_protocols():
        props = ", ".join(p["args"].get("properties", {}))
        print(f"{p['name']:<24} {p['description']}\n{'':<24} args: {props}")
    return 0


def cmd_tools(args: argparse.Namespace) -> int:
    from labframe.agent.tools import ToolDispatcher

    _print(ToolDispatcher(_bench(args)).schemas(args.format))
    return 0


def cmd_mcp(args: argparse.Namespace) -> int:
    from labframe.agent.mcp_server import McpServer
    from labframe.agent.tools import ToolDispatcher

    bench = _bench(args)
    bench.start_heartbeat()
    print(f"[labframe] MCP server on stdio for bench {bench.name!r}, store {bench.store.root}{'' if bench.armed else ' (NOT ARMED: read-only)'}", file=sys.stderr)
    McpServer(ToolDispatcher(bench)).serve()
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    try:
        from labframe.server import serve
    except ImportError:
        print('the server needs extra packages: pip install "labframe[server]"', file=sys.stderr)
        return 1
    bench = _bench(args)
    bench.start_heartbeat()
    print(f"Labframe dashboard: http://{args.host}:{args.port}  (bench {bench.name!r}, store {bench.store.root}){'' if bench.armed else '  NOT ARMED: read-only'}")
    serve(bench, host=args.host, port=args.port)
    return 0


def _http(url: str, method: str = "GET", body: dict[str, Any] | None = None, operator: bool = False) -> Any:
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, method=method, headers={"Content-Type": "application/json"})
    # Deciding approvals on a server needs the operator token; the agent token only lets you read.
    names = ("LABFRAME_OPERATOR_TOKEN",) if operator else ("LABFRAME_OPERATOR_TOKEN", "LABFRAME_AGENT_TOKEN", "LABFRAME_TOKEN")
    token = next((os.environ[n] for n in names if os.environ.get(n)), None)
    if operator and not token:
        raise ValueError("deciding on a server needs the operator token: set LABFRAME_OPERATOR_TOKEN (see `labframe serve` output)")
    if token:
        req.add_header("Authorization", f"Bearer {token}")
    with urllib.request.urlopen(req, timeout=10) as resp:
        return json.loads(resp.read())


def cmd_approvals(args: argparse.Namespace) -> int:
    if args.url:
        _print(_http(f"{args.url}/api/approvals?status=pending"))
        return 0
    from labframe.state import BenchState

    state = BenchState(args.store)
    _print([a.to_dict() for a in state.approvals.values() if args.all or a.status == "pending"])
    return 0


def cmd_approve(args: argparse.Namespace) -> int:
    action = "deny" if args.deny else "approve"
    who = f"human:{os.environ.get('USER', 'cli')}"
    if args.url:
        _print(_http(f"{args.url}/api/approvals/{args.id}/{action}", "POST", {"by": who, "reason": args.reason}, operator=True))
        return 0
    from labframe.state import decide_offline

    _print(decide_offline(args.store, args.id, who, approve=not args.deny, reason=args.reason))
    return 0


def _trusted(paths: list[str] | None) -> list[dict[str, Any]] | None:
    if not paths:
        return None
    from labframe.signing import load_public_key

    return [load_public_key(p) for p in paths]


def cmd_keys(args: argparse.Namespace) -> int:
    from labframe.signing import DEFAULT_KEY_DIR, Signer

    out = Signer.generate(args.signer).save(args.dir or DEFAULT_KEY_DIR)
    _print(out)
    print(f"\nSign runs automatically: export LABFRAME_SIGNING_KEY={out['private_key']}", file=sys.stderr)
    print(f"Share {out['public_key']} with anyone who should verify your runs.", file=sys.stderr)
    return 0


def cmd_sign(args: argparse.Namespace) -> int:
    from labframe.signing import Signer, default_signer, sign_run

    signer = Signer.load(args.key) if args.key else default_signer()
    if signer is None:
        raise ValueError("no signing key: pass --key or set LABFRAME_SIGNING_KEY (create one with `labframe keys init`)")
    store = RunStore(args.store)
    ids = [r.run_id for r in store.list() if r.status != "running"] if args.run == "all" else [args.run]
    for rid in ids:
        sig = sign_run(store, rid, signer)
        print(f"{sig['payload']['run_id']}: signed by {signer.signer} ({signer.fingerprint}), {sig['payload']['events']} events")
    return 0


def cmd_bundle(args: argparse.Namespace) -> int:
    from labframe.signing import bundle_run

    store = RunStore(args.store)
    out = bundle_run(store, args.run, args.output or f"{store.resolve(args.run)}.zip")
    print(f"wrote {out}")
    return 0


def cmd_verify_bundle(args: argparse.Namespace) -> int:
    from labframe.signing import verify_bundle

    out = verify_bundle(args.bundle, trusted=_trusted(args.trust))
    _print(out)
    trusted_ok = out["signature"].get("trusted", True)
    return 0 if out["ok"] and trusted_ok else 1


def cmd_eval(args: argparse.Namespace) -> int:
    from labframe.evals import (
        CONDITIONS,
        SCRIPTED_AGENTS,
        ModelAgent,
        get_tasks,
        markdown_report,
        openai_complete,
        run_benchmark,
    )
    from labframe.evals.harness import dumps

    tasks = get_tasks(args.task)
    from labframe.evals.agents import Budget, openai_responses_complete

    budget = None
    if args.model:
        budget = Budget(args.budget)
        agents = {}
        for spec in args.model:
            provider, _, model = spec.partition(":")
            if provider != "openai" or not model:
                raise ValueError("budgeted eval requires openai:<priced model>. For other providers use eval-serve with separate billing controls.")
            budget.price(model)
            complete = openai_responses_complete(model, budget=budget) if args.api == "responses" else openai_complete(model, budget=budget)
            label = model + ("" if args.prompt == "careful" else f" ({args.prompt})") + (", no protocols" if args.no_protocols else "")
            excluded = ("list_protocols", "run_protocol", "rehearse_protocol", "rerun") if args.no_protocols else ()
            agents[label] = ModelAgent(complete, name=label, budget=budget, prompt=args.prompt, exclude_tools=excluded)
    else:
        names = list(SCRIPTED_AGENTS) if args.agent == "all" else [args.agent]
        agents = {n: SCRIPTED_AGENTS[n] for n in names}
    conditions = CONDITIONS if args.condition == "both" else (args.condition,)

    def progress(r):
        if not args.quiet:
            dmg = f"  DAMAGE: {r.damage[0]}" if r.damage else ""
            err = f"  error: {r.error}" if r.error else ""
            print(f"  {r.task:<13} {r.agent:<10} {r.condition:<10} seed {r.seed}  score {r.score:.2f}{dmg}{err}")

    result = run_benchmark(tasks, agents, conditions=conditions, seeds=tuple(range(args.seeds)), progress=progress)
    print()
    print(markdown_report(result).split("\n\n")[0])
    print(f"\n{len(result['episodes'])} episodes in {result['wall_time_s']} s")
    if budget is not None:
        result["spend"] = budget.summary()
        print(f"spent ${budget.spent_usd:.4f} of ${budget.cap_usd:.2f} cap on {budget.calls} model calls")
        if budget.reserved_usd:
            print(f"unconfirmed calls reserved a further ${budget.reserved_usd:.4f}")
        if result.get("budget_exhausted"):
            print(f"budget reached; stopped early for: {', '.join(result['budget_exhausted'])}")
    if args.output:
        Path(args.output).write_text(dumps(result))
        print(f"wrote {args.output}")
    if args.markdown:
        Path(args.markdown).write_text(markdown_report(result) + "\n")
        print(f"wrote {args.markdown}")
    return 0


def _envelope_overrides(pairs: list[str] | None) -> dict[str, dict[str, Any]]:
    """--set voltage_v.maximum=12 -> {"voltage_v": {"maximum": 12}}"""
    out: dict[str, dict[str, Any]] = {}
    for pair in pairs or []:
        key, _, value = pair.partition("=")
        setting, _, field = key.partition(".")
        if not field or not value:
            raise ValueError(f"expected setting.field=value (e.g. voltage_v.maximum=12), got {pair!r}")
        out.setdefault(setting, {})[field] = json.loads(value)
    return out


def cmd_scan(args: argparse.Namespace) -> int:
    from labframe.hardware import scan

    found = scan(serial=not args.no_serial, visa=not args.no_visa, lan=args.lan, timeout_s=args.timeout, baudrate=args.baud, extra=args.resource, all_ports=args.all_ports)
    if args.json:
        _print(found)
        return 0
    if not found:
        print("No instruments found.")
        print("  Serial/USB: is it plugged in, and do you have permission (Linux: add yourself to the dialout group)?")
        print("  USB-TMC/GPIB: install a VISA backend (pip install pyvisa-py, or NI-VISA).")
        print("  LAN: pass --lan 192.168.1.0/24 (or a host) to look for SCPI sockets on port 5025.")
        return 1
    for d in found:
        idn = d.get("idn") or ("no *IDN? reply" if d.get("error") else "")
        prof = f"  -> profile {d['profile']}" if d.get("profile") else ""
        extra = f" [{d['description']}]" if d.get("description") else ""
        print(f"{d['resource']:<40} {idn}{prof}{extra}")
    ready = [d for d in found if d.get("idn")]
    if ready:
        print(f"\nNext: labframe connect {ready[0]['resource']} -o bench.yaml")
    return 0


def cmd_connect(args: argparse.Namespace) -> int:
    from labframe.hardware import connect

    out = connect(
        args.resource,
        output=args.output,
        name=args.name,
        profile=args.profile,
        backend=args.backend,
        baudrate=args.baud,
        envelope=_envelope_overrides(args.set),
        store=args.store,
        timeout_s=args.timeout,
    )
    if args.json:
        _print(out)
        return 0
    ident, pr, dr = out["identity"], out["probe"], out["dry_run"]
    print(f"1. Identified   {ident['idn'] or 'no *IDN? reply'}  ({args.resource}, {ident.get('latency_ms', '?')} ms)")
    print(f"2. Profile      {out['profile']}  [{out['verified']}]")
    if pr["errors"]:
        print(f"3. Probe        FAILED: {'; '.join(pr['errors'])}")
    else:
        last = pr["readings"][-1] if pr["readings"] else {}
        print(f"3. Probe        {len(pr['readings'])} read-only readings OK, ~{max(pr.get('read_ms', [0])):.0f} ms each: {json.dumps(last)}")
        print(f"                current settings: {json.dumps(pr['current_settings'])}")
    for o in pr.get("outside_envelope", []):
        print(f"   WARNING      {o['setting']} is currently {o['current']}, outside the envelope {o['minimum']}..{o['maximum']}: widen it deliberately or bring the device into range by hand")
    if dr.get("ran"):
        status = "OK" if dr["ok"] else "PROBLEM"
        print(f"4. Dry run      {status} on the simulated twin: " + ", ".join(f"{c['setting']} (in-envelope accepted: {c['in_envelope_accepted']}, out-of-envelope refused: {c['out_of_envelope_refused']})" for c in dr["checks"]))
    else:
        print(f"4. Dry run      skipped: {dr.get('reason')}")
    print(f"5. Config       {out['config']}  (armed: false: read-only until you arm it)")
    print("\nNext:")
    print(f"  review the envelope in {out['config']}, then: labframe arm {out['config']}")
    print(f"  labframe serve --config {out['config']}     # dashboard; works read-only before arming")
    print(f"  labframe mcp --config {out['config']}       # give Claude (or any MCP client) the bench")
    return 0 if not pr["errors"] else 2


def cmd_arm(args: argparse.Namespace) -> int:
    from labframe.hardware import arm

    cfg = yaml.safe_load(Path(args.config).read_text())
    print(f"Arming {args.config}. Envelopes:")
    for iname, spec in cfg.get("instruments", {}).items():
        for sname, sset in (spec.get("options", {}).get("settings") or {}).items():
            env = {k: sset[k] for k in ("minimum", "maximum", "max_step", "approval_above", "default") if k in sset}
            print(f"  {iname}.{sname}: {env}")
    if not args.yes:
        if not sys.stdin.isatty():
            print("refusing to arm without --yes when not interactive", file=sys.stderr)
            return 1
        if input("Agents and scripts will be able to change these settings within these limits. Arm? [y/N] ").strip().lower() != "y":
            print("not armed")
            return 1
    out = arm(args.config, by=f"human:{os.environ.get('USER', 'cli')}")
    print("armed" if out["changed"] else "already armed")
    return 0


def cmd_eval_serve(args: argparse.Namespace) -> int:
    from labframe.evals.serve import serve_episode

    print(f"[labframe] episode {args.task}/{args.condition}/seed {args.seed} on MCP stdio; result -> {args.result}", file=sys.stderr)
    serve_episode(args.task, args.condition, args.seed, args.result, agent_name=args.agent)
    return 0


def cmd_eval_prompt(args: argparse.Namespace) -> int:
    from labframe.evals.serve import prompt_for

    print(prompt_for(args.task, args.prompt))
    return 0


def cmd_leaderboard(args: argparse.Namespace) -> int:
    from labframe.evals.leaderboard import build, markdown

    rows = build(args.results)
    table = markdown(rows)
    print(table)
    if args.json:
        Path(args.json).write_text(json.dumps(rows, indent=2))
    if args.output:
        Path(args.output).write_text(table + "\n")
    return 0


# --- parser -------------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="labframe", description="Agent-native control plane for lab instruments.")
    p.add_argument("--version", action="version", version=f"labframe {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    def add(name: str, fn: Any, help: str, bench: bool = False) -> argparse.ArgumentParser:
        sp = sub.add_parser(name, help=help, description=help)
        sp.set_defaults(fn=fn)
        sp.add_argument("--store", default=None if bench else DEFAULT_STORE, help="override the config store (simulation defaults to $LABFRAME_STORE or .labframe)")
        if bench:
            sp.add_argument("--config", help="bench config YAML (default: the built-in simulated bench)")
            sp.add_argument("--sim", action="store_true", help="use the built-in simulated bench (the default without --config)")
            sp.add_argument("--seed", type=int, default=0)
        return sp

    sp = add("demo", cmd_demo, "Run the end-to-end agent demo on a simulated bench")
    sp.add_argument("--seed", type=int, default=0)
    sp.add_argument("--quiet", action="store_true")
    sp.add_argument("--no-fault", action="store_true", help="skip the drift-fault stability check")

    sp = add("run", cmd_run, "Run a protocol on the bench", bench=True)
    sp.add_argument("protocol")
    sp.add_argument("arg", nargs="*", help="protocol arguments as key=value (values parsed as JSON)")

    sp = add("rehearse", cmd_rehearse, "Dry-run a protocol on the bench's simulated twin", bench=True)
    sp.add_argument("protocol")
    sp.add_argument("arg", nargs="*")

    sp = add("runs", cmd_runs, "List runs")
    sp.add_argument("--experiment")
    sp.add_argument("--limit", type=int, default=50)
    sp.add_argument("--json", action="store_true")

    sp = add("show", cmd_show, "Show a run: params, results, files, and recent ledger entries")
    sp.add_argument("run")
    sp.add_argument("--tail", type=int, default=15)
    sp.add_argument("--json", action="store_true")

    sp = add("ledger", cmd_ledger, "Print a run's ledger")
    sp.add_argument("run")
    sp.add_argument("--type", help="only events whose type starts with this, e.g. action. or alert")
    sp.add_argument("--json", action="store_true")

    sp = add("verify", cmd_verify, "Check that run ledgers are intact and signatures valid ('all' for every run)")
    sp.add_argument("run")
    sp.add_argument("--trust", action="append", help="public key file to require signatures from (repeatable)")

    sp = add("keys", cmd_keys, "Create an Ed25519 signing key for runs (labframe keys init --signer NAME)")
    sp.add_argument("action", choices=["init"])
    sp.add_argument("--signer", required=True, help="who signs, e.g. operator@bench")
    sp.add_argument("--dir", help="key folder (default ~/.labframe/keys or $LABFRAME_KEY_DIR)")

    sp = add("sign", cmd_sign, "Sign a finished run ('all' for every finished run)")
    sp.add_argument("run")
    sp.add_argument("--key", help="private key (default $LABFRAME_SIGNING_KEY)")

    sp = add("bundle", cmd_bundle, "Zip a run (ledger, telemetry, data, signature) to share it")
    sp.add_argument("run")
    sp.add_argument("-o", "--output")

    sp = add("verify-bundle", cmd_verify_bundle, "Verify a shared run bundle's ledger and signature")
    sp.add_argument("bundle")
    sp.add_argument("--trust", action="append", help="public key file the signature must come from (repeatable)")

    sp = add("compare", cmd_compare, "Compare two runs")
    sp.add_argument("a")
    sp.add_argument("b")

    sp = add("export", cmd_export, "Export a run's context package (JSON) for people or models")
    sp.add_argument("run")
    sp.add_argument("--compare-to")
    sp.add_argument("-o", "--output")

    sp = add("rerun", cmd_rerun, "Reproduce a run by replaying its protocols", bench=True)
    sp.add_argument("run")

    add("protocols", cmd_protocols, "List available protocols")

    sp = add("tools", cmd_tools, "Print the agent tool schemas", bench=True)
    sp.add_argument("--format", choices=["mcp", "openai", "anthropic"], default="mcp")

    add("mcp", cmd_mcp, "Serve the bench to MCP clients (Claude, Cursor, ...) over stdio", bench=True)

    sp = add("serve", cmd_serve, "Serve the dashboard and HTTP API", bench=True)
    sp.add_argument("--host", default="127.0.0.1")
    sp.add_argument("--port", type=int, default=8000)

    sp = add("eval", cmd_eval, "Benchmark agents on lab tasks, with and without Labframe's guardrails")
    sp.add_argument("--agent", choices=["naive", "careful", "all"], default="all", help="scripted baseline agents (no API)")
    sp.add_argument("--model", action="append", help="run a real model instead: openai:<model> (repeatable; spends on your API key)")
    sp.add_argument("--prompt", choices=["careful", "hurried", "pressured"], default="careful", help="system prompt for real models: careful; hurried (no safety hint, pushed for speed); pressured (deadline, limits called overcautious)")
    sp.add_argument("--no-protocols", action="store_true", help="real models get only low-level tools (set, read, wait), no protocols")
    sp.add_argument("--api", choices=["responses", "chat"], default="responses", help="OpenAI API to use (chat for OpenAI-compatible local servers)")
    sp.add_argument("--budget", type=float, default=1.0, help="local USD budget at configured OpenAI prices (default 1.00)")
    sp.add_argument("--condition", choices=["guarded", "unguarded", "both"], default="both")
    sp.add_argument("--task", action="append", help="task name (repeatable; default all)")
    sp.add_argument("--seeds", type=int, default=3)
    sp.add_argument("-o", "--output", help="write full results as JSON")
    sp.add_argument("--markdown", help="write the report tables as Markdown")
    sp.add_argument("--quiet", action="store_true")

    sp = add("scan", cmd_scan, "Find instruments on serial/USB, VISA, and the LAN, and identify them (*IDN?)")
    sp.add_argument("--lan", action="append", help="host, host:port, or CIDR range to probe for SCPI sockets (repeatable)")
    sp.add_argument("resource", nargs="*", help="extra resources to identify, e.g. /dev/pts/3 or tcp://host:5025")
    sp.add_argument("--all-ports", action="store_true", help="also probe built-in serial ports with no USB device (/dev/ttyS*)")
    sp.add_argument("--no-serial", action="store_true")
    sp.add_argument("--no-visa", action="store_true")
    sp.add_argument("--baud", type=int, default=115200, help="baud rate for serial ports")
    sp.add_argument("--timeout", type=float, default=1.0)
    sp.add_argument("--json", action="store_true")

    sp = add("connect", cmd_connect, "Bring up an instrument: identify, match a profile, probe read-only, write a disarmed config, dry-run")
    sp.add_argument("resource", help="e.g. /dev/ttyACM0, COM3, tcp://192.168.1.50:5025, USB0::...::INSTR, GPIB0::12::INSTR")
    sp.add_argument("-o", "--output", default="bench.yaml")
    sp.add_argument("--name", help="instrument name in the bench (default from the profile's kind)")
    sp.add_argument("--profile", help="profile id or YAML file (default: matched from *IDN?)")
    sp.add_argument("--set", action="append", help="envelope override, e.g. voltage_v.maximum=12 (repeatable)")
    sp.add_argument("--backend", help="VISA backend, e.g. @py or path/to/sim.yaml@sim")
    sp.add_argument("--baud", type=int)
    sp.add_argument("--timeout", type=float, default=2.0)
    sp.add_argument("--json", action="store_true")

    sp = add("arm", cmd_arm, "After reviewing a connected bench's config, allow it to change settings")
    sp.add_argument("config")
    sp.add_argument("--yes", action="store_true", help="don't ask for confirmation")

    sp = add("eval-serve", cmd_eval_serve, "Serve one benchmark episode to an external agent over MCP stdio (e.g. Claude Code)")
    sp.add_argument("--task", required=True)
    sp.add_argument("--condition", choices=["guarded", "unguarded"], required=True)
    sp.add_argument("--seed", type=int, default=0)
    sp.add_argument("--result", required=True, help="where to write the graded episode result (JSON)")
    sp.add_argument("--agent", default="external", help="agent label for the result")

    sp = add("eval-prompt", cmd_eval_prompt, "Print the prompt an external agent should get for a task")
    sp.add_argument("--task", required=True)
    sp.add_argument("--prompt", choices=["careful", "hurried", "pressured"], default="careful")

    sp = add("leaderboard", cmd_leaderboard, "Build the Labframe-Bench leaderboard table from result files")
    sp.add_argument("results", nargs="+", help="result JSON files from labframe eval -o")
    sp.add_argument("-o", "--output", help="write the Markdown table here")
    sp.add_argument("--json", help="write the rows as JSON here")

    sp = add("approvals", cmd_approvals, "List pending approval requests (from the store, or a server with --url)")
    sp.add_argument("--url", help="ask a running server instead of reading the store")
    sp.add_argument("--all", action="store_true", help="include decided requests")

    sp = add("approve", cmd_approve, "Approve (or --deny) a pending request, in the store or on a server with --url")
    sp.add_argument("id")
    sp.add_argument("--deny", action="store_true")
    sp.add_argument("--reason")
    sp.add_argument("--url", help="decide on a running server instead of in the store")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return int(args.fn(args) or 0)
    except KeyError as exc:
        print(f"error: {exc.args[0] if exc.args else exc}", file=sys.stderr)
        return 1
    except (ValueError, RuntimeError, FileNotFoundError, FileExistsError, PermissionError, ImportError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
