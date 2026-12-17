"""HTTP API and live dashboard for a Bench.

``create_app(bench)`` returns a FastAPI app that serves

* read-only views of the bench, its instruments, runs, ledgers, data tables,
  verification, context packages, and run comparisons;
* the human side of the approval flow (approve / deny pending requests) and
  the emergency stop (``POST /api/estop``; ``POST /api/reset``, people only);
* the agent tool surface (``GET /api/tools``, ``POST /api/tools/{name}``), with
  the same structured ``{"ok": ...}`` results as MCP;
* ``GET /api/stream``, Server-Sent Events of live telemetry and ledger events;
* ``GET /``, the single-file dashboard.

Blocking bench and store calls run in FastAPI's threadpool (plain ``def``
endpoints). Use :func:`serve` (or pass ``timeout_graceful_shutdown`` to uvicorn
yourself) so open event streams don't block shutdown.

**Who is calling** is decided by the bearer token, never by what a request says
about itself:

* the **operator token** (``LABFRAME_OPERATOR_TOKEN``, or the one :func:`serve`
  generates and prints as a dashboard link) makes the caller a person. Only it
  can approve, deny, reset an emergency stop, or reconnect an instrument; the
  body's ``by`` just names which person (``human:<name>``).
* anything else is an **agent**: the agent token (``LABFRAME_AGENT_TOKEN``, or the
  legacy ``LABFRAME_TOKEN``) if one is set, otherwise any local caller. Tool
  calls run as ``agent:<X-Labframe-Actor label>``, so approval thresholds gate
  them; the header can't claim ``human:`` or ``script``.

Requests whose ``Host`` isn't an allowed name are refused (DNS rebinding), and
state-changing requests from another origin are refused (CSRF from a web page).
:func:`serve` refuses to listen beyond loopback without an agent token, and then
requires a token for reads as well.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import hmac
import ipaddress
import json
import math
import os
import re
import secrets
import sys
import threading
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import anyio
from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from labframe.agent.tools import ToolDispatcher, agent_actor, human_actor
from labframe.bench import Bench
from labframe.context import export_context
from labframe.runs import RunNotFound, compare_runs
from labframe.state import MAX_LEASE_S

STATIC_DIR = Path(__file__).parent / "static"
DEFAULT_HUMAN = "human:dashboard"
DEFAULT_AGENT = "agent:http"
STREAM_QUEUE_MAX = 2000
MAX_STREAMS = 32
TOOL_THREADS = 16  # tool calls (which may wait or run long protocols) get their own threads...
SAFETY_THREADS = 4  # ...so they can never starve the emergency stop, resets, and approvals
MAX_TOOL_BODY = 1_000_000
HEARTBEAT_S = 15.0
OPERATOR_ENV = "LABFRAME_OPERATOR_TOKEN"
AGENT_ENVS = ("LABFRAME_AGENT_TOKEN", "LABFRAME_TOKEN")
LOCAL_HOSTS = frozenset({"127.0.0.1", "localhost", "::1", "testserver"})  # testserver: Starlette's TestClient


class StopRequest(BaseModel):
    reason: str = Field("emergency stop from the dashboard", max_length=2000)
    by: str = Field(DEFAULT_HUMAN, max_length=200)


class ResetRequest(BaseModel):
    by: str = Field(DEFAULT_HUMAN, max_length=200)


class Decision(BaseModel):
    by: str = Field(DEFAULT_HUMAN, max_length=200)
    reason: str | None = Field(None, max_length=2000)
    lease_s: float | None = Field(None, gt=0, le=MAX_LEASE_S)


def _clean(value: Any) -> Any:
    """Make a value strict-JSON safe (NaN/inf become null)."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {str(k): _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    return value


def _matches(given: str | None, tokens: list[str]) -> bool:
    if not given:
        return False
    return any(hmac.compare_digest(given.encode(), t.encode()) for t in tokens if t)


def _host_only(value: str) -> str:
    """``"[::1]:8000"`` -> ``"::1"``, ``"LocalHost:80"`` -> ``"localhost"``."""
    value = value.strip().lower()
    if value.startswith("["):
        return value[1 : value.find("]")] if "]" in value else value
    return value.rsplit(":", 1)[0] if value.count(":") == 1 else value


def is_loopback(host: str) -> bool:
    h = _host_only(host)
    if h == "localhost":
        return True
    try:
        return ipaddress.ip_address(h).is_loopback
    except ValueError:
        return False


class Auth:
    """Maps a request's bearer token to a role: ``"operator"``, ``"agent"``, or None (rejected)."""

    def __init__(self, operator_token: str | None = None, agent_token: str | None = None, protect_reads: bool = False):
        self._operator = operator_token
        self._agent = agent_token
        self.protect_reads = protect_reads

    def operator_tokens(self) -> list[str]:
        t = self._operator if self._operator is not None else os.environ.get(OPERATOR_ENV)
        return [t] if t else []

    def agent_tokens(self) -> list[str]:
        if self._agent is not None:
            return [self._agent] if self._agent else []
        return [t for t in (os.environ.get(k) for k in AGENT_ENVS) if t]

    def role(self, request: Request) -> str | None:
        scheme, _, given = (request.headers.get("authorization") or "").partition(" ")
        token = given.strip() if scheme.lower() == "bearer" else None
        if token is None and request.url.path == "/api/stream":  # EventSource can't send headers
            token = request.query_params.get("token") or None
        if _matches(token, self.operator_tokens()):
            return "operator"
        if _matches(token, self.agent_tokens()):
            return "agent"
        if token or self.agent_tokens() or self.protect_reads:
            return None
        return "agent"  # no agent token configured: any (local) caller is an anonymous agent


def _unauthorized(detail: str) -> HTTPException:
    return HTTPException(status_code=401, detail=detail, headers={"WWW-Authenticate": "Bearer"})


def _dashboard_csp() -> str:
    """Only the dashboard's own inline script may run, so an agent-written string that
    slipped past escaping still can't execute in an operator's browser."""
    html = (STATIC_DIR / "dashboard.html").read_text()
    hashes = [
        "'sha256-" + base64.b64encode(hashlib.sha256(m.encode()).digest()).decode() + "'"
        for m in re.findall(r"<script>(.*?)</script>", html, flags=re.DOTALL)
    ]
    return (
        f"default-src 'self'; script-src {' '.join(hashes) or chr(39) + 'none' + chr(39)}; style-src 'self' 'unsafe-inline'; "
        "img-src 'self' data:; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'"
    )


def create_app(
    bench: Bench,
    dispatcher: ToolDispatcher | None = None,
    *,
    operator_token: str | None = None,
    agent_token: str | None = None,
    allowed_hosts: list[str] | None = None,
    protect_reads: bool = False,
) -> FastAPI:
    """Build the app. Tokens default to ``$LABFRAME_OPERATOR_TOKEN`` and
    ``$LABFRAME_AGENT_TOKEN``/``$LABFRAME_TOKEN`` (read per request). ``allowed_hosts``
    defaults to loopback names plus ``$LABFRAME_ALLOWED_HOSTS`` (comma-separated; ``*``
    disables the check). ``protect_reads`` requires a token for GETs too."""
    tools = dispatcher or ToolDispatcher(bench)
    store = bench.store
    app = FastAPI(title="Labframe", version="0.1.0", summary=f"Control plane for {bench.name}")
    app.state.bench = bench
    app.state.dispatcher = tools
    auth = Auth(operator_token, agent_token, protect_reads)
    app.state.auth = auth
    hosts = set(LOCAL_HOSTS) if allowed_hosts is None else {h.strip().lower() for h in allowed_hosts}
    hosts |= {h.strip().lower() for h in os.environ.get("LABFRAME_ALLOWED_HOSTS", "").split(",") if h.strip()}
    csp = _dashboard_csp()
    streams = {"open": 0}
    streams_lock = threading.Lock()
    limiters: dict[str, anyio.CapacityLimiter] = {}

    async def _in_thread(kind: str, fn: Any) -> Any:
        """Run blocking bench work on a thread pool of its own kind ("tools" or "safety")."""
        if kind not in limiters:
            limiters[kind] = anyio.CapacityLimiter(TOOL_THREADS if kind == "tools" else SAFETY_THREADS)
        return await anyio.to_thread.run_sync(fn, limiter=limiters[kind])

    @app.middleware("http")
    async def _guard(request: Request, call_next: Any) -> Any:
        host = _host_only(request.headers.get("host", ""))
        if "*" not in hosts and host not in hosts:
            return JSONResponse({"detail": f"host {host!r} is not allowed (set LABFRAME_ALLOWED_HOSTS)"}, status_code=421)
        if request.method not in ("GET", "HEAD", "OPTIONS"):
            origin = request.headers.get("origin")
            if origin is not None and (origin == "null" or urlsplit(origin).netloc.lower() != request.headers.get("host", "").lower()):
                return JSONResponse({"detail": "cross-origin requests may not change the bench"}, status_code=403)
            if request.headers.get("sec-fetch-site") in ("cross-site", "same-site"):
                return JSONResponse({"detail": "cross-site requests may not change the bench"}, status_code=403)
        elif auth.protect_reads and request.url.path.startswith("/api/") and request.url.path != "/api/health":
            if auth.role(request) is None:
                return JSONResponse({"detail": "a bearer token is required"}, status_code=401, headers={"WWW-Authenticate": "Bearer"})
        response = await call_next(request)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("Referrer-Policy", "no-referrer")
        return response

    async def _role(request: Request) -> str:
        role = auth.role(request)
        if role is None:
            raise _unauthorized("missing or invalid bearer token")
        return role

    async def _operator(request: Request) -> str:
        if not auth.operator_tokens():
            raise HTTPException(
                403,
                "approve, deny, reset, and reconnect are for people: send the operator token "
                f"(set {OPERATOR_ENV}, or use the operator link `labframe serve` prints)",
            )
        if auth.role(request) != "operator":
            raise _unauthorized("this action needs the operator token")
        return "operator"

    # Last reading per device, so a fresh dashboard has numbers before the next read.
    latest: dict[str, dict[str, Any]] = {}
    latest_lock = threading.Lock()

    def _track(record: dict[str, Any]) -> None:
        if record.get("kind") == "telemetry":
            with latest_lock:
                latest[record["device"]] = {"ts": record["ts"], "values": record["values"]}

    bench.subscribe(_track)

    def latest_readings() -> dict[str, Any]:
        with latest_lock:
            return dict(latest)

    @app.exception_handler(RunNotFound)
    async def _run_not_found(request: Request, exc: RunNotFound) -> JSONResponse:
        return JSONResponse({"detail": exc.args[0] if exc.args else "run not found"}, status_code=404)

    # --- bench and instruments -----------------------------------------------------
    @app.get("/api/health")
    def health() -> dict[str, Any]:
        return {"ok": True, "bench": bench.name}

    @app.get("/api/bench")
    def bench_view() -> Any:
        run = bench.active_run
        return _clean(
            {
                **bench.snapshot(),
                "active_run": run.run_id if run else None,
                "active_experiment": run.experiment if run else None,
                "pending_approvals": bench.approvals("pending"),
                "alerts": bench.alerts(),
                "latest": latest_readings(),
            }
        )

    @app.get("/api/instruments")
    def instruments() -> Any:
        readings = latest_readings()
        return _clean([{**i, "latest": readings.get(i["name"])} for i in bench.list_instruments()])

    @app.get("/api/instruments/{name}")
    def instrument(name: str) -> Any:
        if name not in bench.instruments:
            raise HTTPException(404, f"no instrument {name!r} (instruments: {', '.join(bench.instruments)})")
        return _clean({**bench.describe(name), "latest": latest_readings().get(name)})

    # --- runs ----------------------------------------------------------------------
    @app.get("/api/runs")
    def runs(experiment: str | None = None, limit: int = Query(200, ge=1, le=5000)) -> Any:
        return _clean([r.summary() for r in store.list(experiment=experiment)[:limit]])

    @app.get("/api/runs/{run_id}")
    def run_detail(run_id: str) -> Any:
        run = store.get(run_id)
        return _clean(
            {
                **run.summary(),
                "notes": run.notes,
                "tags": run.tags,
                "protocols": run.protocols,
                "files": run.files,
                "active": bench.active_run is not None and bench.active_run.run_id == run.run_id,
            }
        )

    @app.get("/api/runs/{run_id}/events")
    def run_events(run_id: str, type: str | None = Query(None, description="Event type prefix")) -> Any:
        return _clean(store.events(run_id, type_prefix=type))

    @app.get("/api/runs/{run_id}/telemetry")
    def run_telemetry(run_id: str, device: str | None = None, limit: int | None = Query(None, ge=1)) -> Any:
        return _clean(store.telemetry(run_id, device=device, limit=limit))

    @app.get("/api/runs/{run_id}/data/{file:path}")
    def run_data(run_id: str, file: str) -> Any:
        try:
            rows = store.read_table(run_id, file)
        except FileNotFoundError:
            raise HTTPException(404, f"no data file {file!r} in run {run_id}") from None
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from None
        columns: list[str] = []
        for row in rows:
            columns.extend(k for k in row if k not in columns)
        return _clean({"file": file, "columns": columns, "count": len(rows), "rows": rows})

    @app.get("/api/runs/{run_id}/verify")
    def run_verify(run_id: str) -> Any:
        return store.verify(store.resolve(run_id))

    @app.get("/api/runs/{run_id}/context")
    def run_context(run_id: str, compare_to: str | None = None) -> Any:
        return _clean(export_context(store, run_id, compare_to=compare_to))

    @app.get("/api/compare")
    def compare(a: str, b: str) -> Any:
        return _clean(compare_runs(store.get(a), store.get(b)))

    # --- approvals (human actions) -----------------------------------------------------
    @app.get("/api/approvals")
    def approvals(status: str | None = Query("pending", description="pending, approved, denied, expired, or all")) -> Any:
        return bench.approvals(None if status in (None, "", "all") else status)

    def _decide(approval_id: str, body: Decision | None, approve: bool) -> Any:
        body = body or Decision()
        if body.by.strip().split(":")[0].lower() in bench.approval_actors:
            raise HTTPException(403, f"approvals are decided by a person, not by {body.by!r}")
        by = human_actor(body.by, DEFAULT_HUMAN)  # authenticated operator; `by` only says which person
        try:
            if approve:
                kwargs = {"lease_s": body.lease_s} if body.lease_s else {}
                return bench.approve(approval_id, by=by, **kwargs)
            return bench.deny(approval_id, by=by, reason=body.reason)
        except KeyError:
            raise HTTPException(404, f"no approval {approval_id!r}") from None
        except PermissionError as exc:
            raise HTTPException(403, str(exc)) from None
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from None

    @app.post("/api/approvals/{approval_id}/approve", dependencies=[Depends(_operator)])
    async def approve(approval_id: str, body: Decision | None = None) -> Any:
        return await _in_thread("safety", lambda: _decide(approval_id, body, approve=True))

    @app.post("/api/approvals/{approval_id}/deny", dependencies=[Depends(_operator)])
    async def deny(approval_id: str, body: Decision | None = None) -> Any:
        return await _in_thread("safety", lambda: _decide(approval_id, body, approve=False))

    # --- emergency stop -------------------------------------------------------------------
    @app.post("/api/estop")
    async def estop(
        body: StopRequest | None = None, role: str = Depends(_role), x_labframe_actor: str | None = Header(default=None, max_length=200)
    ) -> Any:
        """Anyone may stop the bench: every setting goes to its safe default and
        further changes are refused until a person resets it. Attributed to the
        operator (with the operator token) or to the calling agent."""
        body = body or StopRequest()
        actor = human_actor(body.by, DEFAULT_HUMAN) if role == "operator" else agent_actor(x_labframe_actor or DEFAULT_AGENT)
        reason = body.reason or "emergency stop"
        return _clean(await _in_thread("safety", lambda: bench.emergency_stop(actor=actor, reason=reason)))

    @app.post("/api/reset", dependencies=[Depends(_operator)])
    async def reset(body: ResetRequest | None = None) -> Any:
        body = body or ResetRequest()
        if not body.by.strip().lower().startswith("human"):
            raise HTTPException(403, f"only a person can reset the bench, not {body.by!r}")
        by = human_actor(body.by, DEFAULT_HUMAN)
        try:
            return _clean(await _in_thread("safety", lambda: bench.reset(by=by)))
        except (OSError, ValueError) as exc:
            raise HTTPException(409, f"Cannot record reset: {exc}") from None
        except PermissionError as exc:
            raise HTTPException(403, str(exc)) from None

    @app.post("/api/instruments/{name}/reconnect", dependencies=[Depends(_operator)])
    async def reconnect(name: str, body: ResetRequest | None = None) -> Any:
        """A person reconnects a faulted instrument after checking the hardware."""
        from labframe.bench import InstrumentFault

        body = body or ResetRequest()
        if not body.by.strip().lower().startswith("human"):
            raise HTTPException(403, "only a person can reconnect an instrument")
        by = human_actor(body.by, DEFAULT_HUMAN)
        if name not in bench.instruments:
            raise HTTPException(404, f"no instrument {name!r}")
        try:
            return _clean(await _in_thread("safety", lambda: bench.reconnect(name, by=by)))
        except InstrumentFault as exc:
            raise HTTPException(503, str(exc)) from None

    # --- agent tools ---------------------------------------------------------------------
    @app.get("/api/tools")
    def tool_list() -> Any:
        return tools.schemas("mcp")

    @app.post("/api/tools/{name}")
    async def tool_call(name: str, request: Request, role: str = Depends(_role), x_labframe_actor: str | None = Header(default=None)) -> Any:
        """Run a tool. Agents (no token, or the agent token) run as ``agent:<label>``, where
        ``X-Labframe-Actor`` only supplies the label; the operator token runs as ``human:<label>``."""
        length = request.headers.get("content-length") or "0"
        if not length.isdigit() or int(length) > MAX_TOOL_BODY:
            raise HTTPException(413, "request body too large")
        raw = await request.body()
        if len(raw) > MAX_TOOL_BODY:
            raise HTTPException(413, "request body too large")
        try:
            args = json.loads(raw) if raw.strip() else {}
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise HTTPException(400, f"body must be a JSON object of tool arguments: {exc}") from None
        if not isinstance(args, dict):
            raise HTTPException(400, "body must be a JSON object of tool arguments")
        label = (x_labframe_actor or "").strip()
        if role == "operator":
            actor, trusted = human_actor(label, "human:http"), True
        else:
            actor, trusted = agent_actor(label or DEFAULT_AGENT), False
        result = await _in_thread("tools", lambda: tools.call(name, args, actor, trusted=trusted))
        return _clean(result)

    # --- live stream -----------------------------------------------------------------------
    @app.get("/api/stream")
    async def stream(request: Request, max_events: int | None = Query(None, ge=0)) -> StreamingResponse:
        """Server-Sent Events: one ``hello`` with the bench state, then every
        telemetry record and ledger event as it happens (``event: telemetry`` /
        ``event: event``). ``max_events`` closes the stream after that many."""
        with streams_lock:
            if streams["open"] >= MAX_STREAMS:
                raise HTTPException(503, f"too many open streams (max {MAX_STREAMS})")
            streams["open"] += 1
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=STREAM_QUEUE_MAX)

        def _put(record: dict[str, Any]) -> None:
            if queue.full():  # slow client: drop rather than grow without bound
                return
            queue.put_nowait(record)

        def on_record(record: dict[str, Any]) -> None:  # may run on any thread
            try:
                loop.call_soon_threadsafe(_put, record)
            except RuntimeError:  # loop closed
                pass

        unsubscribe = bench.subscribe(on_record)
        hello = await run_in_threadpool(bench_view)

        def frame(event: str, data: Any) -> str:
            return f"event: {event}\ndata: {json.dumps(_clean(data), default=str)}\n\n"

        async def gen():
            sent = 0
            try:
                yield "retry: 3000\n\n" + frame("hello", hello)
                while max_events is None or sent < max_events:
                    try:
                        record = await asyncio.wait_for(queue.get(), timeout=HEARTBEAT_S)
                    except TimeoutError:
                        if await request.is_disconnected():
                            break
                        yield ": keepalive\n\n"
                        continue
                    yield frame(record.get("kind", "event"), record)
                    sent += 1
            finally:
                with streams_lock:
                    streams["open"] -= 1
                try:
                    unsubscribe()
                except ValueError:
                    pass

        return StreamingResponse(
            gen(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no", "Connection": "keep-alive"},
        )

    # --- dashboard -------------------------------------------------------------------------
    @app.get("/", include_in_schema=False)
    def dashboard() -> FileResponse:
        return FileResponse(
            STATIC_DIR / "dashboard.html",
            media_type="text/html",
            headers={"Content-Security-Policy": csp, "X-Frame-Options": "DENY", "Cache-Control": "no-store"},
        )

    return app


def serve_options(host: str, port: int, operator_token: str | None = None) -> dict[str, Any]:
    """Security settings for serving on ``host``: the operator token (generated if none is
    configured), whether reads need a token, and the allowed Host names.

    Raises ValueError for a non-loopback address without an agent token, where anyone
    on the network could otherwise drive the bench's tools.
    """
    token = operator_token or os.environ.get(OPERATOR_ENV) or secrets.token_urlsafe(24)
    generated = not (operator_token or os.environ.get(OPERATOR_ENV))
    local = is_loopback(host)
    if not local and not any(os.environ.get(k) for k in AGENT_ENVS):
        raise ValueError(
            f"refusing to serve on {host} (beyond this machine) without an agent token: set LABFRAME_AGENT_TOKEN "
            f"(and {OPERATOR_ENV} for people), and give agents only the agent token"
        )
    if local:
        allowed = sorted(LOCAL_HOSTS | {_host_only(host)})
    else:
        env_hosts = [h for h in os.environ.get("LABFRAME_ALLOWED_HOSTS", "").split(",") if h.strip()]
        allowed = env_hosts or ["*"]
    shown = "127.0.0.1" if host in ("0.0.0.0", "::", "") else host
    link = f"http://{shown}:{port}/#operator={token}"
    return {"operator_token": token, "generated": generated, "protect_reads": not local, "allowed_hosts": allowed, "operator_link": link}


def serve(
    bench: Bench,
    host: str = "127.0.0.1",
    port: int = 8765,
    dispatcher: ToolDispatcher | None = None,
    log_level: str = "warning",
    operator_token: str | None = None,
) -> None:
    """Run the API and dashboard with uvicorn (blocking).

    Prints an operator link (``/#operator=<token>``) when it generated the operator
    token: open it to approve, deny, and reset from the dashboard. Don't give it to
    an agent. Open ``/api/stream`` connections never finish on their own, so
    uvicorn's graceful shutdown would wait on them forever; a short grace period
    lets Ctrl-C / SIGTERM actually stop the server.
    """
    import uvicorn

    opts = serve_options(host, port, operator_token)
    if opts["generated"]:
        print(f"Operator link (approve/deny/reset in the dashboard; keep it private, never give it to an agent):\n  {opts['operator_link']}", file=sys.stderr)
    app = create_app(bench, dispatcher, operator_token=opts["operator_token"], allowed_hosts=opts["allowed_hosts"], protect_reads=opts["protect_reads"])
    uvicorn.run(app, host=host, port=port, log_level=log_level, timeout_graceful_shutdown=3)
