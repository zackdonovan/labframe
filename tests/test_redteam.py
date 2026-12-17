"""Red-team tests: ways an agent or a script tried to get around Labframe.

Each test reproduces one finding from docs/threat-model.md and checks the fix.
Remote surfaces (HTTP, MCP) must derive identity from the transport; Python
in-process callers are trusted code and keep naming themselves.
"""

import json
import re
from pathlib import Path

import numpy as np
import pytest

from labframe import Bench, SafetyError
from labframe.agent.mcp_server import McpServer
from labframe.agent.tools import ToolDispatcher, agent_actor
from labframe.bench import ApprovalRequired, Interlock
from labframe.instruments import Channel, Instrument, Setting
from labframe.ledger import canonical, event_hash
from labframe.runs import RunNotFound
from labframe.state import BenchState, decide_offline

fastapi = pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from labframe import server as server_mod  # noqa: E402
from labframe.server import create_app, serve_options  # noqa: E402

OP = {"Authorization": "Bearer op-token"}
HIGH = {"name": "smu", "setting": "voltage_v", "value": 0.95, "reason": "x"}  # above approval_above=0.85


@pytest.fixture
def bench(tmp_path):
    return Bench.simulated(store=tmp_path / "store")


@pytest.fixture
def client(bench, monkeypatch):
    for k in ("LABFRAME_TOKEN", "LABFRAME_AGENT_TOKEN", "LABFRAME_OPERATOR_TOKEN", "LABFRAME_ALLOWED_HOSTS"):
        monkeypatch.delenv(k, raising=False)
    with TestClient(create_app(bench, operator_token="op-token")) as c:
        yield c


def _voltage(bench):
    return bench.instrument("smu").current_settings()["voltage_v"]


# --- identity: HTTP ----------------------------------------------------------------------


@pytest.mark.parametrize("claimed", ["human:zack", "script", "Agent:x", "system", "zack", " human:x"])
def test_http_actor_header_cannot_claim_a_person(client, bench, claimed):
    out = client.post("/api/tools/set_instrument", json=HIGH, headers={"X-Labframe-Actor": claimed}).json()
    assert out["ok"] is False and out["error_type"] == "approval_required"
    assert out["approval"]["actor"].startswith("agent:")
    assert _voltage(bench) == 0.0


def test_http_operator_actions_need_operator_token(client, bench):
    apr = client.post("/api/tools/set_instrument", json=HIGH).json()["approval"]["id"]
    # an agent (no token) can't approve, deny, reset, or reconnect, whatever `by` says
    for path in (f"/api/approvals/{apr}/approve", f"/api/approvals/{apr}/deny", "/api/reset", "/api/instruments/smu/reconnect"):
        assert client.post(path, json={"by": "human:zack"}).status_code == 401
    assert bench.approvals("pending")[0]["id"] == apr
    ok = client.post(f"/api/approvals/{apr}/approve", json={"by": "zack"}, headers=OP).json()
    assert ok["status"] == "approved" and ok["decided_by"] == "human:zack"


def test_agent_token_is_not_an_operator_token(bench, monkeypatch):
    monkeypatch.setenv("LABFRAME_TOKEN", "agent-token")  # legacy single token = agent level
    monkeypatch.delenv("LABFRAME_OPERATOR_TOKEN", raising=False)
    c = TestClient(create_app(bench))
    agent = {"Authorization": "Bearer agent-token"}
    apr = c.post("/api/tools/set_instrument", json=HIGH, headers=agent).json()["approval"]["id"]
    r = c.post(f"/api/approvals/{apr}/approve", headers=agent)
    assert r.status_code == 403 and "operator" in r.json()["detail"]  # no operator token configured at all
    assert c.post("/api/tools/list_instruments", json={}).status_code == 401  # tools need the agent token
    monkeypatch.setenv("LABFRAME_OPERATOR_TOKEN", "op-token")
    assert c.post(f"/api/approvals/{apr}/approve", headers=agent).status_code == 401
    assert c.post(f"/api/approvals/{apr}/approve", headers=OP).status_code == 200


def test_operator_token_tool_calls_run_as_a_person(client, bench):
    out = client.post("/api/tools/set_instrument", json=HIGH, headers={**OP, "X-Labframe-Actor": "zack"}).json()
    assert out["ok"] is True and _voltage(bench) == 0.95


def test_estop_attribution_comes_from_the_token(client, bench):
    r = client.post("/api/estop", json={"by": "human:zack", "reason": "agent says smoke"}).json()
    assert r["by"] == "agent:http"  # no operator token: the caller is an agent, whatever `by` says
    assert client.post("/api/reset", json={"by": "human:zack"}).status_code == 401
    assert bench.stopped is not None


# --- browsers: CSRF, DNS rebinding, XSS ---------------------------------------------------------


def test_cross_origin_posts_refused(client, bench):
    bench.emergency_stop(actor="agent:x")
    evil = {"Origin": "http://evil.example", "Content-Type": "text/plain"}
    assert client.post("/api/reset", headers={**evil, **OP}).status_code == 403
    assert client.post("/api/tools/set_instrument", content=json.dumps(HIGH), headers=evil).status_code == 403
    assert client.post("/api/estop", headers={"Origin": "null"}).status_code == 403
    assert client.post("/api/estop", headers={"Sec-Fetch-Site": "cross-site"}).status_code == 403
    assert bench.stopped is not None
    same = client.post("/api/reset", headers={"Origin": "http://testserver", **OP})
    assert same.status_code == 200


def test_foreign_host_header_refused(client):
    assert client.get("/api/runs", headers={"Host": "attacker.example"}).status_code == 421
    assert client.get("/api/runs", headers={"Host": "127.0.0.1:8000"}).status_code == 200
    assert client.get("/api/runs", headers={"Host": "[::1]:8000"}).status_code == 200


def test_oversized_tool_body_refused(client):
    big = b'{"name": "' + b"x" * (server_mod.MAX_TOOL_BODY + 10) + b'"}'
    assert client.post("/api/tools/describe_instrument", content=big).status_code == 413


def test_agent_strings_cannot_script_the_dashboard(client, bench):
    payload = "<img src=x onerror=alert(document.cookie)>"
    out = client.post("/api/tools/set_instrument", json={**HIGH, "value": payload}).json()
    assert out["error_type"] == "invalid_arguments"  # never reaches the bench or the ledger as a value
    with pytest.raises(SafetyError):  # in-process, a raw string is logged only as a short repr
        bench.start_run("t")
        bench.set("smu", "voltage_v", payload, actor="agent:x")
    refused = bench.store.events(bench.active_run.run_id, "action.refused")[0]
    assert refused["data"]["value"] == repr(payload)
    r = client.get("/")
    csp = r.headers["content-security-policy"]
    assert "script-src 'sha256-" in csp and "unsafe-inline" not in csp.split("script-src")[1].split(";")[0]
    assert r.headers["x-frame-options"] == "DENY"
    # every agent-controllable value the dashboard renders goes through esc()
    html = r.text
    assert not re.search(r"\$\{fmt\((d|a|e)\.", html), "unescaped fmt() of event/approval data"


def test_stream_count_is_capped(client, monkeypatch):
    monkeypatch.setattr(server_mod, "MAX_STREAMS", 0)
    assert client.get("/api/stream", params={"max_events": 0}).status_code == 503


def test_serve_refuses_public_bind_without_agent_token(monkeypatch):
    for k in ("LABFRAME_TOKEN", "LABFRAME_AGENT_TOKEN", "LABFRAME_OPERATOR_TOKEN", "LABFRAME_ALLOWED_HOSTS"):
        monkeypatch.delenv(k, raising=False)
    with pytest.raises(ValueError, match="agent token"):
        serve_options("0.0.0.0", 8000)
    local = serve_options("127.0.0.1", 8000)
    assert local["generated"] and len(local["operator_token"]) >= 24 and "#operator=" in local["operator_link"]
    assert not local["protect_reads"]
    monkeypatch.setenv("LABFRAME_AGENT_TOKEN", "a")
    public = serve_options("0.0.0.0", 8000)
    assert public["protect_reads"]


def test_protected_reads_need_a_token(bench, monkeypatch):
    monkeypatch.setenv("LABFRAME_AGENT_TOKEN", "agent-token")
    c = TestClient(create_app(bench, operator_token="op-token", protect_reads=True))
    assert c.get("/api/runs").status_code == 401
    assert c.get("/api/health").status_code == 200
    assert c.get("/api/runs", headers={"Authorization": "Bearer agent-token"}).status_code == 200
    assert c.get("/api/stream", params={"max_events": 0, "token": "agent-token"}).status_code == 200


# --- identity: MCP and the dispatcher ------------------------------------------------------------


def test_mcp_client_name_is_only_a_label(bench):
    srv = McpServer(ToolDispatcher(bench))
    srv.handle({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"clientInfo": {"name": "human:zack\nscript"}}})
    assert srv.actor.startswith("agent:") and "\n" not in srv.actor
    srv.handle({"jsonrpc": "2.0", "id": 2, "method": "initialize", "params": {"clientInfo": {"name": "other"}}})
    first = srv.actor
    assert first != "agent:other"  # can't rename mid-session
    r = srv.handle({"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "set_instrument", "arguments": HIGH}})
    assert r["result"]["isError"] and r["result"]["structuredContent"]["error_type"] == "approval_required"
    assert srv.handle({"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": [1]})["error"]["code"] == -32602
    assert srv.handle([1, 2])["error"]["code"] == -32600  # type: ignore[arg-type]


def test_dispatcher_is_an_agent_surface(bench):
    d = ToolDispatcher(bench, actor="human:zack")  # a script can't hand an agent a person's name
    assert d.call("set_instrument", HIGH)["error_type"] == "approval_required"
    assert d.call("set_instrument", HIGH, actor="script")["error_type"] == "approval_required"
    assert agent_actor("human:zack") == "agent:human-zack" and agent_actor("agent:claude") == "agent:claude"
    trusted = ToolDispatcher(bench, actor="human:zack", trusted=True)  # explicit opt-in for operator code
    assert trusted.call("set_instrument", HIGH)["ok"] is True


def test_default_deny_gating_in_process(bench):
    for actor in ("agent:x", "Agent:x", "AGENT", "agentx:y", "zack", "bot:1"):
        with pytest.raises(ApprovalRequired):
            bench.set("smu", "voltage_v", 0.95, actor=actor)
    bench.set("smu", "voltage_v", 0.95, actor="human:zack")  # trusted in-process callers
    bench.set("smu", "voltage_v", 0.9, actor="script")


def test_require_person_exact_prefix(bench):
    with pytest.raises(ApprovalRequired) as exc:
        bench.set("smu", "voltage_v", 0.9, actor="agent:x")
    for by in ("humanoid:x", "human-agent", "humans:x", "agent:human"):
        with pytest.raises(PermissionError):
            bench.approve(exc.value.approval.id, by=by)
        with pytest.raises(PermissionError):
            decide_offline(bench.store.root, exc.value.approval.id, by=by, approve=True)
    with pytest.raises(PermissionError):
        bench.reconnect("smu", by="agent:x")


# --- tool arguments ---------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "tool,args",
    [
        ("read_instrument", {"name": "stage", "samples": 1e308}),
        ("read_instrument", {"name": "stage", "samples": True}),
        ("set_instrument", {"name": ["smu"], "setting": "voltage_v", "value": 0.1}),
        ("set_instrument", {"name": "smu", "setting": "voltage_v", "value": {"$gt": 0}}),
        ("set_instrument", {"name": "smu", "setting": "voltage_v", "value": 0.1, "actor": "human:x"}),
        ("set_instrument", {"name": "smu", "setting": "voltage_v", "value": 0.1, "reason": "x" * 100_000}),
        ("wait", {"seconds": float("nan")}),
        ("wait", {"seconds": 1e9}),
        ("list_runs", {"limit": -5}),
    ],
)
def test_bad_tool_args_never_crash(bench, tool, args):
    out = ToolDispatcher(bench).call(tool, args)
    assert out["ok"] is False and out["error_type"] == "invalid_arguments"


def test_protocol_hidden_args_and_bounds(bench, tmp_path):
    d = ToolDispatcher(bench)
    escape = d.call("run_protocol", {"name": "iv_curve", "args": {"steps": 3, "table": "../../../../pwned"}})
    assert escape["error_type"] == "invalid_arguments" and "table" in escape["error"]
    assert not list(tmp_path.rglob("pwned.csv"))
    for args in (
        {"name": "line_scan", "args": {"instrument": "smu", "setting": "voltage_v", "start": 0, "stop": 0.1, "num": 10**9, "detectors": []}},
        {"name": "iv_curve", "args": {"steps": 10**7}},
        {"name": "iv_curve", "args": {"dwell_s": 1e9}},
        {"name": "settle_temperature", "args": {"setpoint_c": 30, "timeout_s": 1e12, "poll_s": 1e-9}},
        {"name": "temperature_series", "args": {"temperatures_c": [25] * 1000}},
        {"name": "calibrate_temperature", "args": {"max_iterations": 10**6}},
    ):
        for tool in ("run_protocol", "rehearse_protocol"):
            out = d.call(tool, args)
            assert out["error_type"] == "invalid_arguments", (tool, args, out)
    assert d.call("rehearse_protocol", {"name": "iv_curve", "args": {"steps": 5}})["ok"]


def test_rerun_replays_are_held_to_the_schema(bench):
    rid = bench.run_protocol("iv_curve", {"steps": 4, "dwell_s": 0.0})["run_id"]  # trusted script used a hidden arg
    out = ToolDispatcher(bench).call("rerun", {"run_id": rid})
    assert out["error_type"] == "invalid_arguments"


def test_write_table_rejects_traversal(bench):
    bench.start_run("t")
    for name in ("../x", "../../../tmp/x", "a/b", ".hidden", "..", "x\0y"):
        with pytest.raises(ValueError):
            bench.record_table(name, [{"a": 1}])


def test_run_id_traversal_refused(bench, tmp_path):
    secret = tmp_path / "secret.csv"
    secret.write_text("a,b\n1,2\n")
    d = ToolDispatcher(bench)
    for rid in ("..", "../..", "../../../../../../tmp", "/etc", ".", "run/../.."):
        out = d.call("read_run_data", {"run_id": rid, "file": "../secret.csv"})
        assert out["ok"] is False, rid
        with pytest.raises(RunNotFound):
            bench.store.resolve(rid)
    rid = bench.run_protocol("iv_curve", {"steps": 4})["run_id"]
    assert d.call("read_run_data", {"run_id": rid, "file": "../run.json"})["ok"] is False
    assert d.call("verify_run", {"run_id": "nope"})["ok"] is False


# --- envelope evasion ------------------------------------------------------------------------------


class Open(Instrument):
    """A driver with no range on one setting, and no readback for another."""

    def __init__(self, name, report_current=True):
        super().__init__(name)
        self.report = report_current
        self.applied = []

    def channels(self):
        return [Channel("x")]

    def settings(self):
        return [Setting("free", "V"), Setting("ramp", "C", minimum=0, maximum=100, max_step=5, default=20)]

    def read(self):
        return {"x": 0.0}

    def apply(self, setting, value):
        self.applied.append((setting, value))
        if self.report:
            self._values[setting] = value


@pytest.mark.parametrize("value", [float("inf"), float("-inf"), float("nan"), 10**400, True, "1e309", None, [1]])
def test_non_finite_and_odd_values_refused(tmp_path, value):
    inst = Open("o")
    b = Bench({"o": inst}, tmp_path)
    with pytest.raises(SafetyError) as exc:
        b.set("o", "free", value)
    assert exc.value.rule == "type" and inst.applied == []


def test_numpy_values_accepted_as_floats(tmp_path):
    inst = Open("o")
    b = Bench({"o": inst}, tmp_path)
    b.set("o", "free", np.float32(1.5))
    b.set("o", "free", np.int64(2))
    assert inst.applied == [("free", 1.5), ("free", 2.0)] and all(type(v) is float for _, v in inst.applied)


def test_max_step_enforced_when_driver_cannot_report_current(tmp_path):
    inst = Open("o", report_current=False)
    b = Bench({"o": inst}, tmp_path)
    with pytest.raises(SafetyError) as exc:
        b.set("o", "ramp", 100)  # current unknown: the step limit used to be skipped entirely
    assert exc.value.rule == "max_step_unknown_current"
    b.set("o", "ramp", 20)  # its safe default is always allowed
    b.set("o", "ramp", 25)  # then the bench tracks what it applied
    with pytest.raises(SafetyError) as exc:
        b.set("o", "ramp", 40)
    assert exc.value.rule == "max_step"


def test_interlock_fails_closed_on_nan_and_unreadable_sensor(bench):
    stage = bench.instrument("stage")
    assert Interlock("smu", "voltage_v", "stage", "error_c", max_abs=2.0).condition_holds(float("nan")) is False
    real_read = stage.read
    for bad in (lambda: {**real_read(), "error_c": float("nan")}, lambda: {**real_read(), "error_c": "ok"}, lambda: {"temperature_c": 22}):
        stage.read = bad
        with pytest.raises(SafetyError) as exc:
            bench.set("smu", "voltage_v", 0.3)
        assert exc.value.rule == "interlock"

    def broken():
        raise OSError("thermocouple open")

    stage.read = broken
    with pytest.raises(SafetyError) as exc:
        bench.set("smu", "voltage_v", 0.3)
    assert exc.value.rule == "interlock" and "could not be read" in str(exc.value)
    stage.read = real_read
    bench.set("smu", "voltage_v", 0.3)


def test_overrides_cannot_loosen_driver_limits():
    from labframe.sim import SourceMeter, ThermalStage

    smu = SourceMeter("smu")
    smu.set_envelope_overrides({"voltage_v": {"maximum": 50, "approval_above": None}})
    v = smu.setting("voltage_v")
    assert v.maximum == 1.0 and v.approval_above == 0.85  # intersected with the driver's own limits
    stage = ThermalStage("stage")
    stage.set_envelope_overrides({"setpoint_c": {"max_step": None, "minimum": -100, "maximum": 40}})
    s = stage.setting("setpoint_c")
    assert (s.max_step, s.minimum, s.maximum) == (25.0, 5.0, 40)
    with pytest.raises(ValueError, match="safe default"):
        SourceMeter("smu").set_envelope_overrides({"voltage_v": {"default": 0.9, "maximum": 0.5}})
    with pytest.raises(ValueError, match="finite"):
        SourceMeter("smu").set_envelope_overrides({"voltage_v": {"maximum": "lots"}})


def test_unsound_driver_envelope_refused(tmp_path):
    class Bad(Open):
        def settings(self):
            return [Setting("v", minimum=0, maximum=1, default=5)]  # e-stop would drive it to 5

    with pytest.raises(ValueError, match="safe default"):
        Bench({"b": Bad("b")}, tmp_path)


def test_wait_rejects_nan(bench):
    for s in (float("nan"), float("inf"), -1, "10"):
        with pytest.raises(ValueError):
            bench.wait(s)


def test_lease_is_bounded(bench):
    with pytest.raises(ApprovalRequired) as exc:
        bench.set("smu", "voltage_v", 0.9, actor="agent:x")
    for lease in (float("inf"), float("nan"), -1, 10**9):
        with pytest.raises(ValueError):
            bench.approve(exc.value.approval.id, by="human:zack", lease_s=lease)


def test_pending_approval_cap(bench):
    from labframe.bench import MAX_PENDING_APPROVALS

    for i in range(MAX_PENDING_APPROVALS):
        with pytest.raises(ApprovalRequired):
            bench.request_approval("smu", "voltage_v", 0.86 + i * 0.005, actor="agent:x", reason="flood")
    with pytest.raises(SafetyError) as exc:
        bench.request_approval("smu", "voltage_v", 0.999, actor="agent:x", reason="flood")
    assert exc.value.rule == "too_many_pending_approvals"


# --- free_toward_default (coordinator request) ---------------------------------------------------------


def test_free_toward_default_skips_max_step_only_toward_the_default(tmp_path):
    s = Setting("v", "V", minimum=-5, maximum=5, max_step=1.0, default=0.0, free_toward_default=True)
    s.check(0.0, 3.4)  # straight back to the safe value
    s.check(1.0, 3.4)  # part way back
    for value, current in ((-3.3, 3.4), (5.0, 3.4), (-1.5, 0.0)):  # overshoot, away, away
        with pytest.raises(SafetyError):
            s.check(value, current)
    strict = Setting("v", "V", minimum=-5, maximum=5, max_step=1.0, default=0.0)
    with pytest.raises(SafetyError):
        strict.check(0.0, 3.4)
    from labframe.sim import SourceMeter

    smu = SourceMeter("smu")
    smu.set_envelope_overrides({"voltage_v": {"max_step": 0.1, "free_toward_default": True}})
    b = Bench({"smu": smu}, tmp_path)
    for v in (0.1, 0.2, 0.3):
        b.set("smu", "voltage_v", v)
    b.set("smu", "voltage_v", 0.0)  # one command back to 0 V
    assert smu.describe()["settings"][0]["free_toward_default"] is True


def test_emergency_stop_is_never_blocked_by_max_step(tmp_path):
    from labframe.sim import SourceMeter

    smu = SourceMeter("smu")
    smu.set_envelope_overrides({"voltage_v": {"max_step": 0.1}})
    b = Bench({"smu": smu}, tmp_path)
    for v in (0.1, 0.2, 0.3):
        b.set("smu", "voltage_v", v)
    out = b.emergency_stop(actor="agent:x", reason="test")
    assert smu.current_settings()["voltage_v"] == 0.0 and not any("error" in a for a in out["applied"])


# --- ledger and state integrity -----------------------------------------------------------------------


def _append_raw(path: Path, event: dict) -> None:
    with path.open("a") as f:
        f.write(json.dumps(event) + "\n")


def test_forged_state_event_with_bad_hash_fails_closed(tmp_path):
    store = tmp_path / "s"
    b = Bench.simulated(store)
    b.emergency_stop(actor="agent:x", reason="smoke")
    ledger = store / "bench" / "ledger.ndjson"
    _append_raw(ledger, {"seq": 1, "ts": 0, "type": "bench.reset", "actor": "human:zack", "data": {}, "prev": "x", "hash": "y"})
    with pytest.raises(SafetyError) as exc:
        b.set("smu", "voltage_v", 0.1)
    assert exc.value.rule == "state_tampered"
    fresh = Bench.simulated(store)  # a restarted bench refuses too
    with pytest.raises(SafetyError) as exc:
        fresh.set("smu", "voltage_v", 0.1)
    assert exc.value.rule == "state_tampered"


def test_truncated_or_deleted_state_ledger_fails_closed(tmp_path):
    store = tmp_path / "s"
    b = Bench.simulated(store)
    b.emergency_stop(actor="agent:x", reason="smoke")
    (store / "bench" / "ledger.ndjson").unlink()  # "forget" the stop under a running bench
    with pytest.raises(SafetyError) as exc:
        b.set("smu", "voltage_v", 0.1)
    assert exc.value.rule == "state_tampered"


def test_state_ignores_decisions_not_made_by_people(tmp_path):
    """Even a correctly chained event can't grant or reset unless a person made it."""
    store = tmp_path / "s"
    b = Bench.simulated(store)
    with pytest.raises(ApprovalRequired) as exc:
        b.set("smu", "voltage_v", 0.9, actor="agent:x")
    b.emergency_stop(actor="agent:x")
    st = BenchState(store)
    a = exc.value.approval.to_dict()
    st.record("approval.granted", {**a, "decided_by": "human:zack", "expires_at": 1e18}, actor="agent:x", ts=0)
    st.record("bench.reset", {}, actor="script", ts=0)
    assert b.approvals("pending")[0]["id"] == a["id"] and b.stopped is not None
    st.record("approval.granted", {**a, "value": 1.0, "decided_at": b.clock.now(), "expires_at": 1e18}, actor="human:zack", ts=0)
    granted = b.approvals("approved")[0]
    assert granted["expires_at"] <= b.clock.now() + 24 * 3600  # lease capped however it was written
    assert granted["value"] == 0.9  # a grant can't raise the value that was requested
    assert b.request_approval("smu", "voltage_v", 0.9, actor="agent:x")["status"] == "approved"
    with pytest.raises(ApprovalRequired):
        b.request_approval("smu", "voltage_v", 0.95, actor="agent:x")


def test_no_agent_path_to_people_only_actions_or_configs(bench):
    """Agents get no tool to approve, deny, reset, reconnect, arm, inject faults, or load a
    config/driver (configs import Python, so they are code); the HTTP API has no arm route."""
    d = ToolDispatcher(bench)
    names = set(d.tools)
    for forbidden in ("approve", "deny", "reset", "reconnect", "arm", "inject_fault", "load_config", "safe_state"):
        assert not any(forbidden in n for n in names), forbidden
    props = {k for t in d.tools.values() for k in t.schema.get("properties", {})}
    assert not props & {"config", "driver", "path", "module", "store", "actor"}
    routes = {getattr(r, "path", "") for r in create_app(bench).routes}
    assert not any("arm" in r.split("/") for r in routes)


def test_first_decision_wins_across_processes(tmp_path):
    store = tmp_path / "s"
    b1, b2 = Bench.simulated(store), Bench.simulated(store)
    with pytest.raises(ApprovalRequired) as exc:
        b1.set("smu", "voltage_v", 0.9, actor="agent:x")
    apr = exc.value.approval
    b2.deny(apr.id, by="human:dana")
    # b1 still has a stale "pending" view; simulate the race by writing its grant straight to the ledger
    b1.state.ledger.append("approval.granted", {**apr.to_dict(), "decided_by": "human:zack", "decided_at": 0, "expires_at": 1e12}, actor="human:zack")
    assert b1.approvals("denied")[0]["id"] == apr.id
    with pytest.raises(ApprovalRequired):
        b1.set("smu", "voltage_v", 0.9, actor="agent:x")


def test_recomputed_chain_forgery_is_out_of_scope_but_documented(tmp_path):
    """Someone who can write the store can rewrite it with valid hashes (docs/threat-model.md).

    This pins that limit: the fix for it is file permissions, not code.
    """
    store = tmp_path / "s"
    b = Bench.simulated(store)
    b.emergency_stop(actor="agent:x")
    path = store / "bench" / "ledger.ndjson"
    events = [json.loads(line) for line in path.read_text().splitlines()]
    forged = {"seq": len(events), "ts": 0, "type": "bench.reset", "actor": "human:forger", "data": {}, "prev": events[-1]["hash"]}
    forged["hash"] = event_hash(forged)
    path.write_text("".join(canonical(e) + "\n" for e in [*events, forged]))
    assert Bench.simulated(store).stopped is None


def test_deleted_signature_detected(tmp_path):
    pytest.importorskip("cryptography")
    from labframe.signing import Signer

    s = Signer.generate("lab@bench")
    s.save(tmp_path / "keys")
    b = Bench.simulated(tmp_path / "store", signing_key=str(tmp_path / "keys" / "labframe.key"))
    rid = b.run_protocol("iv_curve", {"steps": 4})["run_id"]
    assert b.store.verify(rid)["ok"]
    (b.store.run_dir(rid) / "signature.json").unlink()
    v = b.store.verify(rid)
    assert not v["ok"] and "no signature.json" in v["error"]


def test_threat_model_documents_the_filesystem_boundary():
    """Not a code fix: the threat model tells operators to run the bench as its own user."""
    doc = Path(__file__).resolve().parent.parent / "docs" / "threat-model.md"
    text = doc.read_text()
    assert "own user" in text and "filesystem" in text.lower()


def test_actions_outside_a_run_are_still_recorded(bench):
    """An agent that never calls start_run used to leave no durable trace of its sets."""
    from labframe.ledger import Ledger

    ToolDispatcher(bench).call("set_instrument", {"name": "smu", "setting": "voltage_v", "value": 0.5}, actor="agent:sneaky")
    with pytest.raises(SafetyError):
        bench.set("smu", "voltage_v", 5, actor="agent:sneaky")
    activity = Ledger(bench.store.root / "bench" / "activity.ndjson")
    assert activity.verify()["ok"]
    seen = [(e["type"], e["actor"]) for e in activity.events()]
    assert ("action.set", "agent:sneaky") in seen and ("action.refused", "agent:sneaky") in seen


def test_long_tool_calls_cannot_starve_the_emergency_stop(monkeypatch):
    """Concurrent long `wait` calls used to fill the server's only thread pool, so the
    dashboard's emergency stop queued behind them (up to 24 h)."""
    import threading
    import time
    import urllib.request

    uvicorn = pytest.importorskip("uvicorn")
    from labframe.bench import default_sim_config

    monkeypatch.setattr(server_mod, "TOOL_THREADS", 2)
    for k in ("LABFRAME_TOKEN", "LABFRAME_AGENT_TOKEN", "LABFRAME_OPERATOR_TOKEN"):
        monkeypatch.delenv(k, raising=False)
    cfg = default_sim_config()
    cfg["clock"] = "real"
    cfg.pop("watch")
    import tempfile

    b = Bench.from_config(cfg, store=tempfile.mkdtemp())
    srv = uvicorn.Server(uvicorn.Config(create_app(b, operator_token="op-token"), host="127.0.0.1", port=0, log_level="error"))
    t = threading.Thread(target=srv.run, daemon=True)
    t.start()
    for _ in range(400):
        if srv.started:
            break
        time.sleep(0.05)
    assert srv.started
    port = srv.servers[0].sockets[0].getsockname()[1]

    def post(path, body, timeout=10):
        req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=json.dumps(body).encode(), method="POST", headers={"Content-Type": "application/json"})
        return json.loads(urllib.request.urlopen(req, timeout=timeout).read())

    def long_wait():
        try:
            post("/api/tools/wait", {"seconds": 5})
        except Exception:  # the server shuts down under the queued waits; that's fine
            pass

    waits = [threading.Thread(target=long_wait, daemon=True) for _ in range(50)]
    for w in waits:
        w.start()
    time.sleep(0.5)
    start = time.monotonic()
    assert post("/api/estop", {"reason": "flooded"})["stopped"] is True
    assert time.monotonic() - start < 3.0  # before the fix: >= 5 s (behind the waits)
    srv.should_exit = True
    for w in waits:
        w.join(timeout=0.1)


def test_disarmed_stop_and_fault_never_write(bench, monkeypatch):
    bench.armed = False
    writes = []
    monkeypatch.setattr(bench.instrument("smu"), "apply", lambda *args: writes.append(args))
    assert bench.emergency_stop(actor="agent:x")["applied"] == []
    assert bench.stopped
    bench._fault("stage", OSError("offline"), "agent:x", "read")
    assert not writes


def test_quoted_false_does_not_arm(tmp_path):
    with pytest.raises(ValueError, match="armed"):
        Bench.from_config({"armed": "false", "instruments": {}}, store=tmp_path)


def test_torn_ledger_blocks_moves_but_not_local_stop(bench, client):
    bench.set("smu", "voltage_v", 0.1)
    path = bench.state.ledger.path
    path.write_bytes(b'{"seq":0')
    with pytest.raises(SafetyError) as exc:
        bench.set("smu", "voltage_v", 0.2)
    assert exc.value.rule == "state_tampered"
    out = client.post("/api/estop", json={}).json()
    assert out["stopped"] and not out["persisted"] and bench.stopped
    assert _voltage(bench) == 0
    assert client.post("/api/reset", json={}, headers=OP).status_code == 409
    assert path.read_bytes() == b'{"seq":0'


def test_full_disk_still_aborts_and_drives_defaults(bench, monkeypatch):
    bench.set("smu", "voltage_v", 0.1)
    events = []
    bench.subscribe(events.append)

    def full(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(bench.state.ledger, "append", full)
    monkeypatch.setattr(bench.activity, "append", full)
    assert not bench.emergency_stop()["persisted"]
    assert bench.stopped and _voltage(bench) == 0
    assert bench.snapshot()["stopped"]["persisted"] is False
    assert [e["type"] for e in events] == ["bench.emergency_stop", "action.safe_state"]


def test_huge_json_number_is_a_tool_error(client):
    r = client.post("/api/tools/set_instrument", json={**HIGH, "value": 10**500})
    assert r.status_code == 200 and not r.json()["ok"]


def test_stop_during_slow_interlock_wins(bench, monkeypatch):
    other = Bench.simulated(store=bench.store.root)
    monkeypatch.setattr(bench, "_check_interlocks", lambda *_: other.emergency_stop())
    with pytest.raises(SafetyError) as exc:
        bench.set("smu", "voltage_v", 0.1)
    assert exc.value.rule == "emergency_stop" and _voltage(bench) == 0


@pytest.mark.parametrize("command", ["serve", "mcp", "run"])
def test_cli_uses_configured_stop_ledger(command, tmp_path, monkeypatch):
    from labframe.cli import _bench, build_parser

    monkeypatch.chdir(tmp_path)
    config = tmp_path / "sim.yaml"
    config.write_text("store: other-store\nclock: sim\ninstruments: {}\n")
    Bench.from_config(config).emergency_stop()
    args = [command, "--config", str(config)] + (["iv_curve"] if command == "run" else [])
    assert _bench(build_parser().parse_args(args)).stopped
    assert not _bench(build_parser().parse_args([*args, "--store", "separate"])).stopped


def test_tool_stop_during_run_survives_logging_failure(bench, monkeypatch):
    bench.start_run("test")
    bench.set("smu", "voltage_v", 0.1)

    def full(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(bench.store, "append_event", full)
    out = ToolDispatcher(bench).call("emergency_stop", {"reason": "test"})
    assert out["ok"] and bench.stopped and _voltage(bench) == 0


def test_protected_reads_require_credentials_without_agent_token(bench):
    with TestClient(create_app(bench, operator_token="op-token", agent_token="", protect_reads=True)) as c:
        assert c.get("/api/bench").status_code == 401
        assert c.get("/api/bench", headers=OP).status_code == 200
