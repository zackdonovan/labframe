import threading
import time

import pytest
from fastapi.testclient import TestClient

from labframe import Bench
from labframe.server import create_app


@pytest.fixture(scope="module")
def bench(tmp_path_factory):
    b = Bench.simulated(tmp_path_factory.mktemp("store"))
    b.run_protocol("iv_curve", {"steps": 9}, actor="agent:test")
    b.run_protocol("temperature_series", {"temperatures_c": [20, 30], "steps": 9}, actor="script")
    return b


OPERATOR = {"Authorization": "Bearer op-secret"}  # approve/deny/reset are operator actions


@pytest.fixture(scope="module")
def client(bench):
    with TestClient(create_app(bench, operator_token="op-secret")) as c:
        yield c


@pytest.fixture
def run_ids(client):
    return {r["experiment"]: r["run_id"] for r in client.get("/api/runs").json()}


def test_health_and_bench(client, bench):
    bench.read("stage", actor="test")
    assert client.get("/api/health").json()["ok"] is True
    body = client.get("/api/bench").json()
    assert body["name"] == "sim-diode-bench"
    assert set(body["instruments"]) == {"stage", "smu"}
    assert body["active_run"] is None
    assert body["pending_approvals"] == []
    assert "stage" in body["latest"]  # last reading tracked from the bench stream


def test_instruments(client):
    names = [i["name"] for i in client.get("/api/instruments").json()]
    assert names == ["stage", "smu"]
    stage = client.get("/api/instruments/stage").json()
    assert any(s["name"] == "setpoint_c" for s in stage["settings"])
    assert client.get("/api/instruments/nope").status_code == 404


def test_runs_list_and_filter(client):
    runs = client.get("/api/runs").json()
    assert {r["experiment"] for r in runs} >= {"diode_iv", "temperature_series"}
    only = client.get("/api/runs", params={"experiment": "diode_iv"}).json()
    assert only and all(r["experiment"] == "diode_iv" for r in only)


def test_run_detail_data_events_verify(client, run_ids):
    rid = run_ids["temperature_series"]
    run = client.get(f"/api/runs/{rid}").json()
    assert run["status"] == "completed"
    assert run["protocols"][0]["name"] == "temperature_series"
    assert "data/summary.csv" in run["files"]
    assert "dv_dt_mv_per_k" in run["results"]

    iv_file = next(f for f in run["files"] if f.startswith("data/iv_"))
    table = client.get(f"/api/runs/{rid}/data/{iv_file}").json()
    assert table["count"] == 9 and len(table["rows"]) == 9
    assert {"voltage_v", "current_a"} <= set(table["columns"])
    assert isinstance(table["rows"][-1]["current_a"], float)
    assert client.get(f"/api/runs/{rid}/data/summary").json()["count"] == 2
    assert client.get(f"/api/runs/{rid}/data/missing.csv").status_code == 404
    assert client.get(f"/api/runs/{rid}/data/..%2F..%2Frun.json").status_code in (400, 404)

    events = client.get(f"/api/runs/{rid}/events").json()
    assert events[0]["type"] == "run.started" and events[-1]["type"] == "run.ended"
    assert all(e["type"].startswith("protocol.") for e in client.get(f"/api/runs/{rid}/events", params={"type": "protocol."}).json())

    verify = client.get(f"/api/runs/{rid}/verify").json()
    assert verify["ok"] is True and verify["events"] == len(events)

    tel = client.get(f"/api/runs/{rid}/telemetry", params={"device": "stage", "limit": 5}).json()
    assert len(tel) == 5 and all(t["device"] == "stage" for t in tel)


def test_context_compare_and_unknown_run(client, run_ids):
    a, b = run_ids["diode_iv"], run_ids["temperature_series"]
    ctx = client.get(f"/api/runs/{b}/context", params={"compare_to": a}).json()
    assert ctx["provenance"]["ledger_verified"] is True
    assert ctx["comparison"]["a"] == a
    cmp = client.get("/api/compare", params={"a": a, "b": b}).json()
    assert cmp["same_experiment"] is False
    assert client.get("/api/runs/run-does-not-exist").status_code == 404


def test_tools_list_and_safety_refusal(client):
    tools = client.get("/api/tools").json()
    names = {t["name"] for t in tools}
    assert {"set_instrument", "run_protocol", "list_runs"} <= names
    assert all("inputSchema" in t for t in tools)

    r = client.post("/api/tools/set_instrument", json={"name": "stage", "setting": "setpoint_c", "value": 500})
    assert r.status_code == 200
    body = r.json()
    assert body["ok"] is False and body["error_type"] == "safety_refused" and body["rule"] == "maximum"

    ok = client.post("/api/tools/list_instruments", content=b"").json()
    assert ok["ok"] is True and ok["result"]["bench"] == "sim-diode-bench"
    assert client.post("/api/tools/nope", json={}).json()["error_type"] == "unknown_tool"
    assert client.post("/api/tools/list_runs", content=b"[1, 2]").status_code == 400


def test_approval_flow_over_http(client, bench):
    headers = {"X-Labframe-Actor": "agent:claude"}
    args = {"name": "smu", "setting": "voltage_v", "value": 0.9, "reason": "probe high injection"}
    first = client.post("/api/tools/set_instrument", json=args, headers=headers).json()
    assert first["ok"] is False and first["error_type"] == "approval_required"
    apr_id = first["approval"]["id"]
    assert first["approval"]["actor"] == "agent:claude"

    pending = client.get("/api/approvals").json()
    assert [a["id"] for a in pending] == [apr_id]

    # An agent can't approve its own request through the human endpoint.
    assert client.post(f"/api/approvals/{apr_id}/approve", json={"by": "agent:claude"}, headers=OPERATOR).status_code == 403
    assert client.post(f"/api/approvals/{apr_id}/approve").status_code == 401  # no operator token

    approved = client.post(f"/api/approvals/{apr_id}/approve", headers=OPERATOR).json()
    assert approved["status"] == "approved" and approved["decided_by"] == "human:dashboard"
    assert client.post(f"/api/approvals/{apr_id}/approve", headers=OPERATOR).status_code == 409
    assert client.get("/api/approvals").json() == []
    assert client.get("/api/approvals", params={"status": "approved"}).json()[0]["id"] == apr_id

    retry = client.post("/api/tools/set_instrument", json=args, headers=headers).json()
    assert retry["ok"] is True and retry["result"]["status"] == "applied"
    bench.set("smu", "voltage_v", 0.0, actor="human:test")


def test_deny_flow(client):
    args = {"name": "stage", "setting": "setpoint_c", "value": 65}
    client.post("/api/tools/set_instrument", json={**args, "value": 45})  # within max_step of 65
    first = client.post("/api/tools/set_instrument", json=args).json()
    assert first["error_type"] == "approval_required"
    apr_id = first["approval"]["id"]
    denied = client.post(f"/api/approvals/{apr_id}/deny", json={"by": "human:dana", "reason": "too hot"}, headers=OPERATOR).json()
    assert denied["status"] == "denied" and denied["decided_by"] == "human:dana"
    assert client.post("/api/approvals/apr-nope/deny", headers=OPERATOR).status_code == 404


def test_bearer_token_on_posts(client, monkeypatch):
    monkeypatch.setenv("LABFRAME_TOKEN", "s3cret")
    assert client.post("/api/tools/list_instruments", json={}).status_code == 401
    assert client.post("/api/tools/list_instruments", json={}, headers={"Authorization": "Bearer wrong"}).status_code == 401
    ok = client.post("/api/tools/list_instruments", json={}, headers={"Authorization": "Bearer s3cret"})
    assert ok.status_code == 200 and ok.json()["ok"] is True
    assert client.get("/api/runs").status_code == 200  # reads stay open


def test_dashboard_served(client):
    r = client.get("/")
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/html")
    assert "Labframe" in r.text and "/api/stream" in r.text


def test_stream_hello_then_closes(client):
    with client.stream("GET", "/api/stream", params={"max_events": 0}) as r:
        assert r.headers["content-type"].startswith("text/event-stream")
        body = "".join(r.iter_text())
    assert "event: hello" in body and "sim-diode-bench" in body


def test_stream_bridges_bench_records_and_unsubscribes(client, bench):
    before = len(bench._subscribers)
    done = threading.Event()

    def reader():  # bench callbacks arrive from another thread
        for _ in range(200):
            if done.is_set():
                return
            bench.read("stage", actor="test")
            time.sleep(0.02)

    t = threading.Thread(target=reader, daemon=True)
    t.start()
    try:
        with client.stream("GET", "/api/stream", params={"max_events": 2}) as r:
            body = "".join(r.iter_text())
    finally:
        done.set()
        t.join(timeout=5)
    assert body.count("event: telemetry") == 2
    assert len(bench._subscribers) == before


def test_emergency_stop_and_reset(client, bench):
    stopped = client.post("/api/estop", json={"reason": "smoke from the stage"}, headers=OPERATOR)
    assert stopped.status_code == 200
    body = stopped.json()
    assert body["stopped"] is True and body["by"] == "human:dashboard" and body["reason"] == "smoke from the stage"
    view = client.get("/api/bench").json()
    assert view["stopped"]["reason"] == "smoke from the stage"
    assert isinstance(view["interlocks"], list)

    refused = client.post("/api/tools/set_instrument", json={"name": "smu", "setting": "voltage_v", "value": 0.1}).json()
    assert refused["ok"] is False and refused["error_type"] == "safety_refused" and refused["rule"] == "emergency_stop"

    assert client.post("/api/reset", json={"by": "agent:claude"}, headers=OPERATOR).status_code == 403
    assert client.post("/api/reset").status_code == 401  # no operator token
    assert client.get("/api/bench").json()["stopped"] is not None

    reset = client.post("/api/reset", headers=OPERATOR)
    assert reset.status_code == 200 and reset.json()["stopped"] is False
    assert client.get("/api/bench").json()["stopped"] is None
    ok = client.post("/api/tools/set_instrument", json={"name": "smu", "setting": "compliance_a", "value": 0.01}).json()
    assert ok["ok"] is True
