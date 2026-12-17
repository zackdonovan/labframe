import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from labframe.bench import Bench
from labframe.sinks import MqttSink, WebIngestSink


class FakeMqttClient:
    def __init__(self):
        self.published = []

    def publish(self, topic, payload=None, qos=0):
        self.published.append((topic, json.loads(payload), qos))


@pytest.fixture
def bench(tmp_path):
    b = Bench.simulated(store=tmp_path)
    yield b
    b.close()


def test_mqtt_sink_publishes_telemetry_and_events(bench):
    client = FakeMqttClient()
    sink = MqttSink(prefix="lab", client=client)
    detach = sink.attach(bench)

    values = bench.read("stage")
    bench.set("smu", "voltage_v", 0.5)

    topic, payload, qos = client.published[0]
    assert topic == "lab/device/stage/telemetry"
    assert payload == {"device": "stage", "ts": bench.clock.now(), **values}  # hub/saver.py needs device + ts
    assert qos == 0
    topic, payload, _ = client.published[1]
    assert topic == "lab/events/action.set"
    assert payload["type"] == "action.set" and payload["actor"] == "script"
    assert payload["data"]["value"] == 0.5

    detach()
    bench.read("stage")
    assert len(client.published) == 2


def test_mqtt_sink_includes_run_id_and_custom_prefix(bench):
    client = FakeMqttClient()
    MqttSink(prefix="site1/lab/", client=client).attach(bench)
    run = bench.start_run("x")
    bench.read("smu")
    telemetry = [p for t, p, _ in client.published if t == "site1/lab/device/smu/telemetry"]
    assert telemetry[0]["run_id"] == run.run_id
    assert "site1/lab/events/run.started" in [t for t, _, _ in client.published]


def test_mqtt_sink_without_client_needs_paho_or_explains(monkeypatch):
    import builtins

    real_import = builtins.__import__

    def no_paho(name, *a, **kw):
        if name.startswith("paho"):
            raise ImportError("no paho")
        return real_import(name, *a, **kw)

    monkeypatch.setattr(builtins, "__import__", no_paho)
    sink = MqttSink()
    with pytest.raises(ImportError, match="paho-mqtt"):
        _ = sink.client


class _Recorder(BaseHTTPRequestHandler):
    def do_POST(self):
        body = self.rfile.read(int(self.headers["Content-Length"]))
        self.server.requests.append({"path": self.path, "auth": self.headers.get("Authorization"), "body": json.loads(body)})
        status = self.server.status
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(b'{"accepted": true}')

    def log_message(self, *args):
        pass


@pytest.fixture
def server():
    srv = HTTPServer(("127.0.0.1", 0), _Recorder)
    srv.requests = []
    srv.status = 200
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    yield srv
    srv.shutdown()
    srv.server_close()


def test_web_ingest_posts_run_lifecycle(bench, server):
    url = f"http://127.0.0.1:{server.server_port}/api/internal/ingest"
    sink = WebIngestSink(url, secret="s3cret", workspace_id="ws-1")
    detach = sink.attach(bench)

    run = bench.start_run("iv_sweep", params={"v_max": 0.7}, tags=["demo"], notes=["first"])
    bench.read("smu")  # telemetry and other events are not forwarded
    bench.set("smu", "voltage_v", 0.3)
    bench.end_run(results={"n": 1.9})
    assert sink.flush(timeout_s=5)

    assert [r["body"]["type"] for r in server.requests] == ["run.created", "run.updated"]
    created, updated = (r["body"] for r in server.requests)
    assert all(r["path"] == "/api/internal/ingest" for r in server.requests)
    assert all(r["auth"] == "Bearer s3cret" for r in server.requests)
    assert created["workspaceId"] == "ws-1"
    assert created["payload"]["run_id"] == run.run_id
    assert created["payload"]["experiment_type"] == "iv_sweep"
    assert created["payload"]["status"] == "running"
    assert created["payload"]["params"] == {"v_max": 0.7}
    assert created["payload"]["tags"] == ["demo"]
    assert created["payload"]["notes"] == "first"
    assert updated["payload"]["run_id"] == run.run_id
    assert updated["payload"]["status"] == "completed"
    assert updated["payload"]["results"] == {"n": 1.9}
    assert sink.sent == 2 and sink.failed == 0

    detach()
    bench.start_run("again")
    assert sink.flush(timeout_s=5)
    assert len(server.requests) == 2
    sink.close()


def test_web_ingest_never_blocks_or_raises_on_failure(bench, server):
    server.status = 500
    sink = WebIngestSink(f"http://127.0.0.1:{server.server_port}/ingest", secret="", workspace_id="ws")
    sink.attach(bench)
    bench.start_run("x")
    bench.end_run()
    assert sink.flush(timeout_s=5)
    assert sink.failed == 2 and sink.sent == 0
    assert server.requests[0]["auth"] is None  # empty secret -> no Authorization header
    sink.close()

    dead = WebIngestSink("http://127.0.0.1:9/unreachable", workspace_id="ws", timeout_s=0.5)
    dead.attach(bench)
    bench.start_run("y")  # returns immediately even though the endpoint is down
    bench.end_run()
    assert dead.flush(timeout_s=5)
    assert dead.failed == 2
    dead.close()


def test_web_ingest_without_bench_uses_event_data(monkeypatch):
    monkeypatch.setenv("LABFRAME_DEFAULT_WORKSPACE_ID", "ws-env")
    sink = WebIngestSink("http://unused")
    body = sink.body_for({"kind": "event", "type": "run.ended", "actor": "s", "ts": 1.0, "data": {"status": "flagged", "results": {"a": 1}}})
    assert body == {"type": "run.updated", "workspaceId": "ws-env", "payload": {"status": "flagged", "params": {}, "results": {"a": 1}, "source": "labframe"}}
    assert sink.body_for({"kind": "telemetry", "device": "d", "ts": 1.0, "values": {}}) is None
    assert sink.body_for({"kind": "event", "type": "action.set", "data": {}}) is None
