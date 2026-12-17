"""End to end over Device Connect (Zenoh, device-to-device mode on this host)."""

import asyncio
import os
import tempfile
import threading
import time
import warnings

import pytest

pytest.importorskip("device_connect_edge")
pytest.importorskip("device_connect_agent_tools")
os.environ.setdefault("DEVICE_CONNECT_ALLOW_INSECURE", "true")
warnings.filterwarnings("ignore", category=DeprecationWarning)


@pytest.fixture(scope="module")
def mhs():
    from device_connect_agent_tools import connect, disconnect, discover

    from labframe.bench import Bench
    from labframe_mhs.cli import DEFAULT_CONFIG
    from labframe_mhs.gateway import Gateway

    bench = Bench.from_config(DEFAULT_CONFIG, store=tempfile.mkdtemp())
    gw = Gateway(bench, prefix="tbench")
    loop = asyncio.new_event_loop()
    server = loop.create_task(gw.serve())

    def serve():
        try:
            loop.run_until_complete(server)
        except asyncio.CancelledError:
            pass
        finally:
            loop.run_until_complete(loop.shutdown_default_executor())
            loop.close()

    thread = threading.Thread(target=serve, daemon=True)
    thread.start()
    connect()
    for _ in range(40):
        if len(discover("device(tbench-*)")["results"]) >= 5:
            break
        time.sleep(0.5)
    try:
        yield gw
    finally:
        disconnect()
        loop.call_soon_threadsafe(server.cancel)
        thread.join(timeout=10)
        assert not thread.is_alive(), "Device Connect did not shut down"


def inv(dev, fn, params=None):
    from device_connect_agent_tools import invoke

    r = invoke(f"device({dev}).function({fn})", params or {})
    assert r.get("success"), r
    return r["result"]


def test_discovery_and_reference(mhs):
    from device_connect_agent_tools import discover

    ids = {d["device_id"] for d in discover("device(tbench-*)")["results"]}
    assert ids == {"tbench-fg", "tbench-laser", "tbench-coils", "tbench-camera", "tbench-bench"}
    ref = inv("tbench-coils", "describe")
    assert ref["device"]["type"] == "coil_driver"


def test_writes_are_checked_and_attributed_to_an_agent(mhs):
    r = inv("tbench-coils", "set", {"setting": "current_a", "value": 3.0, "reason": "too much"})
    assert r["ok"] is False and r["error_type"] == "safety_refused" and r["rule"] == "maximum"
    events = mhs.bench.activity.events()
    assert any(e["type"] == "action.refused" and e.get("actor", "").startswith("agent:") for e in events)


def test_agents_cannot_approve_over_mhs(mhs):
    from device_connect_agent_tools import discover, invoke

    names = {f["name"] for d in discover("device(tbench-*)")["results"] for f in d.get("functions", [])}
    assert not names & {"approve", "deny", "reset", "reconnect", "set_envelope"}
    r = invoke("device(tbench-bench).function(approve)", {"approval_id": "apr-x"})
    assert not r.get("success")
    # an approval-gated write stays gated
    for v in (0.5, 1.0):
        r = inv("tbench-coils", "set", {"setting": "current_a", "value": v})
        assert r["ok"], r
    inv("tbench-fg", "set", {"setting": "output_on", "value": 1})
    for v in (1.5, 2.0):
        r = inv("tbench-coils", "set", {"setting": "current_a", "value": v})
        assert r["ok"], r
    r = inv("tbench-coils", "set", {"setting": "current_a", "value": 2.4})
    assert r["error_type"] == "approval_required"
    assert inv("tbench-coils", "set", {"setting": "current_a", "value": 0.0})["ok"]
