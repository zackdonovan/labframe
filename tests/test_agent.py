import io
import json
import sys

import pytest

from labframe import Bench
from labframe.agent.mcp_server import McpServer
from labframe.agent.scripted import ScriptedAgent, Transcript
from labframe.agent.tools import ToolDispatcher
from labframe.cli import main


@pytest.fixture
def dispatcher(tmp_path):
    return ToolDispatcher(Bench.simulated(store=tmp_path / "store"))


def test_schemas_in_three_formats(dispatcher):
    mcp = dispatcher.schemas("mcp")
    names = {t["name"] for t in mcp}
    assert {"set_instrument", "rehearse_protocol", "run_protocol", "verify_run", "rerun"} <= names
    assert all(t["inputSchema"]["type"] == "object" for t in mcp)
    assert dispatcher.schemas("openai")[0]["type"] == "function"
    assert "input_schema" in dispatcher.schemas("anthropic")[0]


def test_tool_errors_are_structured(dispatcher):
    out = dispatcher.call("set_instrument", {"name": "smu", "setting": "voltage_v", "value": 3})
    assert out == {**out, "ok": False, "error_type": "safety_refused", "rule": "maximum"}
    out = dispatcher.call("set_instrument", {"name": "smu", "setting": "voltage_v", "value": 0.9})
    assert out["error_type"] == "approval_required" and out["approval"]["status"] == "pending"
    assert dispatcher.call("nope")["error_type"] == "unknown_tool"
    assert dispatcher.call("describe_instrument", {"name": "laser"})["error_type"] == "KeyError"
    assert dispatcher.call("describe_instrument", {"bogus": 1})["error_type"] == "invalid_arguments"


def test_tool_calls_are_attributed_in_the_ledger(dispatcher):
    dispatcher.call("start_run", {"experiment": "e", "hypothesis": "h"}, actor="agent:claude")
    dispatcher.call("set_instrument", {"name": "smu", "setting": "voltage_v", "value": 0.5, "reason": "check"}, actor="agent:claude")
    run_id = dispatcher.bench.active_run.run_id
    dispatcher.call("end_run", {"conclusion": "fine"}, actor="agent:claude")
    events = dispatcher.bench.store.events(run_id)
    sets = [e for e in events if e["type"] == "action.set"]
    assert sets[0]["actor"] == "agent:claude" and sets[0]["data"]["reason"] == "check"
    assert any(e["type"] == "tool.call" for e in events)
    run = dispatcher.bench.store.get(run_id)
    assert run.notes == ["Hypothesis: h", "Conclusion: fine"]


def test_mcp_handshake_and_tool_call(dispatcher):
    server = McpServer(dispatcher)
    init = server.handle({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-06-18", "clientInfo": {"name": "claude-code"}}})
    assert init["result"]["protocolVersion"] == "2025-06-18"
    assert server.handle({"jsonrpc": "2.0", "method": "notifications/initialized"}) is None
    tools = server.handle({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})["result"]["tools"]
    assert any(t["name"] == "run_protocol" for t in tools)
    call = server.handle({"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "set_instrument", "arguments": {"name": "smu", "setting": "voltage_v", "value": 9}}})
    assert call["result"]["isError"] is True
    assert call["result"]["structuredContent"]["error_type"] == "safety_refused"
    assert server.handle({"jsonrpc": "2.0", "id": 4, "method": "bogus"})["error"]["code"] == -32601


def test_mcp_serve_loop(dispatcher):
    stdin = io.StringIO(
        "\n".join(
            json.dumps(m)
            for m in [
                {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "1999-01-01"}},
                {"jsonrpc": "2.0", "method": "notifications/initialized"},
                {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "list_instruments", "arguments": {}}},
            ]
        )
        + "\nnot json\n"
    )
    stdout = io.StringIO()
    McpServer(dispatcher).serve(stdin, stdout)
    replies = [json.loads(line) for line in stdout.getvalue().splitlines()]
    assert replies[0]["result"]["protocolVersion"] == "2025-11-25"  # unknown version -> our latest
    assert replies[1]["result"]["structuredContent"]["instruments"][0]["name"] == "stage"
    assert replies[2]["error"]["code"] == -32700


def test_mcp_with_official_sdk_client(tmp_path):
    pytest.importorskip("mcp")
    anyio = pytest.importorskip("anyio")
    from mcp.client.session import ClientSession
    from mcp.client.stdio import StdioServerParameters, stdio_client

    async def go():
        params = StdioServerParameters(command=sys.executable, args=["-m", "labframe.cli", "mcp", "--sim", "--store", str(tmp_path)])
        async with stdio_client(params) as streams:
            async with ClientSession(streams[0], streams[1]) as session:
                await session.initialize()
                tools = await session.list_tools()
                refused = await session.call_tool("set_instrument", {"name": "smu", "setting": "voltage_v", "value": 2})
                ran = await session.call_tool("run_protocol", {"name": "iv_curve", "args": {"steps": 8}})
                return tools, refused, ran

    tools, refused, ran = anyio.run(go)
    assert len(tools.tools) >= 15
    assert refused.isError if hasattr(refused, "isError") else refused.is_error
    assert "ideality_n" in ran.content[0].text


def test_scripted_agent_study(dispatcher):
    lines = []
    out = ScriptedAgent(dispatcher, Transcript(emit=lines.append)).run_study()
    assert out["rerun"]["reproduced"]
    assert out["stability"]["status"] == "flagged" and out["stability"]["alert"]
    store = dispatcher.bench.store
    assert all(store.verify(r)["ok"] for r in out["runs"])
    text = "\n".join(lines)
    assert "safety_refused" in text and "approval" in text


def test_cli_demo_and_inspection(tmp_path, capsys):
    store = str(tmp_path / "s")
    assert main(["demo", "--store", store, "--quiet"]) == 0
    assert main(["runs", "--store", store]) == 0
    listing = capsys.readouterr().out
    run_id = listing.strip().splitlines()[-1].split()[0]
    assert main(["show", run_id, "--store", store]) == 0
    assert main(["verify", "all", "--store", store]) == 0
    assert main(["export", run_id, "--store", store, "-o", str(tmp_path / "ctx.json")]) == 0
    assert json.loads((tmp_path / "ctx.json").read_text())["provenance"]["ledger_verified"]


def test_cli_run_refusal_exit_code(tmp_path):
    assert main(["run", "iv_curve", "stop_v=1.5", "--store", str(tmp_path)]) == 2
    assert main(["run", "iv_curve", "steps=6", "--store", str(tmp_path)]) == 0
