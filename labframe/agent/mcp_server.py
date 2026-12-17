"""Serve a bench's tools over the Model Context Protocol (stdio).

Any MCP client (Claude Desktop, Claude Code, Cursor, and others) can then list
the bench's instruments, rehearse and run protocols, and change settings, with
the bench's safety envelopes, approvals, and ledger applying to everything it
does. Register it with, for example::

    claude mcp add labframe -- labframe mcp --sim --store ~/.labframe

The server speaks newline-delimited JSON-RPC 2.0 on stdin/stdout and has no
dependency beyond the standard library, so it runs anywhere the bench does.
Logs go to stderr; stdout carries protocol messages only.

Every call runs as an agent principal: the client's ``clientInfo.name`` only labels
it (``agent:<name>``, sanitized), is taken from the first ``initialize`` only, and
can't make the caller a person. There are no approve, deny, reset, or reconnect
tools; those are for people (dashboard with the operator token, CLI, Python).
"""

from __future__ import annotations

import json
import sys
from typing import IO, Any

from labframe import __version__
from labframe.agent.tools import ToolDispatcher, agent_actor

SUPPORTED_VERSIONS = ("2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05")

INSTRUCTIONS = (
    "This server controls a laboratory bench through Labframe. Start with list_instruments and "
    "describe_instrument to learn each instrument's safety envelope. Group work into a run with start_run "
    "(state a hypothesis) and finish with end_run (state a conclusion). Prefer protocols (list_protocols) over "
    "manual stepping, and rehearse_protocol before run_protocol. A safety_refused error means the bench "
    "protected the hardware: pick a value inside the envelope. approval_required means a person must approve; "
    "tell the user and retry after. Everything you do is recorded in the run's ledger under your name."
)


class McpServer:
    def __init__(self, dispatcher: ToolDispatcher, actor: str = "agent:mcp"):
        self.dispatcher = dispatcher
        self.actor = agent_actor(actor)
        self._named = False

    def handle(self, message: dict[str, Any]) -> dict[str, Any] | None:
        """Handle one JSON-RPC message; returns the response, or None for notifications."""
        if not isinstance(message, dict):
            return {"jsonrpc": "2.0", "id": None, "error": {"code": -32600, "message": "invalid request"}}
        method = message.get("method")
        msg_id = message.get("id")
        if msg_id is None:  # notification
            return None
        try:
            params = message.get("params") or {}
            if not isinstance(params, dict):
                raise _RpcError(-32602, "params must be an object")
            result = self._dispatch(method, params)
        except _RpcError as exc:
            return {"jsonrpc": "2.0", "id": msg_id, "error": {"code": exc.code, "message": str(exc)}}
        except Exception as exc:  # never let one bad request kill the server
            return {"jsonrpc": "2.0", "id": msg_id, "error": {"code": -32603, "message": f"internal error: {exc}"}}
        return {"jsonrpc": "2.0", "id": msg_id, "result": result}

    def _dispatch(self, method: str | None, params: dict[str, Any]) -> dict[str, Any]:
        if method == "initialize":
            requested = params.get("protocolVersion")
            version = requested if requested in SUPPORTED_VERSIONS else SUPPORTED_VERSIONS[0]
            info = params.get("clientInfo")
            client = info.get("name") if isinstance(info, dict) else None
            if client and isinstance(client, str) and not self._named:  # a session can't rename itself later
                self.actor = agent_actor(client)
                self._named = True
            return {
                "protocolVersion": version,
                "capabilities": {"tools": {"listChanged": False}},
                "serverInfo": {"name": "labframe", "version": __version__},
                "instructions": INSTRUCTIONS,
            }
        if method == "ping":
            return {}
        if method == "tools/list":
            return {"tools": self.dispatcher.schemas("mcp")}
        if method == "tools/call":
            name = params.get("name")
            if not isinstance(name, str):
                raise _RpcError(-32602, "tools/call needs a tool name")
            arguments = params.get("arguments") or {}
            if not isinstance(arguments, dict):
                raise _RpcError(-32602, "tools/call arguments must be an object")
            outcome = self.dispatcher.call(name, arguments, actor=agent_actor(self.actor))
            payload = outcome["result"] if outcome["ok"] else {k: v for k, v in outcome.items() if k != "ok"}
            if not isinstance(payload, dict):
                payload = {"result": payload}
            return {
                "content": [{"type": "text", "text": json.dumps(payload, indent=1, default=str)}],
                "structuredContent": payload,
                "isError": not outcome["ok"],
            }
        if method in ("resources/list", "prompts/list"):
            return {method.split("/")[0]: []}
        raise _RpcError(-32601, f"method not found: {method}")

    def serve(self, stdin: IO[str] | None = None, stdout: IO[str] | None = None) -> None:
        stdin = stdin or sys.stdin
        stdout = stdout or sys.stdout
        for line in stdin:
            line = line.strip()
            if not line:
                continue
            try:
                message = json.loads(line)
            except json.JSONDecodeError:
                self._write(stdout, {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "parse error"}})
                continue
            batch = message if isinstance(message, list) else [message]
            for m in batch:
                response = self.handle(m)
                if response is not None:
                    self._write(stdout, response)

    @staticmethod
    def _write(stdout: IO[str], obj: dict[str, Any]) -> None:
        stdout.write(json.dumps(obj, default=str) + "\n")
        stdout.flush()


class _RpcError(Exception):
    def __init__(self, code: int, message: str):
        super().__init__(message)
        self.code = code
