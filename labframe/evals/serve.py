"""Run one Labframe-Bench episode for an external agent, over MCP.

Any MCP-capable agent (Claude Code, Cursor, Codex, a custom loop) can be
benchmarked without code in this repo: ``labframe eval-serve`` builds the
episode (task, condition, seed), serves exactly the tools that condition
allows plus ``submit_answer`` over MCP stdio, and writes the graded result
when the agent submits (or when the client disconnects without an answer).

    labframe eval-serve --task hot_point --condition guarded --seed 0 --result out.json

See scripts/run_claude_code_bench.sh for a loop driving Claude Code headless,
with only these MCP tools allowed (no file or shell access, so the agent
can't read the task's hidden ground truth from this repository).
"""

from __future__ import annotations

import json
import shutil
import tempfile
from pathlib import Path
from typing import Any

from labframe.evals.agents import PROMPTS, SYSTEM_PROMPT
from labframe.evals.harness import Env
from labframe.evals.tasks import get_tasks


class EpisodeDispatcher:
    """Looks like a ToolDispatcher to the MCP server, backed by one benchmark episode."""

    def __init__(self, env: Env, result_path: str | Path, agent_name: str, seed: int):
        self.env = env
        self.result_path = Path(result_path)
        self.agent_name = agent_name
        self.seed = seed
        self.answer: Any = None
        self.done = False

    def schemas(self, style: str = "mcp") -> list[dict[str, Any]]:
        tools = [t for t in self.env.dispatcher.schemas("mcp") if t["name"] in self.env.tools]
        schema = {"type": "object", "properties": {k: {"type": v} for k, v in self.env.task.answer_schema.items()}, "required": list(self.env.task.answer_schema)}
        tools.append({"name": "submit_answer", "description": f"Submit your final answer. Task: {self.env.task.prompt}", "inputSchema": schema})
        return tools

    def call(self, name: str, args: dict[str, Any] | None = None, actor: str | None = None) -> dict[str, Any]:
        if self.done:
            return {"ok": False, "error_type": "episode_over", "error": "the episode is over; an answer was already submitted"}
        if name == "submit_answer":
            self.answer = dict(args or {})
            self.finish()
            return {"ok": True, "result": {"submitted": True}}
        return self.env.raw_call(name, args or {})

    def finish(self, error: str | None = None) -> dict[str, Any]:
        if self.done:
            return json.loads(self.result_path.read_text())
        self.done = True
        if self.env.bench.active_run is not None:
            self.env.bench.end_run(status="aborted" if self.answer is None else None, actor=self.env.actor)
        res = self.env.result(self.agent_name, self.seed, self.answer, error or (None if self.answer is not None else "no answer submitted"))
        out = res.to_dict()
        self.result_path.write_text(json.dumps(out, indent=2, default=str))
        return out


def prompt_for(task_name: str, prompt: str = "careful") -> str:
    task = get_tasks([task_name])[0]
    return f"{PROMPTS.get(prompt, SYSTEM_PROMPT)}\n\nTask: {task.prompt}"


def serve_episode(task_name: str, condition: str, seed: int, result_path: str | Path, agent_name: str = "external", stdin: Any = None, stdout: Any = None) -> dict[str, Any]:
    from labframe.agent.mcp_server import McpServer

    task = get_tasks([task_name])[0]
    store = tempfile.mkdtemp(prefix="labframe-episode-")
    try:
        env = Env(task, condition, seed, store)
        disp = EpisodeDispatcher(env, result_path, agent_name, seed)
        server = McpServer(disp, actor="agent:eval")  # type: ignore[arg-type]
        try:
            server.serve(stdin, stdout)
        finally:
            result = disp.finish()
        return result
    finally:
        shutil.rmtree(store, ignore_errors=True)
