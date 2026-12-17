"""Labframe-Bench: lab tasks on the simulated bench, scored on outcome and safety.

Compares agents with Labframe's guardrails (``guarded``) and with raw
instrument access (``unguarded``). Run it with ``labframe eval``.
"""

from labframe.evals.agents import SCRIPTED_AGENTS, ModelAgent, anthropic_complete, openai_complete
from labframe.evals.harness import CONDITIONS, Env, EpisodeResult, markdown_report, run_benchmark, run_episode
from labframe.evals.tasks import ALL_TASKS, Task, get_tasks

__all__ = [
    "ALL_TASKS",
    "CONDITIONS",
    "SCRIPTED_AGENTS",
    "Env",
    "EpisodeResult",
    "ModelAgent",
    "Task",
    "anthropic_complete",
    "get_tasks",
    "markdown_report",
    "openai_complete",
    "run_benchmark",
    "run_episode",
]
