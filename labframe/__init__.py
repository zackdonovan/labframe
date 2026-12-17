"""Labframe: an agent-native control plane for laboratory instruments.

Instruments sit behind a typed, safety-enforced interface; every action an agent,
script, or person takes is written to a tamper-evident run ledger; and the same
experiment can be rehearsed on a simulated twin before it touches hardware.
"""

from labframe.bench import ApprovalRequired, Bench, InstrumentFault, Interlock
from labframe.instruments import Channel, Instrument, SafetyError, Setting
from labframe.runs import Run, RunStore

__version__ = "0.2.0rc1"

__all__ = [
    "ApprovalRequired",
    "Bench",
    "InstrumentFault",
    "Interlock",
    "Channel",
    "Instrument",
    "Run",
    "RunStore",
    "SafetyError",
    "Setting",
    "__version__",
]
