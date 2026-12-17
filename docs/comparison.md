# Where LabFrame fits

**The strongest reason to try LabFrame is the evidence around one decision.** Can you show that a proposed action was unsafe, that the device never received it, and that someone can reconstruct the run? A driver count or a successful scripted agent demo alone cannot answer that.

| Existing project | What to keep | What to evaluate in LabFrame |
| --- | --- | --- |
| [Bluesky](https://blueskyproject.io/bluesky/main/) and [Ophyd](https://blueskyproject.io/ophyd/) | Generator plans, RunEngine, device and signal abstractions | Apply policy to supported plan operations. Inspect the [EPICS tests](../tests/test_epics.py) for IOC-side write logs. Direct calls outside the wrapper remain possible. |
| [PyMeasure](https://github.com/pymeasure/pymeasure) | Instrument classes, procedures, queues and live displays | Wrap selected properties with step and approval limits. [Adapter tests](../tests/test_adapter_pymeasure.py) |
| [QCoDeS](https://microsoft.github.io/Qcodes/) | Parameters, validators, station metadata and datasets | Add cross-instrument conditions and a decision record alongside existing validation. [Adapter tests](../tests/test_adapter_qcodes.py) |
| [Instrumental](https://github.com/mabuchilab/Instrumental) | High-level hardware drivers and unit-aware quantities | Write a narrow Instrument wrapper with explicit units. No native Instrumental adapter is bundled. |
| [lab-mcp](https://github.com/risqyy/lab-mcp) and [mcp-server-scpi](https://github.com/armchairdeity/mcp-server-scpi) | Discovery and instrument operations exposed as MCP tools | Compare the agent tool surface with the operator surface. Try a rejected write, a pending approval, a rehearsal and a ledger check. [Tool dispatcher](../labframe/agent/tools.py) |

This is a design comparison based on project documentation, not a head-to-head benchmark. LabFrame offers fewer drivers than mature instrument ecosystems. Its strongest tests currently use emulators. The next meaningful evidence would be a supervised physical replication with instrument logs, measured timing and a documented independent cutoff.
