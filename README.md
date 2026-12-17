# LabFrame

**0.2.0rc1 is a release candidate. Validation so far covers simulation only. LabFrame has not yet been tested on physical hardware.**

**Rehearse an experiment, control what reaches an instrument, and verify the run afterward.** LabFrame puts Python scripts and MCP clients behind the same instrument limits. Keep your existing measurement drivers or start with the included simulators.

[Watch the 69-second calibration demo](https://github.com/zackdonovan/labframe/releases/download/v0.2.0rc1/labframe.mp4) · [Instrument guide](docs/instruments.md) · [Comparison](docs/comparison.md) · [Threat model](docs/threat-model.md)

## See a rejected command at the wire

From a checkout, use Python 3.11–3.13 in a fresh environment.

```bash
python -m pip install .
python examples/wire_check.py
```

```text
6 V refused | 0 extra writes | meter 2.000 V | ledger verified
```

The example starts a Rigol DP832 supply emulator and a Keysight 34461A meter emulator on local TCP sockets. It sets 2 V, requests 6 V against a 5 V limit, compares the supply's received writes, then measures the output independently. It fails if the write escapes, the reading changes or the refusal is missing. No hardware, model account or API key is needed.

## Rehearse and run a diode sweep

```python
from contextlib import closing
from labframe import Bench
from labframe.rehearsal import rehearse

with closing(Bench.simulated(store=".labframe")) as bench:
    plan = {"steps": 8}
    preview = rehearse(bench, "iv_curve", plan)
    if preview["would_succeed"] and not preview["needs_approval"]:
        run = bench.run_protocol("iv_curve", plan)
        print(run["results"])
        print(bench.store.verify(run["run_id"]))
```

`labframe verify all --store .labframe` checks the saved ledgers. For a simulated MCP server, configure a stdio client to run `labframe mcp --sim --store .labframe`. Use one controlling process per bench.

## Why rehearse?

A simulated magnetometer returned a plausible fit almost 50% low. The camera fired before the field settled. Moving the trigger from 0.5 to 7.5 ms recovered 1.197 G/A on a 1.2 G/A reference. The [walkthrough](docs/mapping.md) distinguishes this rehearsal from the final calibration and explains residual bias.

```bash
python -m pip install ".[mhs]"
labframe-mhs demo
```

The optional Device Connect demo uses an isolated simulation, scripted decisions and insecure discovery. Run it on an isolated network. The adapter is experimental. The core works without it.

## Safety boundary

Use reviewed configurations only. Python drivers and configurations are trusted code. An agent with shell or store access can bypass the controls. Approval rules depend on actor policy. Hash chains detect changes relative to a trusted record and do not authenticate unsigned history. Loss of power, failed outputs and disconnected cables require independent physical interlocks. The instruments here were tested against emulators. No physical validation is claimed.

[Testing and contributions](CONTRIBUTING.md) · [Release notes](CHANGELOG.md) · [MIT license](LICENSE)
