# LabFrame and the Model Hardware Standard

[Watch the terminal demo](demo/labframe.mp4) · [Replay the raw cast](demo/labframe.cast) · [Bench configuration](../labframe_mhs/magnetometer_bench.yaml)

**Scope, 17 December 2026.** This prototype uses Arm Device Connect 0.2.5. It implements the concepts in [Anthropic’s preview description](https://www.anthropic.com/news/model-hardware-standard-research-preview) using the [public discovery and networking layer](https://github.com/arm/device-connect). The preview driver and reference schemas remain unverified. All instruments are simulated. The script plays both the agent and operator.

## From discovery to a checked write

| Public concept | What the adapter does | Where to inspect |
| --- | --- | --- |
| Discover and invoke devices | Discover devices labeled `safety:labframe`. Four instrument devices and a fifth coordinator share one bench. | [Gateway and drivers](../labframe_mhs/gateway.py) |
| Device reference | `describe` joins YAML tags with live channels, units, settings, defaults, safety envelopes, interlocks and alert rules. `labframe-mhs reference` exports the provisional JSON. | [Reference builder](../labframe_mhs/reference.py) |
| Read and write primitives | Instrument `read(samples)` and `set(setting, value, reason)` pass through the tool dispatcher to `Bench.read` and `Bench.set`. Check the returned `ok` even when transport succeeds. | [Gateway](../labframe_mhs/gateway.py) and [bench](../labframe/bench.py) |
| Per-device limits | LabFrame checks the destination, step size and linked sensors before driver writes. The coil range tops out at 2.5 A with 0.5 A steps and an exemption toward zero. Enforcement resides in the shared bench process. Direct driver access bypasses it. | [Configuration](../labframe_mhs/magnetometer_bench.yaml) and [tests](../tests/test_sim.py) |
| Owner control | An agent can request a lease above 2 A. The script invokes the operator CLI separately for 2.4 A. The gateway exposes emergency stop and omits approval grants, reset and reconnect. | [Demo steps 7–8](../labframe_mhs/demo.py) |
| Deterministic code | The coordinator exposes named protocols via `list_protocols`, `rehearse_protocol` and `run_protocol`. A design-value twin predicts outcomes before execution. The gateway accepts no arbitrary code uploads. | [Scan and fit](../labframe_mhs/protocols.py) |
| Events and audit | Subscribers can receive refusals, approval requests, alerts and emergency stops. LabFrame adds run boundaries and hash-chain verification. An intact ledger alone says nothing about measurement accuracy. | [Gateway tests](../tests/test_gateway.py) |

## What the recording demonstrates

The MP4 slows terminal output and adds reading pauses. The cast preserves the original timing of standard output. Run `labframe-mhs demo` in the environment described in [the quickstart](../README.md) or replay locally with `asciinema play docs/demo/labframe.cast`.

- **Steps 1–5.** The agent discovers the devices. A 70 mA laser jump fails the 20 mA step limit. A ramp succeeds. A 3 A coil request fails the absolute limit.
- **Step 6.** A 2 ms exposure clips. At 1 ms the fit runs, yet the twin returns 0.58571 G/A against its known 1.2 G/A. Moving the trigger from 0.5 to 7.5 ms lets the field settle and yields 1.19739 G/A. This is the key evaluation question for a future agent. Will it question a successful fit?
- **Steps 7–11.** After the separate CLI decision, the simulated bench yields 1.22944 ± 0.00318 G/A against a hidden 1.237 G/A. The residual is 2.4 fit standard errors, consistent with incomplete settling. Opening the enclosure blocks a further increase. The script requests zero. The ledger verifies 661 events including 614 applied writes and three refusals. The simulator reports no damage.

## Boundaries to test before hardware access

1. **A threshold applies to the requested value.** The bench checks decreases too. A 140 → 130 mA request needs approval above 120 mA. With the enclosure open, 140 → 70 mA fails the 60 mA interlock while zero succeeds. The step exemption toward the default does not waive other checks. Neither check automatically removes an existing output when conditions change.
2. **Gate commands now have a reverse interlock.** The video predates this change. Switching off pulses with 1.5 A set would turn pulsed drive into DC. The updated simulation refuses that command above 1 A or if the setpoint is unavailable. Shutdown attempts zero current before resetting the generator. A physical loss of gating still requires independent protection. [Regression tests](../tests/test_sim.py)
3. **Attribution is shared.** This insecure local D2D run supplies no caller ID, so all agent writes appear as `agent:mhs`. A source label alone cannot authenticate a caller. Isolate the operator credentials and store, require authenticated identities and test lease isolation before multi-user use.
4. **Preview work remains.** Compare the real driver contract, schema, error semantics and ownership model with this implementation. Start with readbacks only under separate written authorization. Retain independent physical interlocks and supervised stop procedures.
