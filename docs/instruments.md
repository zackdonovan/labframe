# Instrument guide

## Pick the narrowest interface

| Entry point | Contract |
| --- | --- |
| `Bench.simulated(store=...)` | Local diode experiment and simulated clock |
| `Bench.from_config(path, store=...)` | Load a trusted YAML file. Drivers are imported as Python code. |
| `bench.describe(name)`, `bench.read(name)` | Inspect units and limits, then acquire a reading. Reads can change measurement configuration. |
| `bench.set(name, setting, value, actor=..., reason=...)` | Check state, limits, interlocks and policy before applying a number. Handle `SafetyError`, `ApprovalRequired` and `InstrumentFault` separately. |
| `bench.start_run(...)`, `bench.end_run(...)` | Save actions and decisions. Raw telemetry is separate. Verify with `bench.store.verify(run_id)`. |
| `bench.emergency_stop()`, `bench.close()` | Stop attempts configured defaults and latches the bench. Inspect errors. Closing releases resources and does not switch off outputs. |

Use an agent principal for programmatic approval tests. The Python API trusts its caller. Give untrusted clients only the constrained MCP interface with an isolated store and operator credentials.

## Meter and supply

The [wire example](../examples/wire_check.py) uses [a typed 34461A driver](../labframe/drivers.py). It asks for identity before each DC voltage measurement, optionally checks a serial number, and rejects invalid or overload readings. The SCPI query selects DC voltage and auto range. Reserve the meter for this task. The [Rigol profile](../labframe/profiles/rigol-dp800.yaml) defines CH1 commands, numeric limits and readback. The profile's 5 V ceiling is an example. A particular load may require much less.

For real devices, compare the exact model and firmware with the [Keysight 34461A documentation](https://www.keysight.com/us/en/product/34461A/digital-multimeter-6-digit-truevolt-dmm.html) and the DP800 programming guide for your model. Review initialization commands before probing. Use an isolated load, independent current limits, verified output-off behavior and an operator present. Generated configs from `labframe connect` start disarmed. Handwritten configs should explicitly set `armed: false`. Some profiles initialize measurement modes even during probing. Never expose arbitrary SCPI to an agent.

## Add a driver

Start with [the custom instrument example](../examples/custom_instrument.py). Declare channels and units, implement bounded reads, and expose only the settings required. Specify a default, range and maximum step for each output. Track actual setpoints, verify writes, and check dormant setpoints before enabling outputs. Raise an OSError for broken links or unusable data. Use a fresh emulator to test rejection, timeouts, failed readback and shutdown order before connecting equipment.

An interlock can specify `above` or `below`. The [calibration configuration](../labframe_mhs/magnetometer_bench.yaml) guards both coil current and the generator switch. Its explicit `shutdown_order` removes current first. This protects mediated requests only. A broken gate cable still needs a hardware cutoff.
