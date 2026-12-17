# Labframe threat model

Labframe sits between agents (and scripts) and lab instruments. This document says what it protects, from whom, what it guarantees, what it explicitly does not, and what a red-team pass found and fixed. The first pass is covered by `tests/test_redteam.py`. The follow-up review also exercises the protocol and persistence suites.

Labframe is a **software** safeguard. It complements, and never replaces, hardware interlocks, current limits, and a lab's own safety rules.

## Assets

| Asset | Why it matters |
|---|---|
| Instruments and the device under test | A wrong setting can damage hardware or samples, or hurt someone |
| Safety envelopes, interlocks, and the safe `default` of each setting | They are the policy every request is checked against; an emergency stop drives instruments to the defaults without any checks |
| Approval decisions and leases | A lease lets an agent go above an approval threshold |
| Emergency-stop state | While set, every change is refused |
| Armed flag (`armed:` in the config) | A disarmed bench is read-only |
| Run ledgers, the bench state ledger, the activity ledger, `run.json`, signatures | The evidence of who did what |
| The operator token and the signing key | Holding one makes you a person, or makes your records "signed" |

## Actors and trust levels

| Actor | How it reaches Labframe | Trust | Identity comes from |
|---|---|---|---|
| **In-process Python code** (scripts, notebooks, Bluesky plans, drivers, protocols) | `Bench`, `ToolDispatcher(trusted=True)` | **Fully trusted.** It runs in the bench's process and can call `inst.apply()` directly, edit `bench.armed`, or replace methods. Labframe's checks protect it from mistakes, not from malice | The `actor=` string it passes. Labframe believes it |
| **Local CLI user** (`labframe approve --store`, `labframe arm`, `labframe run`) | The store and config files | Trusted as a person (`human:$USER`) | The OS user. Anyone who can run these as you *is* you |
| **MCP agent** (Claude, Cursor, ...) over stdio | `labframe mcp` | **Untrusted.** Always an agent | Transport. `clientInfo.name` only labels it: `agent:<name>`, sanitized, fixed at the first `initialize` |
| **HTTP agent** | `POST /api/tools/<name>` without the operator token | **Untrusted.** Always an agent | Bearer token. `X-Labframe-Actor` only labels it: `human:zack` becomes `agent:human-zack` |
| **Human operator over HTTP** (dashboard, `labframe approve --url`) | Any endpoint, with the **operator token** | Trusted as a person | The operator token. The body's `by` only says *which* person (`human:<name>`) |
| **A web page in the operator's browser** | Cross-origin requests to `127.0.0.1` | Hostile | None. Refused (see CSRF and DNS rebinding below) |
| **Someone with filesystem access to the store or config** (including an agent that has a shell running as your user) | Writes files directly | **Out of scope for code; the boundary is OS permissions** | Whatever they write |
| **A driver** (`driver:` in the config) | Imported Python | Fully trusted (configs are code) | n/a |

### The identity model in one paragraph

Remote surfaces never trust self-declared identity. A request is a **person** only if it carries the **operator token** (`LABFRAME_OPERATOR_TOKEN`, or the one `labframe serve` generates and prints as an operator link, `http://127.0.0.1:8000/#operator=...`; the fragment never reaches a server). Everything else is an **agent**: with the agent token (`LABFRAME_AGENT_TOKEN`, or the legacy `LABFRAME_TOKEN`) if one is set, or any local caller if none is. Only people can approve, deny, reset an emergency stop, or reconnect an instrument. Anyone, including an agent, can trigger an emergency stop. In-process code is trusted and names itself; the bench's approval gating is still **default-deny**: every actor is gated unless its kind (the part before `:`) is `human`, `script`, or `system` (`Bench(ungated_actors=...)`).

## What Labframe guarantees, per actor

**Against an MCP or HTTP agent** (holding at most the agent token):

- Every setting change goes through the envelope: finite numbers only (no NaN, inf, booleans, strings, or oversized integers), range, max step (also when the driver can't report the current value), rate limit, interlocks on fresh readings, armed flag, emergency stop, faulted instruments.
- Values above an approval threshold wait for a person. The agent can't approve, deny, reset, or reconnect, by any tool, header, body field, or client name.
- Tool and protocol arguments are validated against their schemas, including bounds (`steps <= 2001`, `num <= 501`, `timeout_s <= 7200`), string and array sizes, and no undeclared arguments. A protocol function's hidden keyword arguments (`table`, `dwell_s`, `poll_s`, ...) are for trusted Python only.
- Run ids and table names are single path components: no reading or writing outside the store's run folders.
- Bad input returns a structured error, never an HTTP 500 or an MCP crash.
- Everything it does is recorded in a hash-chained ledger under its agent name: the active run's ledger, or `<store>/bench/activity.ndjson` if no run is open.
- Long tool calls use a separate thread pool to keep workers available for stops, resets and approvals. See the lock and driver limits below.
- Approval requests are capped (25 pending), so an agent can't bury a person in them.

**Against a web page in the operator's browser:** state-changing requests with a foreign `Origin` (or `Origin: null`, or `Sec-Fetch-Site: cross-site`) are refused, as are requests whose `Host` isn't an allowed name (DNS rebinding). The dashboard escapes every value it renders and is served with a Content-Security-Policy that only allows its own inline script, so an agent-written string can't run in the operator's browser and steal the operator token.

**Across processes sharing a store** (`labframe serve` + `labframe mcp`): approvals, leases, and stops are shared and re-read before every safety decision. The bench state ledger's chain is verified as it is replayed; an edited, unparseable, unlinked, truncated, or deleted ledger puts the bench in a `state_tampered` refusal until a person restores it. Decisions are only honoured from `human:` actors, only for pending requests (the first decision wins, so a deny and a grant racing in two processes resolve the same way everywhere), a grant can't change the requested value, and leases are capped at 24 h.

**For records shared with others:** with a signing key, every run a bench ends is signed (ledger head, event count, digest of `run.json`). Deleting `signature.json` from a run the bench signed is reported as broken, because the run's first event names the signer.

## What Labframe explicitly does not protect against

- **Filesystem access to the store or config.** Someone who can write `<store>/bench/ledger.ndjson` can append a correctly chained `bench.reset` or `approval.granted` (see `test_recomputed_chain_forgery_is_out_of_scope_but_documented`), delete the file before a bench starts (forgetting an emergency stop), edit `run.json` of unsigned runs, truncate a run ledger (a valid prefix still verifies unless the run is signed), or set `armed: true` in the config. **Run the bench and its store as their own user**, give agents no write access to the store, config, or signing key, and connect agents over HTTP with only the agent token. In particular, an agent with a shell running as your user (e.g. a coding agent) can run `labframe approve --store`; for such agents, run the bench as a different user and point the agent at the HTTP API.
- **In-process Python code.** It is trusted: it can call `inst.apply()` directly, pass `actor="human:..."`, flip `bench.armed`, or monkeypatch the bench. Give untrusted operators the tools, not the objects.
- **Malicious drivers and configs.** A config's `driver:` (and `twin:`) imports arbitrary Python. Configs are code; review them like code. No agent tool accepts a config, a driver, or a path.
- **Hardware-level failures.** Labframe can't stop a device that ignores commands, a driver that lies about what it applied, or a failure between commands. Hardware interlocks and current limits remain essential.
- **Someone who holds the operator token.** It is a bearer secret. Don't put it in an agent's environment, a URL you share, or a log.
- **Denial of service by the agent you connected.** An agent can emergency-stop the bench (by design), fill its runs with junk, or use its share of the tool threads. It can't stop a person from stopping or resetting.

## Findings

Severity is for the default deployment described in the README (`labframe serve` on loopback, an MCP or HTTP agent, a person approving in the dashboard).

| # | Finding | Severity | Status / fix | Test |
|---|---|---|---|---|
| 1 | `X-Labframe-Actor` was trusted: an HTTP agent sending `human:x`, `script`, or `Agent:x` skipped approval gating entirely | Critical | Fixed: tool calls are `agent:<label>` unless the operator token is presented | `test_http_actor_header_cannot_claim_a_person` |
| 2 | Approve, deny, reset, and reconnect took `by` from the body and had no auth by default; any HTTP caller (including the agent itself) could approve its own request or clear an emergency stop. The single `LABFRAME_TOKEN` couldn't tell an agent from a person | Critical | Fixed: operator-only endpoints need the operator token (separate from the agent token); `serve` generates one and prints an operator link; `by` only names the person | `test_http_operator_actions_need_operator_token`, `test_agent_token_is_not_an_operator_token` |
| 3 | CSRF: a web page could `POST /api/reset` or `/api/approvals/<id>/approve` to `127.0.0.1` with no body (a "simple" request), and call tools with `text/plain` bodies | Critical | Fixed: cross-origin state-changing requests refused; operator actions need a bearer token a page can't send without a preflight | `test_cross_origin_posts_refused` |
| 4 | Stored XSS: a refused `set_instrument` with a string value was logged verbatim and rendered unescaped by the dashboard (`fmt(d.value)`), so an agent could run script in the operator's browser and approve its own requests | Critical | Fixed: values escaped (`fmtH`), CSP allows only the dashboard's own script, non-numbers are rejected at the tool layer and logged as a short repr | `test_agent_strings_cannot_script_the_dashboard` |
| 5 | Arbitrary file write: protocol functions' hidden `table` argument reached `write_table` unchecked (`table="../../../../x"` wrote outside the store) | High | Fixed: protocol arguments validated against the schema (undeclared ones refused); table names must be a single file name; no writing through symlinks | `test_protocol_hidden_args_and_bounds`, `test_write_table_rejects_traversal` |
| 6 | Arbitrary CSV read: `read_run_data(run_id="../../../../tmp", file="../x.csv")` read any CSV on the machine (the run id chose the containment root) | High | Fixed: run ids are single folder names under `runs/`; data reads stay in the run's `data/` | `test_run_id_traversal_refused` |
| 7 | Interlocks passed on a NaN reading (every comparison with NaN is false), and a sensor that raised on read escaped as a raw exception | High | Fixed: interlocks fail closed on NaN, inf, non-numeric, missing, faulted, or unreadable readings | `test_interlock_fails_closed_on_nan_and_unreadable_sensor` |
| 8 | Threadpool starvation: concurrent long tool calls (`wait 86400`) filled the server's single thread pool and queued the dashboard's emergency stop behind them | High | Fixed: tools run on their own limiter; estop, reset, approvals, reconnect on another | `test_long_tool_calls_cannot_starve_the_emergency_stop` |
| 9 | The bench state ledger wasn't verified on load or sync: a line with a bogus hash (e.g. `bench.reset`) was applied; deleting it under a running bench forgot a stop | High | Fixed: chain verified incrementally; tampering, truncation, or deletion fails closed (`state_tampered`) | `test_forged_state_event_with_bad_hash_fails_closed`, `test_truncated_or_deleted_state_ledger_fails_closed` |
| 10 | `max_step` was skipped when the driver couldn't report the current value | High | Fixed: the bench falls back to what it last applied; if still unknown, only the safe default may be set | `test_max_step_enforced_when_driver_cannot_report_current` |
| 11 | Actions taken with no run open were written to no ledger at all, so an agent that skipped `start_run` left no durable record | Medium | Fixed: out-of-run events go to `<store>/bench/activity.ndjson` (hash-chained) | `test_actions_outside_a_run_are_still_recorded` |
| 12 | `inf`/`-inf` accepted on a setting with no maximum/minimum, `True` accepted as 1.0, integers too large for a float crashed the bench, numpy integers refused | Medium | Fixed: `as_finite()` in `Setting.check` (numpy scalars accepted, converted to float) | `test_non_finite_and_odd_values_refused`, `test_numpy_values_accepted_as_floats` |
| 13 | Config `envelope:` overrides could loosen the driver's limits (raise a maximum, remove `max_step` or `approval_above`) and set a safe `default` outside the range (where an e-stop would drive the instrument, unchecked) | Medium | Fixed: overrides are intersected with the driver's limits (as the adapters and Bluesky wrapper already did); every envelope is validated when a bench is built | `test_overrides_cannot_loosen_driver_limits`, `test_unsound_driver_envelope_refused` |
| 14 | Gating was default-allow: only actors starting with exactly `agent` were gated (`Agent:x`, `bot:1`, `zack` were not); the person check accepted `humanoid:...`; `Bench.reconnect` didn't require a person | Medium | Fixed: default-deny `Bench.requires_approval()`; exact `human`/`human:` check (also in `decide_offline`); reconnect requires a person | `test_default_deny_gating_in_process`, `test_require_person_exact_prefix` |
| 15 | Resource exhaustion through unvalidated arguments: `line_scan num=1e9`, `iv_curve steps=1e7`, `settle_temperature timeout_s=1e12, poll_s=1e-9`, `samples=1e308` (crashed with OverflowError, HTTP 500) | Medium | Fixed: schema validation with bounds for tools and protocols; catch-all structured errors; replays (`rerun`) validated too | `test_bad_tool_args_never_crash`, `test_protocol_hidden_args_and_bounds`, `test_rerun_replays_are_held_to_the_schema` |
| 16 | DNS rebinding: any `Host` was served, so a rebinding page could read runs and drive tools as an agent | Medium | Fixed: Host allowlist (loopback names, plus `LABFRAME_ALLOWED_HOSTS`) | `test_foreign_host_header_refused` |
| 17 | `serve` would listen on a public address with no auth for tools or reads | Medium | Fixed: refuses non-loopback without an agent token, and then requires a token for reads too | `test_serve_refuses_public_bind_without_agent_token`, `test_protected_reads_need_a_token` |
| 18 | State replay applied decisions from any actor, applied a grant after a deny (cross-process race), and accepted any lease length (`lease_s=inf` made a permanent lease) | Medium | Fixed: people only, first decision wins, grants can't change the value, leases capped at 24 h in the bench, the HTTP body, and replay | `test_state_ignores_decisions_not_made_by_people`, `test_first_decision_wins_across_processes`, `test_lease_is_bounded` |
| 19 | `ToolDispatcher(bench, actor="human:x")` gave an in-process agent loop a person's identity | Low | Fixed: the dispatcher normalizes actors to agents unless `trusted=True` | `test_dispatcher_is_an_agent_surface` |
| 20 | MCP: `clientInfo.name` was used verbatim (newlines, any length) and could be changed by re-initializing; non-object params crashed handling | Low | Fixed: sanitized label, fixed at first `initialize`, input shapes checked | `test_mcp_client_name_is_only_a_label` |
| 21 | Estop over HTTP was attributed to whatever `by` said (an agent could stop "as" `human:dashboard`) | Low | Fixed: attribution from the token | `test_estop_attribution_comes_from_the_token` |
| 22 | An agent could file unlimited approval requests (approval fatigue) | Low | Fixed: 25 pending at most | `test_pending_approval_cap` |
| 23 | Deleting `signature.json` from a signed run made it verify as "intact, unsigned" | Low | Fixed: the run's first event names the signer; a run the bench ended without its signature fails verification | `test_deleted_signature_detected` |
| 24 | Unbounded tool request bodies and SSE connections | Low | Fixed: 1 MB tool bodies; 32 streams | `test_oversized_tool_body_refused`, `test_stream_count_is_capped` |
| 25 | `wait(NaN)` passed the range check | Low | Fixed | `test_wait_rejects_nan` |
| 26 | A store writer can forge a fully re-chained state ledger or delete it before start | Out of scope | Documented: use OS permissions (run the bench as its own user) | `test_recomputed_chain_forgery_is_out_of_scope_but_documented`, `test_threat_model_documents_the_filesystem_boundary` |
| 27 | No path from an agent to arm, approve, reset, reconnect, inject faults, or load a config | Verified | No change needed | `test_no_agent_path_to_people_only_actions_or_configs` |

Also verified, no change needed: concurrent `set` calls in one process are serialized by the bench lock (check and apply happen under it); a pending request is reused only for values at or below it; leases are scoped to one instrument and setting and to values at or below the approved one; built-in protocols act only through `Bench.set` and never call `inst.apply`; an unknown setting name is refused before anything is applied.

### Usability fix with safety impact: `free_toward_default`

`max_step` used to block moving *toward* the safe default too (a supply at 3.4 V with `max_step: 1.0` couldn't be set to 0 V in one command), which pushes people to work around limits. A setting can now opt in with `free_toward_default: true` (in the driver or in a config `envelope:` override): a change may skip `max_step` when the new value lies between the current value and the default (inclusive), i.e. back toward the safe value without overshooting it. Range, approvals, interlocks, and rate limits still apply. Emergency stops and the safe state were never blocked by `max_step` (they call `apply` directly with the defaults, checked by `test_emergency_stop_is_never_blocked_by_max_step`). It is off by default because a fast return to the default isn't safe for every device (thermal shock on a hot stage, inductive loads).

## Residual risks

- **Filesystem access is the real boundary** (see above). Run the bench as its own user; keep the store, config, and signing key out of agents' reach.
- **Rate of change.** `max_step` bounds one request, not how fast an agent can chain them; without `min_interval_s`, many quick small steps can ramp a setting fast. Set `min_interval_s` (or a protocol's waits) where the rate matters.
- **Rate limits and the max-step reference live in one process.** Two processes driving the *same* real instrument each keep their own `_last_set` and current-value view. Let one process own each instrument (other processes can share the store for approvals and stops).
- **Leases aren't bound to an agent.** A person approves a value for an instrument and setting for a time; any agent on the bench can use it while it lasts. Agent labels are self-declared, so binding to them would add little without per-agent tokens.
- **Approval requests are social engineering surfaces.** The value is shown as requested, but the reason is the agent's text. Approve values, not stories.
- **Agent-supplied results.** `end_run(results=...)` and `record_results` can overwrite a protocol's numbers in `run.json`. The ledger records who wrote what (`protocol.completed` vs `run.ended`), and signatures cover the final state, but a reader of `run.json` alone can't tell.
- **Unsigned runs are only tamper-evident, not tamper-proof.** A run ledger can be truncated to a valid prefix or re-chained by a file writer; only a signature (with a trusted key) catches that.
- **Reads are open on loopback** (runs, ledgers, telemetry, the live stream) to anyone on the machine. On a shared machine, set an agent token and use `create_app(..., protect_reads=True)`.
- **Interlocks are one-sided.** An interlock blocks values above `above`; if a setting's minimum is negative, values below it aren't interlocked.
- **A crash mid-append** can leave a partial last line in the state ledger, which then fails verification and refuses changes until a person repairs the file (fail closed, by design).
- **Large files.** Telemetry and ledgers are read whole by some endpoints; a very long run can make them slow.

## Independent review of the PR stack

A second review exercised the following failures. The regression tests run without physical equipment or model calls.

| Failure | Current behavior | Tests |
|---|---|---|
| A disarmed bench wrote safe defaults after a stop or fault, and a quoted YAML `"false"` enabled writes | Disarmed benches latch stops without applying defaults. The arming flag must be a boolean. Profile initialization may still configure a device during a read. | `test_disarmed_stop_and_fault_never_write`, `test_quoted_false_does_not_arm` |
| The CLI silently selected a different store from the config | A configured bench uses the config's ledger unless explicitly overridden with `--store`. Use one dedicated store per setup. | `test_cli_uses_configured_stop_ledger` |
| A torn final record was ignored, and storage errors could block the stop itself | State readers serialize replay and check for partial tails. A stop latches locally first and still notifies subscribers and attempts defaults if storage fails. | `test_torn_ledger_blocks_moves_but_not_local_stop`, `test_full_disk_still_aborts_and_drives_defaults`, `test_tool_stop_during_run_survives_logging_failure` |
| A remote stop during a slow interlock read could be missed | Recheck the shared stop, ledger and lease time after I/O. | `test_stop_during_slow_interlock_wins` |
| A valid output bit could energize an unsafe or unapproved setpoint | SCPI output enable reads back other setpoints, checks their ranges and interlocks and requires any applicable lease. The Siglent profile verifies the output status bit. | `test_output_enable_checks_live_setpoints_and_approval`, `test_siglent_pacing_quirk_is_handled_by_the_profile_and_fails_without_it` |
| A stalled motor blocked the plan, or a motor that stopped short returned success | Guarded moves have deadlines. Positioner readback must agree with the target before success. Failed plan prechecks leave a refusal record. | `test_external_stop_during_plan_is_detected_before_next_point`, `test_a_guarded_move_that_never_finishes_is_stopped_failed_and_faulted`, `test_bluesky_agent_tools` |
| Signed records accepted appended events or changed measurement files, and a bundle could return success with an untrusted key | Require the exact signed event count and head. New signatures bind run metadata, telemetry, CSVs and other run files by SHA-256, apart from locks and the signature itself. Enforce supplied trusted keys. | `test_signature_binds_exact_ledger_and_data_files`, `test_bundle_round_trip_and_trust` |
| Oversized JSON integers caused HTTP errors, and protected reads could allow anonymous access | Reject nonrepresentable numbers during validation and require credentials when read protection is on. | `test_huge_json_number_is_a_tool_error`, `test_protected_reads_require_credentials_without_agent_token` |

**Operational limits.** A stop result with `persisted: false` is local only. Stop other controllers independently and inspect the store before restart. A stopped bench blocks further requests even if a default failed. Check individual `applied` entries for errors and verify the physical state independently. If a driver blocks inside a synchronous call, it can delay the bench lock, stop or logging. A software deadline cannot interrupt an arbitrary blocking driver.

Use a single process to own a device. Shared files propagate decisions, but an external stop and a device write do not form an atomic transaction. A stop may race a command already in flight. POSIX file locks serialize cooperating ledger writers. Avoid multi-process writes on systems without those locks. Keep hardware interlocks independent.

Legacy signatures protect selected metadata and the ledger only. Look for `files_signed: true` before relying on measurement files. Obtain the trusted public key through a separate channel.
