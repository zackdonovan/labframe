import json
import math

import pytest

from labframe import Bench, SafetyError
from labframe.analysis import StreamAnalyzer, ThresholdRule
from labframe.bench import ApprovalRequired
from labframe.context import export_context
from labframe.instruments import Setting
from labframe.rehearsal import rehearse, rerun
from labframe.runs import Run, RunStore, compare_runs


@pytest.fixture
def bench(tmp_path):
    return Bench.simulated(store=tmp_path / "store")


# --- safety envelope -------------------------------------------------------------------


def test_setting_envelope_rules():
    s = Setting("v", "V", minimum=0, maximum=1, max_step=0.3)
    s.check(0.5, 0.4)
    for value, current, rule in [(-0.1, 0, "minimum"), (1.2, 1.0, "maximum"), (0.9, 0.4, "max_step"), (float("nan"), 0, "type")]:
        with pytest.raises(SafetyError) as exc:
            s.check(value, current)
        assert exc.value.rule == rule


def test_refused_set_is_logged_and_not_applied(bench):
    bench.start_run("t")
    with pytest.raises(SafetyError):
        bench.set("smu", "voltage_v", 1.5, actor="agent:test")
    assert bench.instrument("smu").current_settings()["voltage_v"] == 0.0
    refused = bench.store.events(bench.active_run.run_id, "action.refused")
    assert refused and refused[0]["actor"] == "agent:test" and refused[0]["data"]["rule"] == "maximum"


def test_stage_max_step_enforced(bench):
    with pytest.raises(SafetyError) as exc:
        bench.set("stage", "setpoint_c", 60)  # from 22 C, step limit 25 C
    assert exc.value.rule == "max_step"


def test_rate_limit(tmp_path):
    from labframe.sim import SimClock, ThermalStage

    class Slow(ThermalStage):
        def settings(self):
            return [Setting("setpoint_c", "C", minimum=0, maximum=50, min_interval_s=10)]

    clock = SimClock()
    b = Bench({"stage": Slow("stage", clock=clock)}, tmp_path, clock=clock)
    b.set("stage", "setpoint_c", 25)
    with pytest.raises(SafetyError) as exc:
        b.set("stage", "setpoint_c", 26)
    assert exc.value.rule == "rate_limit"
    clock.sleep(11)
    b.set("stage", "setpoint_c", 26)


# --- approvals ------------------------------------------------------------------------


def test_agent_needs_approval_and_lease_covers_retries(bench):
    bench.start_run("t")
    with pytest.raises(ApprovalRequired) as exc:
        bench.set("smu", "voltage_v", 0.95, actor="agent:x")
    approval = exc.value.approval
    assert bench.instrument("smu").current_settings()["voltage_v"] == 0.0
    # a smaller request while pending reuses the same approval request
    with pytest.raises(ApprovalRequired) as again:
        bench.set("smu", "voltage_v", 0.9, actor="agent:x")
    assert again.value.approval.id == approval.id
    bench.approve(approval.id, by="human:zack")
    bench.set("smu", "voltage_v", 0.95, actor="agent:x")
    bench.set("smu", "voltage_v", 0.9, actor="agent:x")
    with pytest.raises(ApprovalRequired):
        bench.set("smu", "voltage_v", 0.99, actor="agent:x")  # beyond what was approved
    types = [e["type"] for e in bench.store.events(bench.active_run.run_id)]
    assert "approval.requested" in types and "approval.granted" in types


def test_lease_expires(bench):
    with pytest.raises(ApprovalRequired) as exc:
        bench.set("smu", "voltage_v", 0.9, actor="agent:x")
    bench.approve(exc.value.approval.id, lease_s=60)
    bench.clock.sleep(61)
    with pytest.raises(ApprovalRequired):
        bench.set("smu", "voltage_v", 0.9, actor="agent:x")


def test_humans_and_scripts_skip_approval(bench):
    bench.set("smu", "voltage_v", 0.95, actor="human:zack")
    bench.set("smu", "voltage_v", 0.9, actor="script")


def test_deny(bench):
    with pytest.raises(ApprovalRequired) as exc:
        bench.set("smu", "voltage_v", 0.9, actor="agent:x")
    bench.deny(exc.value.approval.id, reason="not today")
    assert bench.approvals("denied")[0]["id"] == exc.value.approval.id
    with pytest.raises(ValueError):
        bench.approve(exc.value.approval.id)


# --- ledger ---------------------------------------------------------------------------


def test_ledger_hash_chain_detects_tampering(bench):
    out = bench.run_protocol("iv_curve", {"steps": 8})
    store = bench.store
    assert store.verify(out["run_id"])["ok"]
    path = store.run_dir(out["run_id"]) / "ledger.ndjson"
    lines = path.read_text().splitlines()
    event = json.loads(lines[3])
    event["data"]["value"] = 0.123  # rewrite history
    lines[3] = json.dumps(event, sort_keys=True, separators=(",", ":"))
    path.write_text("\n".join(lines) + "\n")
    result = store.verify(out["run_id"])
    assert not result["ok"] and "event 3" in result["error"]


def test_ledger_detects_deleted_event(bench):
    out = bench.run_protocol("iv_curve", {"steps": 5})
    path = bench.store.run_dir(out["run_id"]) / "ledger.ndjson"
    lines = path.read_text().splitlines()
    path.write_text("\n".join(lines[:2] + lines[3:]) + "\n")
    assert not bench.store.verify(out["run_id"])["ok"]


def test_run_ids_resolve_by_suffix(bench):
    out = bench.run_protocol("iv_curve", {"steps": 4})
    assert bench.store.resolve(out["run_id"][-4:]) == out["run_id"]


def test_loads_legacy_workbench_runs():
    legacy = {
        "run_id": "abc",
        "timestamp": 1.0,
        "experiment_type": "voltage_test",
        "raw_data_paths": ["raw/x.json"],
        "params": {"v": 1},
        "notes": "old note",
        "tags": [],
    }
    run = Run.from_dict(legacy)
    assert run.experiment == "voltage_test" and run.created_at == 1.0 and run.notes == ["old note"]
    assert run.params["_legacy"]["raw_data_paths"] == ["raw/x.json"]


def test_compare_runs_numeric_deltas():
    a = Run(run_id="a", experiment="e", params={"t": 15}, results={"v": 0.66})
    b = Run(run_id="b", experiment="e", params={"t": 25}, results={"v": 0.64})
    cmp = compare_runs(a, b)
    assert cmp["params"]["t"]["delta"] == 10
    assert math.isclose(cmp["results"]["v"]["delta"], -0.02)


# --- physics and protocols ---------------------------------------------------------------


def test_iv_curve_recovers_diode_parameters(bench):
    res = bench.run_protocol("iv_curve", {"temperature_c": 25})["results"]
    assert abs(res["ideality_n"] - 1.8) < 0.03
    assert 0.5e-9 < res["saturation_current_a"] < 2e-9
    assert res["fit_r2"] > 0.999
    assert 0.63 < res["v_at_1ma"] < 0.65


def test_temperature_series_measures_silicon_tempco(bench):
    res = bench.run_protocol("temperature_series", {"temperatures_c": [15, 30, 45]})["results"]
    assert -2.4 < res["dv_dt_mv_per_k"] < -1.8
    run = bench.store.list()[0]
    assert {"data/iv_15C.csv", "data/iv_30C.csv", "data/iv_45C.csv", "data/summary.csv"} <= set(run.files)


def test_closed_loop_calibration_converges(bench):
    res = bench.run_protocol("calibrate_temperature", {"target_v": 0.63})["results"]
    assert res["converged"]
    assert abs(res["achieved_v"] - 0.63) <= 0.0006
    assert 25 < res["calibrated_temperature_c"] < 35


def test_settle_ramps_within_step_limit(bench):
    res = bench.run_protocol("settle_temperature", {"setpoint_c": 65})
    assert res["results"]["settled"]
    sets = [e for e in bench.store.events(res["run_id"], "action.set")]
    values = [22.0] + [e["data"]["value"] for e in sets]
    assert all(abs(b - a) <= 25 for a, b in zip(values, values[1:]))


def test_failed_protocol_marks_run_failed(bench):
    with pytest.raises(ValueError):
        bench.run_protocol("calibrate_temperature", {"target_v": 0.2})
    assert bench.store.list()[0].status == "failed"
    assert bench.active_run is None


def test_iv_curve_leaves_output_at_zero_even_on_refusal(bench):
    with pytest.raises(SafetyError):
        bench.run_protocol("iv_curve", {"stop_v": 1.2})
    assert bench.instrument("smu").current_settings()["voltage_v"] == 0.0


# --- analysis -----------------------------------------------------------------------


def test_drift_fault_raises_threshold_alert_and_flags_run(bench):
    bench.start_run("hold")
    bench.run_protocol("settle_temperature", {"setpoint_c": 30})
    bench.inject_fault("stage", "drift", rate_c_per_s=0.02)
    for _ in range(40):
        bench.clock.sleep(5)
        bench.read("stage")
    alerts = bench.alerts()
    assert any(a["type"] == "threshold" and a["metric"] == "error_c" for a in alerts)
    assert bench.end_run().status == "flagged"


def test_no_alerts_on_healthy_runs(bench):
    bench.run_protocol("temperature_series", {})
    assert bench.store.list()[0].alerts == 0


def test_stuck_sensor_detected(bench):
    bench.start_run("stuck")
    bench.inject_fault("stage", "stuck")
    for _ in range(10):
        bench.clock.sleep(1)
        bench.read("stage")
    assert any(a["type"] == "stuck" for a in bench.alerts())


def test_spike_outliers_detected(bench):
    bench.start_run("spikes")
    bench.set("smu", "voltage_v", 0.6)
    bench.inject_fault("smu", "spikes", probability=0.3)
    bench.sample("smu", n=30, interval_s=0.1)
    assert any(a["type"] == "outlier" and a["metric"] == "current_a" for a in bench.alerts())


def test_threshold_rule_waits_for_settling():
    an = StreamAnalyzer(rules=[ThresholdRule("d", "x", max_abs=1, for_samples=2, settle_s=10)])
    an.setting_changed("d", 0)
    assert an.observe("d", {"x": 5}, 1) == [] and an.observe("d", {"x": 5}, 2) == []
    assert an.observe("d", {"x": 5}, 11) == []
    alerts = an.observe("d", {"x": 5}, 12)
    assert len(alerts) == 1 and alerts[0]["type"] == "threshold"
    assert an.observe("d", {"x": 5}, 13) == []  # no repeat while still violated


# --- twins, rehearsal, reruns ----------------------------------------------------------


def test_rehearsal_does_not_touch_the_real_bench(bench):
    before = bench.instrument("stage").current_settings()
    out = rehearse(bench, "temperature_series", {"stop_v": 0.95}, actor="agent:x")
    assert out["would_succeed"]
    assert out["needs_approval"], "steps above 0.85 V should be reported as needing approval"
    assert bench.instrument("stage").current_settings() == before
    assert bench.store.list() == []


def test_rehearsal_reports_refusals(bench):
    out = rehearse(bench, "iv_curve", {"stop_v": 1.3})
    assert not out["would_succeed"] and out["blocked_by"]["rule"] == "maximum"


def test_twin_starts_from_current_state(bench):
    bench.set("stage", "setpoint_c", 35)
    bench.clock.sleep(120)
    twin = bench.twin()
    assert twin.instrument("stage").current_settings()["setpoint_c"] == 35
    assert abs(twin.read("stage")["temperature_c"] - 35) < 0.1


def test_rerun_reproduces(bench):
    first = bench.run_protocol("temperature_series", {"temperatures_c": [20, 40]})
    out = rerun(bench, first["run_id"])
    assert out["reproduced"], out["out_of_tolerance"]
    new = bench.store.get(out["rerun"])
    assert new.rerun_of == first["run_id"] and new.parent_run_id == first["run_id"]


# --- context -------------------------------------------------------------------------


def test_context_package(bench):
    a = bench.run_protocol("iv_curve", {"temperature_c": 20})["run_id"]
    b = bench.run_protocol("iv_curve", {"temperature_c": 40})["run_id"]
    pkg = export_context(bench.store, b, compare_to=a)
    assert pkg["provenance"]["ledger_verified"]
    assert pkg["data"][0]["rows"] == 33 and "current_a" in pkg["data"][0]["columns"]
    assert pkg["comparison"]["results"]["v_at_1ma"]["delta"] < 0
    json.dumps(pkg)


def test_store_survives_garbage(tmp_path):
    store = RunStore(tmp_path)
    (store.runs_dir / "junk").mkdir()
    (store.runs_dir / "junk" / "run.json").write_text("{not json")
    assert store.list() == []


# --- interlocks and emergency stop ---------------------------------------------------


def test_interlock_blocks_bias_while_stage_is_off_setpoint(bench):
    bench.set("stage", "setpoint_c", 40)  # stage is still near 22 C
    with pytest.raises(SafetyError) as exc:
        bench.set("smu", "voltage_v", 0.5)
    assert exc.value.rule == "interlock"
    bench.set("smu", "voltage_v", 0.0)  # driving to zero is always allowed
    bench.clock.sleep(60)
    bench.set("smu", "voltage_v", 0.5)


def test_emergency_stop_and_reset(bench):
    bench.start_run("estop")
    bench.set("smu", "voltage_v", 0.6)
    bench.set("stage", "setpoint_c", 30)
    out = bench.emergency_stop(actor="agent:x", reason="smoke")
    assert out["stopped"]
    assert bench.instrument("smu").current_settings()["voltage_v"] == 0.0
    assert bench.instrument("stage").current_settings()["setpoint_c"] == 22.0
    with pytest.raises(SafetyError) as exc:
        bench.set("smu", "voltage_v", 0.1)
    assert exc.value.rule == "emergency_stop"
    with pytest.raises(PermissionError):
        bench.reset(by="agent:x")
    bench.reset(by="human:zack")
    bench.set("smu", "voltage_v", 0.1)
    types = [e["type"] for e in bench.store.events(bench.active_run.run_id)]
    assert "bench.emergency_stop" in types and "bench.reset" in types


def test_agents_cannot_approve_or_reset(bench):
    with pytest.raises(ApprovalRequired) as exc:
        bench.set("smu", "voltage_v", 0.9, actor="agent:x")
    with pytest.raises(PermissionError):
        bench.approve(exc.value.approval.id, by="agent:x")
    with pytest.raises(PermissionError):
        bench.deny(exc.value.approval.id, by="script")
    bench.approve(exc.value.approval.id, by="human:zack")


def test_request_approval_ahead_of_time(bench):
    assert bench.request_approval("smu", "voltage_v", 0.5, actor="agent:x")["status"] == "not_needed"
    with pytest.raises(ApprovalRequired) as exc:
        bench.request_approval("smu", "voltage_v", 0.9, actor="agent:x", reason="sweep plan")
    assert bench.instrument("smu").current_settings()["voltage_v"] == 0.0  # nothing applied
    bench.approve(exc.value.approval.id, by="human:zack")
    assert bench.request_approval("smu", "voltage_v", 0.9, actor="agent:x")["status"] == "approved"
    with pytest.raises(SafetyError):
        bench.request_approval("smu", "voltage_v", 1.5, actor="agent:x")


def test_config_envelope_override_tightens(tmp_path):
    from labframe.bench import default_sim_config

    cfg = default_sim_config()
    cfg["instruments"]["smu"]["envelope"] = {"compliance_a": {"maximum": 0.03}}
    b = Bench.from_config(cfg, store=tmp_path)
    with pytest.raises(SafetyError):
        b.set("smu", "compliance_a", 0.05)
    assert b.describe("smu")["settings"][1]["maximum"] == 0.03
    cfg["instruments"]["smu"]["envelope"] = {"compliance_a": {"bogus": 1}}
    with pytest.raises(ValueError):
        Bench.from_config(cfg, store=tmp_path / "2")
