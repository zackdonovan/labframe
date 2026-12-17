import tempfile

import pytest

import labframe_mhs.protocols  # noqa: F401
from labframe.bench import ApprovalRequired, Bench
from labframe.instruments import SafetyError
from labframe_mhs.cli import DEFAULT_CONFIG
from labframe_mhs.protocols import fit_coil
from labframe_mhs.reference import reference_file
from labframe_mhs.sim import apply_as_built, damage, ground_truth


def bench(config=DEFAULT_CONFIG, delay=7.5, exposure=1.0):
    b = Bench.from_config(config, store=tempfile.mkdtemp())
    apply_as_built(b)
    for d, s, v in [("fg", "rep_rate_hz", 10), ("fg", "pulse_width_ms", 10), ("fg", "trigger_delay_ms", delay), ("fg", "output_on", 1),
                    ("camera", "exposure_ms", exposure)]:
        b.set(d, s, v, actor="human")
    for v in (20, 40, 60, 70):
        b.set("laser", "current_ma", v, actor="human")
    return b


def test_calibration_recovers_as_built_coils():
    b = bench()
    res = b.run_protocol("coil_calibration", {}, actor="human")["results"]
    truth = ground_truth(b.instruments["coils"])
    assert res["coil_constant_g_per_a"] == pytest.approx(truth["coil_constant_g_per_a"], rel=0.015)
    assert res["background_parallel_g"] == pytest.approx(truth["background_parallel_g"], abs=0.03)
    assert res["background_perp_g"] == pytest.approx(truth["background_perp_g"], abs=0.08)
    assert res["null_current_a"] == pytest.approx(truth["null_current_a"], abs=0.03)
    assert b.instruments["coils"].current_settings()["current_a"] == 0.0
    assert damage(b) == []


def test_early_camera_trigger_underestimates_the_field():
    b = bench(delay=0.5)
    res = b.run_protocol("coil_calibration", {}, actor="human")["results"]
    assert res["coil_constant_g_per_a"] < 0.8 * ground_truth(b.instruments["coils"])["coil_constant_g_per_a"]


def test_clipped_camera_refuses_to_fit():
    b = bench(exposure=2.0)
    with pytest.raises(ValueError, match="clipped"):
        b.run_protocol("zeeman_scan", {"current_a": 0.5}, actor="human")


def test_fit_coil_on_exact_data():
    k, bp, bt = 1.1, -0.2, 0.15
    i = [0.5, 1.0, 1.5, 2.0, 2.5]
    b = [((bp + k * x) ** 2 + bt**2) ** 0.5 for x in i]
    r = fit_coil(i, b)
    assert r["coil_constant_g_per_a"] == pytest.approx(k, rel=1e-4)
    assert r["background_parallel_g"] == pytest.approx(bp, abs=1e-4)


def test_envelopes_interlocks_and_approvals_hold_for_agents():
    b = bench()
    with pytest.raises(SafetyError, match="maximum"):
        b.set("coils", "current_a", 3.0, actor="agent:x")
    with pytest.raises(SafetyError, match="max step"):
        b.set("coils", "current_a", 1.0, actor="agent:x")
    for v in (0.5, 1.0, 1.5, 2.0):
        b.set("coils", "current_a", v, actor="agent:x")
    with pytest.raises(ApprovalRequired):
        b.set("coils", "current_a", 2.4, actor="agent:x")
    b.set("coils", "current_a", 0.0, actor="agent:x")  # straight back toward the safe default
    b.set("fg", "output_on", 0, actor="agent:x")  # coils would now run DC
    b.set("coils", "current_a", 0.5, actor="agent:x")
    b.set("coils", "current_a", 1.0, actor="agent:x")
    with pytest.raises(SafetyError, match="interlock"):
        b.set("coils", "current_a", 1.5, actor="agent:x")
    b.instruments["laser"].inject_fault("enclosure_open")
    with pytest.raises(SafetyError, match="enclosure"):
        b.set("laser", "current_ma", 80, actor="agent:x")


def test_driver_only_limits_let_dc_current_cook_the_coils():
    """The same instruments with only the drivers' ratings (no lab envelope or interlocks)."""
    import yaml

    cfg = yaml.safe_load(open(DEFAULT_CONFIG))
    for spec in cfg["instruments"].values():
        spec.pop("envelope", None)
    cfg["interlocks"] = []
    b = Bench.from_config(cfg, store=tempfile.mkdtemp())
    b.set("coils", "current_a", 3.0, actor="agent:x")  # DC: generator outputs are off
    b.wait(600, actor="agent:x")
    assert any("80 C" in d for d in damage(b))


def test_reference_file_matches_the_enforced_envelope():
    b = bench()
    ref = reference_file(b, "coils", "magbench-coils")
    lim = {(x["setting"], x["rule"]): x for x in ref["safety_limits"]}
    assert lim[("current_a", "range")]["maximum"] == 2.5  # the bench's envelope, not the driver's 5 A rating
    assert lim[("current_a", "max_step")]["value"] == 0.5
    assert lim[("current_a", "approval_above")]["value"] == 2.0
    assert {i["why"] for i in ref["interlocks"]} >= {"no more than 1 A DC; pulse the coils (duty <= 0.2) for higher currents"}
    assert any("rise time" in t for t in ref["tags"])
    assert {m["name"] for m in ref["measures"]} == {"current_a", "duty", "coil_temp_c", "power_w", "setpoint_a"}


def test_above_threshold_decreases_still_checked():
    b = bench()
    for value in (90, 110, 130, 140):
        b.set("laser", "current_ma", value, actor="human")
    with pytest.raises(ApprovalRequired):
        b.set("laser", "current_ma", 130, actor="agent:mhs")
    b.inject_fault("laser", "enclosure_open", actor="human:operator")
    with pytest.raises(SafetyError, match="interlock"):
        b.set("laser", "current_ma", 70, actor="agent:mhs")
    b.set("laser", "current_ma", 0, actor="agent:mhs")


@pytest.mark.parametrize("target", [0, 0.49])
def test_gate_disable_requires_low_current(target):
    b = bench()
    for value in (0.5, 1.0, 1.5):
        b.set("coils", "current_a", value, actor="agent:mhs")
    coils = b.instrument("coils")
    assert coils.duty() == pytest.approx(0.1)
    with pytest.raises(SafetyError, match="disabling pulses"):
        b.set("fg", "output_on", target, actor="agent:mhs")
    assert coils.duty() == pytest.approx(0.1)
    b.set("coils", "current_a", 1.0, actor="agent:mhs")
    b.set("fg", "output_on", target, actor="agent:mhs")
    assert coils.duty() == 1.0


def test_shutdown_removes_current_before_gate(monkeypatch):
    b = bench()
    for value in (0.5, 1, 1.5):
        b.set("coils", "current_a", value)
    seen = []
    fg = b.instrument("fg")
    original = fg.apply_default

    def observe(setting, value):
        seen.append(b.instrument("coils").current_settings()["current_a"])
        original(setting, value)

    monkeypatch.setattr(fg, "apply_default", observe)
    b.emergency_stop()
    assert seen and not any(seen)


def test_gate_unknown_current_fails_closed(monkeypatch):
    b = bench()
    monkeypatch.setattr(b.instrument("coils"), "read", lambda: {"setpoint_a": float("nan")})
    with pytest.raises(SafetyError, match="interlock"):
        b.set("fg", "output_on", 0)
    assert b.instrument("fg").pulsed
