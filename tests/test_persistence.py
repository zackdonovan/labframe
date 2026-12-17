import json
import os
import subprocess
import sys

import pytest

from labframe import Bench, SafetyError
from labframe.bench import ApprovalRequired
from labframe.cli import main
from labframe.ledger import Ledger
from labframe.state import decide_offline

pytest.importorskip("cryptography")
from labframe.signing import Signer, bundle_run, load_public_key, sign_run, verify_bundle, verify_run_signature  # noqa: E402


@pytest.fixture
def store(tmp_path):
    return tmp_path / "store"


# --- approvals and stops survive restarts -----------------------------------------------


def test_pending_approval_survives_restart_and_can_be_approved_offline(store):
    b1 = Bench.simulated(store)
    with pytest.raises(ApprovalRequired) as exc:
        b1.set("smu", "voltage_v", 0.9, actor="agent:x")
    apr = exc.value.approval.id
    del b1

    b2 = Bench.simulated(store)  # "the server restarted"
    assert [a["id"] for a in b2.approvals()] == [apr]
    decide_offline(store, apr, by="human:zack", approve=True)  # from another process, no server
    b2.set("smu", "voltage_v", 0.9, actor="agent:x")  # lease seen without restarting b2


def test_decision_in_one_process_is_seen_by_another(store):
    serving = Bench.simulated(store)
    with pytest.raises(ApprovalRequired) as exc:
        serving.set("smu", "voltage_v", 0.9, actor="agent:x")
    other = Bench.simulated(store)
    other.deny(exc.value.approval.id, by="human:zack", reason="no")
    assert serving.approvals("denied")[0]["id"] == exc.value.approval.id


def test_offline_decisions_require_a_person(store):
    b = Bench.simulated(store)
    with pytest.raises(ApprovalRequired) as exc:
        b.set("smu", "voltage_v", 0.9, actor="agent:x")
    with pytest.raises(PermissionError):
        decide_offline(store, exc.value.approval.id, by="agent:x", approve=True)


def test_emergency_stop_survives_restart(store):
    b1 = Bench.simulated(store)
    b1.emergency_stop(actor="agent:x", reason="smoke")
    b2 = Bench.simulated(store)
    with pytest.raises(SafetyError) as exc:
        b2.set("smu", "voltage_v", 0.1)
    assert exc.value.rule == "emergency_stop"
    b2.reset(by="human:zack")
    Bench.simulated(store).set("smu", "voltage_v", 0.1)


def test_bench_state_ledger_is_hash_chained(store):
    b = Bench.simulated(store)
    with pytest.raises(ApprovalRequired) as exc:
        b.set("smu", "voltage_v", 0.9, actor="agent:x")
    b.approve(exc.value.approval.id, by="human:zack")
    ledger = Ledger(store / "bench" / "ledger.ndjson")
    assert ledger.verify()["ok"]
    assert [e["type"] for e in ledger.events()] == ["approval.requested", "approval.granted"]


def test_crashed_run_is_marked_interrupted(store, tmp_path):
    code = (
        "import os; from labframe import Bench; "
        f"b = Bench.simulated({str(store)!r}); b.start_run('crash'); b.read('stage'); os._exit(1)"
    )
    subprocess.run([sys.executable, "-c", code], check=False, env={**os.environ, "PYTHONPATH": os.getcwd()})
    b = Bench.simulated(store)
    assert len(b.recovered) == 1
    run = b.store.get(b.recovered[0])
    assert run.status == "interrupted"
    assert b.store.events(run.run_id)[-1]["type"] == "run.interrupted"
    assert b.store.verify(run.run_id)["ok"]


def test_concurrent_appends_keep_the_chain(tmp_path):
    path = tmp_path / "l.ndjson"
    code = "import sys; from labframe.ledger import Ledger; l = Ledger(sys.argv[1]); [l.append('e', {'i': i}) for i in range(100)]"
    procs = [subprocess.Popen([sys.executable, "-c", code, str(path)], env={**os.environ, "PYTHONPATH": os.getcwd()}) for _ in range(4)]
    for p in procs:
        assert p.wait() == 0
    result = Ledger(path).verify()
    assert result["ok"] and result["events"] == 400


# --- signing ---------------------------------------------------------------------------


@pytest.fixture
def signer(tmp_path):
    s = Signer.generate("zack@test-bench")
    s.save(tmp_path / "keys")
    return s


def test_bench_signs_runs_it_ends(store, tmp_path, signer):
    b = Bench.simulated(store, signing_key=str(tmp_path / "keys" / "labframe.key"))
    out = b.run_protocol("iv_curve", {"steps": 8})
    v = b.store.verify(out["run_id"])
    assert v["ok"] and v["signature"]["valid"] and v["signature"]["signer"] == "zack@test-bench"


def test_signature_detects_result_edits(store, signer):
    b = Bench.simulated(store)
    rid = b.run_protocol("iv_curve", {"steps": 8})["run_id"]
    sign_run(b.store, rid, signer)
    path = b.store.run_dir(rid) / "run.json"
    data = json.loads(path.read_text())
    data["results"]["ideality_n"] = 1.0  # a nicer number
    path.write_text(json.dumps(data))
    v = b.store.verify(rid)
    assert not v["ok"] and "changed after signing" in v["signature"]["error"]


def test_signature_detects_rewritten_ledger(store, signer):
    """Recomputing every hash after an edit fools the chain check, but not the signature."""
    from labframe.ledger import GENESIS, canonical, event_hash

    b = Bench.simulated(store)
    rid = b.run_protocol("iv_curve", {"steps": 6})["run_id"]
    sign_run(b.store, rid, signer)
    path = b.store.run_dir(rid) / "ledger.ndjson"
    events = [json.loads(line) for line in path.read_text().splitlines()]
    events[2]["actor"] = "human:someone-else"
    prev = GENESIS
    for e in events:
        e["prev"] = prev
        e["hash"] = event_hash(e)
        prev = e["hash"]
    path.write_text("".join(canonical(e) + "\n" for e in events))
    assert b.store.ledger(rid).verify()["ok"]  # the chain alone is consistent again
    v = b.store.verify(rid)
    assert not v["ok"] and "ledger differs" in v["signature"]["error"]


def test_forged_signature_rejected(store, signer):
    b = Bench.simulated(store)
    rid = b.run_protocol("iv_curve", {"steps": 6})["run_id"]
    sig = sign_run(b.store, rid, signer)
    sig["payload"]["signer"] = "nobel@laureate"
    (b.store.run_dir(rid) / "signature.json").write_text(json.dumps(sig))
    assert "forged" in verify_run_signature(b.store, rid)["error"]


def test_bundle_round_trip_and_trust(store, tmp_path, signer):
    b = Bench.simulated(store)
    rid = b.run_protocol("iv_curve", {"steps": 6})["run_id"]
    sign_run(b.store, rid, signer)
    bundle = bundle_run(b.store, rid, tmp_path / "run.zip")
    mine = load_public_key(tmp_path / "keys" / "labframe.pub")
    stranger = Signer.generate("someone")
    stranger.save(tmp_path / "other")
    theirs = load_public_key(tmp_path / "other" / "labframe.pub")
    assert verify_bundle(bundle, trusted=[mine])["signature"]["trusted"] is True
    untrusted = verify_bundle(bundle, trusted=[theirs])
    assert not untrusted["ok"] and untrusted["signature"]["trusted"] is False


def test_refuses_to_overwrite_keys(tmp_path, signer):
    with pytest.raises(FileExistsError):
        Signer.generate("again").save(tmp_path / "keys")


def test_cli_keys_sign_verify_bundle(tmp_path):
    store, keys = str(tmp_path / "s"), str(tmp_path / "k")
    assert main(["keys", "init", "--signer", "lab@bench", "--dir", keys]) == 0
    assert main(["run", "iv_curve", "steps=6", "--store", store]) == 0
    assert main(["sign", "all", "--store", store, "--key", f"{keys}/labframe.key"]) == 0
    assert main(["verify", "all", "--store", store, "--trust", f"{keys}/labframe.pub"]) == 0
    run_id = os.listdir(f"{store}/runs")[0]
    assert main(["bundle", run_id, "--store", store, "-o", str(tmp_path / "b.zip")]) == 0
    assert main(["verify-bundle", str(tmp_path / "b.zip"), "--trust", f"{keys}/labframe.pub"]) == 0


def test_cli_offline_approve(tmp_path, capsys):
    store = tmp_path / "s"
    b = Bench.simulated(store)
    with pytest.raises(ApprovalRequired) as exc:
        b.set("smu", "voltage_v", 0.9, actor="agent:x")
    assert main(["approvals", "--store", str(store)]) == 0
    assert exc.value.approval.id in capsys.readouterr().out
    assert main(["approve", exc.value.approval.id, "--store", str(store)]) == 0
    b.set("smu", "voltage_v", 0.9, actor="agent:x")


@pytest.mark.parametrize("change", ["extra_event", "csv", "telemetry", "new_file", "metadata"])
def test_signature_binds_exact_ledger_and_data_files(store, signer, change):
    b = Bench.simulated(store)
    rid = b.run_protocol("iv_curve", {"steps": 8})["run_id"]
    root = b.store.run_dir(rid)
    sign_run(b.store, rid, signer)
    assert b.store.verify(rid)["ok"]
    if change == "extra_event":
        b.store.ledger(rid).append("action.set", {"value": 2})
        assert b.store.ledger(rid).verify()["ok"]
    elif change == "csv":
        next(root.glob("data/*.csv")).write_text("edited")
    elif change == "telemetry":
        (root / "telemetry.ndjson").unlink()
    elif change == "new_file":
        (root / "extra.csv").write_text("new")
    else:
        path = root / "run.json"
        path.write_text(json.dumps({**json.loads(path.read_text()), "tags": ["edited"]}))
    assert not verify_run_signature(b.store, rid)["valid"]
    assert not b.store.verify(rid)["ok"]
