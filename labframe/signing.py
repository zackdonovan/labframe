"""Signed run records.

A hash chain proves a ledger wasn't edited *after the fact by someone without
the file*; a signature proves *who* vouched for it. When a bench has a signing
key, every run it ends gets a ``signature.json`` beside its ledger: an Ed25519
signature over the ledger head, the event count, and a digest of ``run.json``
(params, results, status, notes). Anyone with the public key can then check
that the record they received is exactly what the bench signed, which is what
lets a run be shared with a collaborator, a reviewer, or another lab.

Keys::

    labframe keys init --signer "operator@bench"   # writes ~/.labframe/keys/
    labframe verify <run> --trust ~/.labframe/keys/labframe.pub

Bundles (a run folder plus the public key, as one zip)::

    labframe bundle <run> -o run.zip
    labframe verify-bundle run.zip --trust colleague.pub

Requires the ``cryptography`` package (``pip install "labframe[sign]"``).
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import tempfile
import time
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from labframe.ledger import canonical

if TYPE_CHECKING:
    from labframe.runs import RunStore

DEFAULT_KEY_DIR = Path(os.environ.get("LABFRAME_KEY_DIR", Path.home() / ".labframe" / "keys"))
SIGNED_FIELDS = ("run_id", "experiment", "status", "params", "results", "notes", "protocols", "files", "parent_run_id", "rerun_of", "alerts")


def _crypto():
    try:
        from cryptography.hazmat.primitives import serialization
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey
    except ImportError as exc:  # pragma: no cover - exercised only without the extra
        raise ImportError('signing needs the cryptography package: pip install "labframe[sign]"') from exc
    return serialization, Ed25519PrivateKey, Ed25519PublicKey


def fingerprint(public_raw: bytes) -> str:
    return "ed25519:" + hashlib.sha256(public_raw).hexdigest()[:16]


def run_digest(run_dict: dict[str, Any]) -> str:
    return hashlib.sha256(canonical({k: run_dict.get(k) for k in SIGNED_FIELDS}).encode()).hexdigest()


@dataclass
class Signer:
    signer: str
    _private: Any

    @property
    def public_raw(self) -> bytes:
        serialization, _, _ = _crypto()
        return self._private.public_key().public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)

    @property
    def fingerprint(self) -> str:
        return fingerprint(self.public_raw)

    def sign(self, payload: dict[str, Any]) -> str:
        return base64.b64encode(self._private.sign(canonical(payload).encode())).decode()

    @classmethod
    def generate(cls, signer: str) -> Signer:
        _, priv_cls, _ = _crypto()
        return cls(signer, priv_cls.generate())

    @classmethod
    def load(cls, key_path: str | os.PathLike[str], signer: str | None = None) -> Signer:
        serialization, _, _ = _crypto()
        path = Path(key_path).expanduser()
        private = serialization.load_pem_private_key(path.read_bytes(), password=None)
        meta = path.with_suffix(".json")
        name = signer or (json.loads(meta.read_text()).get("signer") if meta.exists() else None) or path.stem
        return cls(name, private)

    def save(self, key_dir: str | os.PathLike[str] = DEFAULT_KEY_DIR, name: str = "labframe") -> dict[str, str]:
        serialization, _, _ = _crypto()
        key_dir = Path(key_dir).expanduser()
        key_dir.mkdir(parents=True, exist_ok=True)
        key_path = key_dir / f"{name}.key"
        if key_path.exists():
            raise FileExistsError(f"{key_path} already exists; refusing to overwrite a signing key")
        pem = self._private.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption())
        fd = os.open(key_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "wb") as f:
            f.write(pem)
        pub_path = key_dir / f"{name}.pub"
        pub_path.write_text(public_key_text(self.public_raw, self.signer))
        key_path.with_suffix(".json").write_text(json.dumps({"signer": self.signer, "fingerprint": self.fingerprint}))
        return {"private_key": str(key_path), "public_key": str(pub_path), "fingerprint": self.fingerprint}


def public_key_text(public_raw: bytes, signer: str) -> str:
    return json.dumps({"alg": "ed25519", "signer": signer, "public_key": base64.b64encode(public_raw).decode(), "fingerprint": fingerprint(public_raw)}, indent=2)


def load_public_key(path_or_text: str | os.PathLike[str]) -> dict[str, Any]:
    p = Path(path_or_text).expanduser()
    data = json.loads(p.read_text() if p.exists() else str(path_or_text))
    data["raw"] = base64.b64decode(data["public_key"])
    return data


def default_signer() -> Signer | None:
    """The signer named by ``$LABFRAME_SIGNING_KEY``, if set."""
    key = os.environ.get("LABFRAME_SIGNING_KEY")
    return Signer.load(key) if key else None


def _file_digests(root: Path) -> dict[str, str]:
    """Bind the complete run, including raw readings and tables, to the signature."""
    digests = {}
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise ValueError("a signed run cannot contain symbolic links")
        if not path.is_file() or path == root / "signature.json" or path.name.endswith(".lock"):
            continue
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        digests[path.relative_to(root).as_posix()] = digest.hexdigest()
    return digests


def sign_run(store: RunStore, run_id: str, signer: Signer) -> dict[str, Any]:
    run_id = store.resolve(run_id)
    chain = store.ledger(run_id).verify()
    if not chain["ok"]:
        raise ValueError(f"refusing to sign {run_id}: its ledger is broken ({chain['error']})")
    run = store.get(run_id).to_dict()
    payload = {
        "run_id": run_id,
        "ledger_head": chain["head"],
        "events": chain["events"],
        "run_digest": run_digest(run),
        "files_sha256": _file_digests(store.run_dir(run_id)),
        "signer": signer.signer,
        "signed_at": time.time(),
    }
    sig = {
        "alg": "ed25519",
        "payload": payload,
        "signature": signer.sign(payload),
        "public_key": base64.b64encode(signer.public_raw).decode(),
        "fingerprint": signer.fingerprint,
    }
    (store.run_dir(run_id) / "signature.json").write_text(json.dumps(sig, indent=2))
    return sig


def verify_run_signature(store: RunStore, run_id: str, trusted: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    """Check a run's signature against its current ledger and run.json.

    ``valid`` means the signature is genuine and covers exactly the current
    record. ``trusted`` says whether the key is one of the given trusted keys
    (``None`` when no trust list was given).
    """
    _, _, pub_cls = _crypto()
    run_id = store.resolve(run_id)
    path = store.run_dir(run_id) / "signature.json"
    if not path.exists():
        return {"valid": False, "signed": False, "error": "run is not signed"}
    sig = json.loads(path.read_text())
    payload = sig["payload"]
    raw = base64.b64decode(sig["public_key"])
    out: dict[str, Any] = {"signed": True, "signer": payload.get("signer"), "fingerprint": fingerprint(raw), "signed_at": payload.get("signed_at")}
    try:
        pub_cls.from_public_bytes(raw).verify(base64.b64decode(sig["signature"]), canonical(payload).encode())
    except Exception:
        return {**out, "valid": False, "error": "signature does not match its payload (forged or altered)"}
    chain = store.ledger(run_id).verify()
    if payload["run_id"] != run_id:
        return {**out, "valid": False, "error": "signature belongs to another run"}
    if not chain["ok"] or chain["events"] != payload["events"] or chain["head"] != payload["ledger_head"]:
        return {**out, "valid": False, "error": "ledger differs from what was signed"}
    if run_digest(store.get(run_id).to_dict()) != payload["run_digest"]:
        return {**out, "valid": False, "error": "run.json (params/results/status) changed after signing"}
    out["files_signed"] = "files_sha256" in payload
    if out["files_signed"] and payload["files_sha256"] != _file_digests(store.run_dir(run_id)):
        return {**out, "valid": False, "error": "run files changed after signing"}
    out["unsigned_events_after"] = 0
    out["valid"] = True
    out["error"] = None
    if trusted is not None:
        out["trusted"] = any(t["raw"] == raw for t in trusted)
    return out


def bundle_run(store: RunStore, run_id: str, output: str | os.PathLike[str]) -> Path:
    """Zip a run folder (ledger, telemetry, data, signature) for sharing."""
    run_id = store.resolve(run_id)
    src = store.run_dir(run_id)
    output = Path(output)
    with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(src.rglob("*")):
            if f.is_file() and not f.name.endswith(".lock"):
                z.write(f, f"runs/{run_id}/{f.relative_to(src)}")
    return output


def verify_bundle(bundle: str | os.PathLike[str], trusted: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    from labframe.runs import RunStore

    with tempfile.TemporaryDirectory(prefix="labframe-bundle-") as tmp:
        with zipfile.ZipFile(bundle) as z:
            for name in z.namelist():
                if name.startswith("/") or ".." in Path(name).parts:
                    raise ValueError(f"unsafe path in bundle: {name}")
            z.extractall(tmp)
        store = RunStore(tmp)
        runs = [p.name for p in store.runs_dir.iterdir() if p.is_dir()]
        if len(runs) != 1:
            raise ValueError("a bundle must contain exactly one run")
        chain = store.ledger(runs[0]).verify()
        sig = verify_run_signature(store, runs[0], trusted=trusted)
        ok = chain["ok"] and sig.get("valid", False) and sig.get("trusted", True)
        return {"run_id": runs[0], "ledger": chain, "signature": sig, "ok": ok}
