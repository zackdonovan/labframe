"""Instrument profiles: what Labframe knows about specific instruments.

A profile matches an instrument's ``*IDN?`` reply and supplies its SCPI
channels and settings, transport options (baud rate, terminations, pacing),
start-up commands, a conservative starting safety envelope, and a simulated
twin. ``labframe connect`` uses it to write a bench config. Profiles are
YAML files in this folder; add your own with ``--profile path/to/file.yaml``.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import yaml

HERE = Path(__file__).parent


def load_profiles(extra: list[str | Path] | None = None) -> list[dict[str, Any]]:
    paths = sorted(HERE.glob("*.yaml")) + [Path(p) for p in (extra or [])]
    profiles = []
    for p in paths:
        data = yaml.safe_load(Path(p).read_text())
        data.setdefault("id", Path(p).stem)
        data["_path"] = str(p)
        profiles.append(data)
    # specific profiles first; the catch-all generic one last
    profiles.sort(key=lambda d: d.get("match") == ".*")
    return profiles


def get_profile(profile_id_or_path: str) -> dict[str, Any]:
    p = Path(profile_id_or_path)
    if p.suffix in (".yaml", ".yml") and p.exists():
        return {**yaml.safe_load(p.read_text()), "_path": str(p)}
    for prof in load_profiles():
        if prof["id"] == profile_id_or_path:
            return prof
    raise KeyError(f"no profile {profile_id_or_path!r} (profiles: {', '.join(p['id'] for p in load_profiles())})")


def match_profile(idn: str, extra: list[str | Path] | None = None) -> dict[str, Any] | None:
    for prof in load_profiles(extra):
        if re.search(prof.get("match", "$^"), idn or "", re.IGNORECASE):
            return prof
    return None
