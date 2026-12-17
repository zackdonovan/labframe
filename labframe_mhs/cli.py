"""labframe-mhs: run the MHS gateway, print reference files, or run the scripted demo."""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import sys
from pathlib import Path

DEFAULT_CONFIG = str(Path(__file__).resolve().parent / "magnetometer_bench.yaml")


def _bench(config: str, store: str | None):
    import labframe_mhs.protocols  # noqa: F401
    from labframe.bench import Bench

    return Bench.from_config(config, store=store)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="labframe-mhs", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("gateway", help="serve a LabFrame bench as MHS devices over Device Connect")
    g.add_argument("--config", default=DEFAULT_CONFIG)
    g.add_argument("--store", default=None, help="LabFrame store (share it with `labframe approve --store`)")
    g.add_argument("--lab", default="sim-bench")
    g.add_argument("--prefix", default="magbench")
    g.add_argument("-v", "--verbose", action="store_true")
    r = sub.add_parser("reference", help="print the MHS reference file for each instrument")
    r.add_argument("--config", default=DEFAULT_CONFIG)
    r.add_argument("--prefix", default="magbench")
    d = sub.add_parser("demo", help="scripted agent: calibrate the coils using only MHS agent tools")
    d.add_argument("--store", default=None)
    d.add_argument("--approve-as", default="human:operator", help="who approves in the demo's stand-in operator step")
    d.add_argument("--fast", action="store_true", help="no pauses between steps")
    a = p.parse_args(argv)

    if a.cmd in {"gateway", "demo"}:
        from importlib.util import find_spec

        if not all(find_spec(module) for module in ("device_connect_edge", "device_connect_agent_tools")):
            p.error("Device Connect requires the mhs extra. Install this checkout with pip install '.[mhs]'")

    if a.cmd == "reference":
        import tempfile

        from labframe_mhs.reference import bench_reference

        bench = _bench(a.config, tempfile.mkdtemp(prefix="labframe-mhs-ref-"))
        ids = {n: f"{a.prefix}-{n}" for n in bench.instruments}
        json.dump(bench_reference(bench, ids), sys.stdout, indent=2)
        print()
        return 0
    if a.cmd == "gateway":
        os.environ.setdefault("DEVICE_CONNECT_ALLOW_INSECURE", "true")
        logging.basicConfig(level=logging.INFO if a.verbose else logging.WARNING)
        from labframe_mhs.gateway import Gateway

        bench = _bench(a.config, a.store)
        gw = Gateway(bench, lab=a.lab, prefix=a.prefix)
        print(f"MHS gateway for '{bench.name}': devices " + ", ".join([gw.device_id(n) for n in bench.instruments] + [gw.bench_device_id]),
              flush=True)
        print(f"LabFrame store: {bench.store.root}  (approve with: labframe approve <id> --store {bench.store.root})", flush=True)
        try:
            asyncio.run(gw.serve())
        except KeyboardInterrupt:
            pass
        return 0
    if a.cmd == "demo":
        from labframe_mhs.demo import run_demo

        code = run_demo(store=a.store, approve_as=a.approve_as, pause=0.0 if a.fast else 0.6)
        sys.stdout.flush()
        os._exit(code)  # skip Zenoh's noisy teardown of background subscriptions
    return 1


if __name__ == "__main__":
    sys.exit(main())
