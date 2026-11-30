"""
QCOS cloud task demo: submit a Bell-state circuit to a China Mobile WuYue
device through the TyxonQ `qcos` provider.

Setup:
    1. Create a Python 3.11 environment.
    2. Install the official WuYueSDK package (`pip install 'wuyue>=1.1,<2'`;
       1.2.0 is recommended). WuYueSDK pins qiskit==1.4.3, so a dedicated
       environment is strongly recommended.
    3. Export your credentials:
           export QCOS_ACCESS_KEY=...
           export QCOS_SECRET_KEY=...
       or set WUYUE_ENDPOINT/WUYUE_USER_ID/WUYUE_CUSTOMER_ID for the SDK's
       NO_AUTH mode.

The official cloud entry point is `wuyue.plugin.runner.Runner`. TyxonQ passes
a Qiskit QuantumCircuit to it; the Runner converts the circuit to OpenQASM 2
internally.
"""

from __future__ import annotations

import json
import os

import tyxonq as tq


def main() -> None:
    ak = os.getenv("QCOS_ACCESS_KEY")
    sk = os.getenv("QCOS_SECRET_KEY")
    endpoint = os.getenv("WUYUE_ENDPOINT")
    if not endpoint and not (ak and sk):
        raise SystemExit(
            "Set QCOS_ACCESS_KEY and QCOS_SECRET_KEY (from the China Mobile "
            "ecloud console), or set WUYUE_ENDPOINT for NO_AUTH mode, before "
            "running this example."
        )

    devices = tq.api.list_devices(provider="qcos") if hasattr(tq, "api") else []
    print("known qcos devices:", json.dumps(devices, indent=2, ensure_ascii=False))

    c = tq.Circuit(2)
    c.h(0).cx(0, 1).measure_z(0).measure_z(1)

    # Submit synchronously: timeout > 0 makes the WuYue Runner poll until
    # the task finishes (or until timeout seconds elapse, max 3600).
    #
    # calculate_type is commonly required by the WuYue simulators
    # (1=single-node, 2=distributed; distributed only supported by the
    # Single-Amp and Full-Amp simulators).
    run_options = {
        "provider": "qcos",
        "device": "WuYue-QPUSim-FullAmpSim",
        "shots": 100,
        "timeout": 100,
        "wait_async_result": True,
        "calculate_type": 1,
    }
    if endpoint:
        run_options["endpoint"] = endpoint
    if ak and sk and not endpoint:
        run_options["access_key"] = ak
        run_options["secret_key"] = sk

    results = c.run(**run_options)

    print("result:", json.dumps(results, indent=2, ensure_ascii=False, default=str))


if __name__ == "__main__":
    main()
