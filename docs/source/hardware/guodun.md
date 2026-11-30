# Guodun

## Status and scope

The canonical provider is `guodun`. It submits gate-level QCIS and native-gate
pulse-QCIS through the official `cqlib` SDK. The manifest declares embedded
layout, local compilation, asynchronous execution, cancellation and pulse
support. The native gate set is `x`, `h`, `rz`, `cz` and `measure`.

## Installation and SDK constraints

The compatible baseline is `cqlib==1.3.11`. It is loaded lazily only when the
provider is used.

```bash
pip install 'tyxonq[guodun]'
```

Install TyxonQ and `cqlib` in the same environment for production use.

## Credentials

Resolution order: explicit `token=...`, `tq.set_token(..., provider="guodun")`,
then `TYXONQ_GUODUN_TOKEN`. There is no fallback to `TYXONQ_API_KEY`.

```bash
read -s "TYXONQ_GUODUN_TOKEN?Guodun token: "
export TYXONQ_GUODUN_TOKEN
```

Do not log or commit the token. Query IDs in examples are placeholders.

## Compile options and dialect

The compiler lowers circuits to gate-level QCIS using `X`, `H`, `RZ`, `CZ` and
`M`. Measurements must be explicit. `physical_qubits[i]` maps logical qubit `i`
to a physical qubit; the driver re-reads the current configuration and validates
disabled qubits, disabled couplers and every `CZ` edge before submission.

```python
import tyxonq as tq

circuit = tq.Circuit(2)
circuit.h(0).cx(0, 1).add_measure(0, 1)

results = circuit.run(
    provider="guodun",
    device="gd_qc1",
    shots=256,
    physical_qubits=[0, 6],
    wait_async_result=True,
)
print(results[0]["result"])
```

The mapping above is illustrative. Reconfirm a contiguous usable path from the
current device configuration before each live run.

## Submit, query and cancel

Submission uses `submit_job(is_verify=True)` exactly once. Query and cancel
operations act only on an existing query ID. The driver does not automatically
resubmit, run jobs concurrently or enlarge shot counts.

```python
task_result = results[0]
details = tq.api.get_task_details(task_result)
tq.api.remove_task(task_result)
```

## Device naming

Device IDs come from the SDK's public device query. Common names are `gd_qc1`
for hardware and `gd_sim1` for simulation. The platform may expose a namespaced
form; the driver normalizes it before calling the SDK.

```python
print(tq.api.list_devices(provider="guodun"))
```

## Result shape

```python
{
    "result": {"00": 12, "11": 9},
    "uni_status": "completed",
    "error": "",
    "result_meta": {
        "query_id": "...",
        "device": "gd_qc1",
        "physical_qubits": [0, 6],
        "raw": {},
    },
}
```

`runStatus=2` maps to `completed`; `runStatus=3` maps to `failed`. Counts are
parsed from the platform's physical measurement order and are not reversed.

## Native gate pulses

Native templates use the current `GetPulse` calibration at submission time:

```python
from tyxonq.platforms.guodun.driver import open_pulse_context
from tyxonq.platforms.guodun.pulse import compile_native_gate_pulse

context = open_pulse_context("gd_qc1")
compiled = compile_native_gate_pulse(
    context.get_pulse,
    "X2P",
    "Q0",
    measure_qubits=["Q0"],
)
print(compiled["qcis"])
```

Supported templates are `X2P`, `X2M`, `Y2P`, `Y2M` and `CZ`. Pulse-QCIS supports
`PXY`, `PZ`, `PZ0`, `G`, `I`, `B`, `M` and `RZ`, with syntax and sample-level
safety checks. `open_pulse_context()` downloads calibration but does not submit
a job.

## Offline verification and live opt-in

```bash
PYTHONPATH=src python examples/cloud/run_circuit_on_guodun.py \
  --circuit bell \
  --physical-qubits 0,1
```

This prints QCIS without logging in. Add `--run-online` only after verifying the
mapping and shot count. Live verification has been recorded for a minimal X
circuit on `gd_qc1`; that result does not establish a fidelity claim.

## Limitations

- Only officially supported gates, pulse-QCIS instructions and native templates
  are accepted.
- There is no generic `PulseProgram`-to-QCIS waveform conversion.
- `FSim` belongs to a separate experiment calibration and is not part of this
  provider.
- Pulse-QCIS submission is currently limited to `gd_qc1`.
- Batch circuits must use the same shot count.

## Migration notes

Earlier QCIS work referenced compiler and device paths that no longer exist.
Use `platform="guodun"` or the provider-driven chain API, and import public pulse
helpers from `tyxonq.platforms.guodun`. The SDK baseline remains `cqlib==1.3.11`.
