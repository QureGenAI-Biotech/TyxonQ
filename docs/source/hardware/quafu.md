# Quafu

## Status and scope

The canonical provider is `quafu`. It submits OpenQASM 2.0 circuits to the BAQIS
Quafu superconducting quantum computing cloud. The manifest declares local and
remote compilation, asynchronous execution and QASM2 as the core output.
Cancellation is not available.

## Installation and SDK constraints

No separate optional extra is required for the REST submission path. Use the
token from your SQCLab dashboard. Tokens rotate every 30 days.

## Credentials

Resolution order: explicit `token=...`, `tq.set_token(..., provider="quafu")`,
`TYXONQ_QUAFU_TOKEN`, then `QPU_API_TOKEN`.

```python
import getpass
import tyxonq as tq

tq.set_token(getpass.getpass("Quafu token: "), provider="quafu")
```

```bash
export TYXONQ_QUAFU_TOKEN="your_token"
```

If no token is found, the driver raises an error pointing back to the SQCLab
portal.

## Compile options and dialect

This provider expects QASM2 text. Perform an explicit typed compilation before
the chain:

```python
import tyxonq as tq

circuit = tq.Circuit(2)
circuit.h(0).cx(0, 1).measure_z(0).measure_z(1)
circuit.compile(platform="qiskit", output="qasm2")

results = (
    circuit.compile()
    .device(provider="quafu", device="Dongling", shots=1024)
    .postprocessing()
    .run(wait_async_result=True)
)
```

The first `compile()` populates the QASM2 source. The chained no-argument
`compile()` sees that cached source and skips retranslation. A no-argument
`compile()` by itself does not produce QASM2.

Quafu expects shot counts to be multiples of 1024. Other values produce a
warning locally and may be rounded or rejected by the server.

## Submit, query and cancel

Submission is cloud-only. The driver does not retry rate-limit errors; surface
the server message and back off. Query operations use the original task ID.
There is no cancellation API.

Server-side recompilation is disabled by default because TyxonQ already lowered
the circuit to runnable QASM2. Opt in only when a chip rejects a gate:

```python
results = circuit.device(
    provider="quafu",
    device="Dongling",
    shots=1024,
    compiler="qsteed",  # or "quarkcircuit" / "qiskit"
).run(wait_async_result=True)
```

Other forwarded options include `task_name`, `correct`, `open_dd` and
`target_qubits`.

## Device naming

The device list contains online chips only and uses the `quafu::` prefix in
catalog output:

```python
print(tq.api.list_devices(provider="quafu"))
# ['quafu::Dongling', 'quafu::Baihua']
```

Offline chips are filtered out. Availability can change between list and
submission.

## Result shape

Results follow the TyxonQ counts-first shape with normalized status and provider
metadata under `result_meta`. Check `uni_status` and the count total before
using the distribution.

## Offline verification and live opt-in

Generate and parse the QASM2 locally before submitting:

```bash
PYTHONPATH=src python examples/cloud/run_circuit_on_quafu.py --help
```

Live submission requires an explicit device and a valid token. Do not treat a
successful local translation as evidence that the chip currently accepts the
circuit.

## Limitations

- Cloud submission only.
- No pulse-level or waveform programming through this provider.
- No chip-topology visualization in the REST path.
- Upstream documentation states a daily submission quota; the driver does not
  implement a retry loop.

## Migration notes

Older examples used the legacy engine keyword for QASM2 generation. The current
typed option is `platform="qiskit"`. Use `provider="quafu"` as the only canonical
provider name.
