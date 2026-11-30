# SpinQ

## Status and scope

The canonical gate-cloud provider is `spinq`. It uses SpinQit's native circuit
and execution path, not Qiskit or OpenQASM as an intermediate representation.
The manifest declares native gates, topology discovery, embedded and runtime
layout stages, cloud automatic measurement, local compilation, query support and
pulse/waveform surface flags.

Qiskit remains available as a TyxonQ interoperability compiler, but it is not
the SpinQ gate path. The separate `spinqlab` provider covers laboratory pulse
experiments; see {doc}`spinqlab`.

## Installation and SDK constraints

`spinqit==0.3.0` declares `numpy<2.0.0`, while TyxonQ requires `numpy>=2.0.2`.
There is deliberately no optional extra that would downgrade NumPy. Use an
isolated environment and ignore the incompatible NumPy pin at install time:

```bash
python -m venv .venv-spinq
source .venv-spinq/bin/activate
pip install -e .
pip install --only-binary=:all: python-igraph scikit-learn retworkx pycryptodome paramiko pybind11
pip install python-constraint zerorpc
pip install --no-deps spinqit==0.3.0 antlr4-python3-runtime==4.9.2
python -c "import numpy, spinqit; print(numpy.__version__)"
```

SpinQit's ANTLR 4.9.2 runtime conflicts with the ANTLR version required by
`cqlib`, so SpinQ and Guodun should not share one import environment.

## Credentials

Register an SSH public key in the SpinQ cloud account page, then pass the
matching private key to the SDK. Environment variables are preferred for CI:

```bash
export TYXONQ_SPINQ_USERNAME="your_account"
export TYXONQ_SPINQ_KEYFILE="/path/to/private_key"
export TYXONQ_SPINQ_HOST="http://cloud.spinq.cn:6060"  # optional
```

A local `.pypirc` is also supported:

```ini
[spinqcloud]
username = your_account
keyfile = /path/to/private_key
host = http://cloud.spinq.cn:6060
```

Precedence is explicit arguments, environment variables, then `.pypirc`. There
is no fallback to `TYXONQ_API_KEY`. The `keyfile` must be a private key, not the
`.pub` file.

## Compile options and dialect

The gate path is:

```text
TyxonQ Circuit IR
  -> device-independent gate compilation and optional topology routing
  -> native SpinQit circuit
  -> native execution
  -> counts-first result
```

Explicit measurements are required. SpinQ Cloud does not accept an explicit
`MEASURE` gate; terminal measurements become
`configure_measure_qubits(...)` and cloud automatic measurement.

```python
import tyxonq as tq

circuit = tq.Circuit(2)
circuit.h(0).cx(0, 1).measure_z(0).measure_z(1)

results = circuit.run(
    provider="spinq",
    device="gemini_vp",
    shots=100,
    wait_async_result=True,
)
print(results[0]["result"])
```

Supported native operations include `i`, `id`, `h`, `x`, `y`, `z`, `s`, `sdg`,
`t`, `tdg`, `rx`, `ry`, `rz`, `cx`, `cnot`, `cy`, `cz`, `swap`, `ccx`, `cswap`,
`barrier` and terminal `measure_z`. `rzz` is decomposed to `CX-RZ-CX`.

## Submit, query and cancel

Execution is synchronous in the current driver. Use
`wait_async_result=True` with the chain API; the driver queries the original
cloud task only. Cancellation is not supported. Completed results must contain
real counts; probabilities are never converted into synthetic samples.

## Device naming

The static catalog includes `gemini_vp`, `triangulum_vp`,
`superconductor_vp` and `sqc_25_vp`. Display aliases such as
`Triangulum-pro-1` and `SQC-25` resolve to those IDs.

```python
print(tq.api.list_devices(provider="spinq"))
```

Topology discovery requires credentials. If no non-empty coupling map is
available, TyxonQ keeps `route=False` and does not invent an all-to-all
connection graph. For strict physical constraints, pass `device_rule` with a
`coupling_map`, `num_qubits` and `initial_layout`:

```python
rule = {
    "coupling_map": [[0, 1], [1, 0]],
    "num_qubits": 2,
    "initial_layout": [0, 1],
}
circuit = tq.Circuit(2, compile_options={"device_rule": rule})
circuit.cx(0, 1).measure_z(0).measure_z(1)
```

For `sqc_25_vp`, runtime `keep_layout` keeps the native circuit compact over
the active qubits. The final layout and measurement map are stored in compile
metadata; the source IR is unchanged.

## Result shape

```python
{
    "result": {"00": 17, "11": 12, "01": 0, "10": 3},
    "uni_status": "completed",
    "error": "",
    "result_meta": {
        "task_code": "...",
        "bit_order": "little_endian",
        "raw": {},
    },
}
```

Bitstrings are preserved as returned by `SpinQCloudResult.counts`. Do not
reverse them blindly; check `bit_order` and the measurement map. Hardware shots
must be a positive integer.

## Offline verification and live opt-in

```bash
PYTHONPATH=src python examples/cloud/run_circuit_on_spinq.py --circuit bell
```

This performs native compilation without login, topology discovery or
submission. Live runs require `--run-online` and current credentials. Live
tests are opt-in through `TYXONQ_SPINQ_LIVE=1`; ordinary test runs stay offline.

## Limitations

- Real shots must be positive; `shots=0` and multi-shot lists are not accepted.
- Non-terminal measurement, repeated measurement, arbitrary `unitary` and
  unknown instructions fail locally.
- Subset measurement may return the full cloud result; use `measurement_map`
  for marginalization.
- The SDK requires the isolated environment described above.
- No cancellation and no asynchronous execution through the current driver.

## Migration notes

Earlier SpinQ notes described compiler, topology and driver files under old
paths. The current implementation lives under
`src/tyxonq/platforms/spinq/` and is reached through the canonical `spinq`
provider. Do not install SpinQit into the main TyxonQ environment, and do not
route SpinQ gate circuits through Qiskit or QASM2.
