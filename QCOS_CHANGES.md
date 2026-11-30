# TyxonQ QCOS Integration - Change Log

Connects TyxonQ to China Mobile WuYue quantum cloud through the official
WuYueSDK package `wuyue`. No local QCOS Docker is required.

## SDK naming

- Official project: **WuYueSDK**.
- pip package: `wuyue` (recommended 1.2.0).
- Python import namespace: `wuyue`.
- Cloud entry: `wuyue.plugin.runner.Runner`.

Release notes for WuYueSDK v1.1.0 state that the former standalone
`WuYue-Plugin` was merged into the SDK. TyxonQ therefore uses
`wuyue.plugin.runner.Runner` directly. The alternative `wy-qcos-client` /
JWT-login route is not used by this provider.

## Main components

`src/tyxonq/platforms/qcos/driver.py`:

| Component | Description |
|-----------|-------------|
| `_get_credentials()` | Resolves AK/SK or `WUYUE_ENDPOINT` NO_AUTH mode |
| `_coerce_runner_circuit()` | Converts OpenQASM 2 strings to Qiskit circuits for the Runner |
| `QCOSTask` | Task wrapper with `id`, `device`, `status`, `async_result` |
| `run()` | Submits a Qiskit circuit via `Runner.run()` |
| `get_task_details()` | Maps WuYueSDK `Result` and numeric task status to TyxonQ's unified shape |
| `list_devices()` | Returns the console-published static device catalog |

`src/tyxonq/platforms/qcos/manifest.py`:

- Optional dependency: `wuyue>=1.1,<2`.
- `core_output="qiskit"`: TyxonQ compiles hardware circuits to Qiskit objects;
  WuYueSDK Runner converts them to OpenQASM 2 internally.
- `cancellation=False`: the official Runner exposes submit/query but no cancel.

## Migration notes

### From standalone WuYue-Plugin / 1.0 wheel

Older builds used a separately downloaded `wuyue_plugin` package or a
`wuyue-1.0-py3-none-any.whl`. Install the maintained `wuyue` package instead:

```bash
pip install 'wuyue>=1.1,<2'
# or from source: pip install ./dist/wuyue-1.2.0-py3-none-any.whl
```

Python 3.11 is recommended. WuYueSDK pins `qiskit==1.4.3`; use a dedicated
environment if other projects need a different Qiskit version.

`access_key` / `secret_key` remain the normal credentials. `sdk_code` is no
longer supported. For deployments using the SDK's NO_AUTH endpoint mode, set
`WUYUE_ENDPOINT` (and optionally `WUYUE_USER_ID` / `WUYUE_CUSTOMER_ID` /
`WUYUE_SOURCE`) instead.

### From the abandoned wy-qcos-client draft

The QCOS Client package uses a different REST/JSON-RPC protocol, JWT tokens,
UUID job IDs and string statuses. It is not the cloud path exposed by
WuYueSDK's official Runner and is intentionally not used here.

## Usage

```python
from tyxonq import Circuit

c = Circuit(2)
c.h(0).cx(0, 1).measure_z(0).measure_z(1)

results = c.run(
    provider="qcos",
    device="WuYue-QPUSim-FullAmpSim",
    shots=100,
    access_key="your_access_key",
    secret_key="your_secret_key",
    timeout=100,          # seconds, 0 for async, max 3600
    wait_async_result=True,
    calculate_type=1,
)

print(results[0]["result"])  # e.g. {"00": 52, "11": 48}
```

Endpoint override:

```python
results = c.run(
    provider="qcos",
    device="WuYue-QPUSim-FullAmpSim",
    endpoint="https://your-qcos-endpoint",
    ...
)
```

Or rely on WuYueSDK's NO_AUTH mode:

```bash
export WUYUE_ENDPOINT="https://your-qcos-endpoint"
export WUYUE_USER_ID="your_user_id"
export WUYUE_CUSTOMER_ID="your_customer_id"
```

## Architecture

```
TyxonQ Circuit
     | compiler(api) -> Qiskit QuantumCircuit
     v
wuyue.plugin.runner.Runner.run()
     | Runner.convert_qasm() -> OpenQASM 2
     v
WuyueClient.submit_task()
     v
China Mobile WuYue quantum cloud
```

## Verification

All repository tests use a fake `wuyue.plugin.runner.Runner`. No live hardware
submission or credential upload is part of the automated suite.
