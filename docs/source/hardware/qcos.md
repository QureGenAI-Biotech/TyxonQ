# QCOS

## Status and scope

The canonical provider is `qcos`. It submits Qiskit circuits to the China Mobile
WuYue quantum cloud through the official `wuyue` SDK. TyxonQ's manifest declares
`core_output="qiskit"` because the SDK's `Runner` converts the Qiskit object to
OpenQASM 2 internally. Do not submit a QASM string by hand for this provider.

The provider supports local compilation and asynchronous execution. It does not
support cancellation because the official Runner does not expose a cancel API.

## Installation and SDK constraints

Use a dedicated Python 3.11 environment. WuYueSDK pins `qiskit==1.4.3`, which can
conflict with other projects.

```bash
pip install 'wuyue>=1.1,<2'
```

The maintained package, pip name and import namespace are all `wuyue`; the cloud
entry point is `wuyue.plugin.runner.Runner`.

## Credentials

The default authentication mode uses an access key and secret key:

```python
import tyxonq as tq

results = tq.Circuit(2).h(0).cx(0, 1).measure_z(0).measure_z(1).run(
    provider="qcos",
    device="WuYue-QPUSim-FullAmpSim",
    shots=1024,
    access_key="your_access_key",
    secret_key="your_secret_key",
    timeout=100,
    wait_async_result=True,
)
```

```bash
export QCOS_ACCESS_KEY="your_access_key"
export QCOS_SECRET_KEY="your_secret_key"
```

For NO_AUTH deployments set `WUYUE_ENDPOINT`, `WUYUE_USER_ID` and
`WUYUE_CUSTOMER_ID`; `WUYUE_SOURCE` is optional. In this mode the SDK gives the
environment endpoint priority over an explicit `endpoint=` argument.

## Compile options and dialect

The provider dialect is Qiskit. TyxonQ compiles the circuit to a Qiskit object,
and the SDK performs the final QASM2 conversion. No manual
`compile(platform="qiskit", output="qasm2")` step is required for the standard
chain:

```python
circuit = tq.Circuit(2).h(0).cx(0, 1).measure_z(0).measure_z(1)
results = (
    circuit.compile()
    .device(provider="qcos", device="WuYue-QPUSim-FullAmpSim", shots=1024)
    .run(wait_async_result=True)
)
```

## Submit, query and cancel

`timeout > 0` lets the Runner wait synchronously; `timeout=0` submits and returns
a queued task that TyxonQ can poll.

```python
tasks = circuit.run(
    provider="qcos",
    device="WuYue-QPUSim-FullAmpSim",
    timeout=0,
    wait_async_result=False,
)
details = tq.api.get_task_details(tasks[0], wait=True)
```

Cancellation is not available. Upstream status values are normalized to
`submitted`, `queued`, `running`, `waiting`, `completed`, `failed` or `unknown`.

## Device naming

Use device IDs from `QCOS_DEVICE_CATALOG`, with or without the `qcos::` prefix.
The catalog includes superconducting, ion-trap and neutral-atom devices and
records which ones are offered as free trials.

```python
from tyxonq.platforms.qcos import qcos_devices

print(tq.api.list_devices(provider="qcos"))
print(qcos_devices(free_trial=True))
```

The catalog is static because the official SDK does not provide device
discovery. Confirm current availability in the cloud console before submitting.

## Result shape

```python
{
    "result": {"00": 510, "11": 514},
    "result_meta": {
        "task_id": "...",
        "device": "WuYue-QPUSim-FullAmpSim",
        "status": "...",
        "prob": {},
        "amps": [],
        "raw": None,
    },
    "uni_status": "completed",
    "error": "",
}
```

## Offline verification and live opt-in

Automated tests use a fake `Runner`; no credential upload or live submission is
part of the test suite. Start with the full-amplitude simulator device, then
switch to a real device ID only after validating the circuit and shot count.

## Limitations

- No cancellation through the upstream Runner.
- Static device catalog; live availability is controlled by the console.
- No pulse-level or waveform programming through this provider.
- Device-specific Runner options such as `calculate_type`, `bit_info`,
  `qmachine_type`, `target_qubits`, `task_name`, `correct`, `open_dd` and
  `auto_retry` are forwarded according to the installed SDK.

## Migration notes

Older integrations used a standalone `wuyue_plugin` package, a `wuyue-1.0`
wheel, or an abandoned `wy-qcos-client` JWT path. None of those are used here.
Install `wuyue>=1.1,<2`, use `access_key`/`secret_key` or the NO_AUTH endpoint
variables, and call `wuyue.plugin.runner.Runner` through the TyxonQ provider.
The legacy `sdk_code` / `QCOS_SDK_CODE` setting is no longer supported.
