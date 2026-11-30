# LQCloud

## Status and scope

The canonical provider is `lqcloud`. It submits gate circuits through the
official LQCloud SDK with native lowering, current topology discovery, task
query and cancellation. The manifest declares topology support and runtime layout.

## Installation and SDK constraints

The compatible baseline is `lqcloud==0.4.2`. The SDK is imported lazily only
when this provider is used.

```bash
pip install 'tyxonq[lqcloud]'
```

## Credentials

Use an explicit `api_key`/`token`, the TyxonQ namespaced variable, or the SDK
variable:

```python
import tyxonq as tq

tq.set_token("your_lqcloud_api_key", provider="lqcloud")
```

```bash
export TYXONQ_LQCLOUD_API_KEY="your_lqcloud_api_key"
# The official SDK variable is also honored:
export LQCLOUD_API_KEY="your_lqcloud_api_key"
```

Precedence is explicit call arguments, `tq.set_token`,
`TYXONQ_LQCLOUD_API_KEY`, then `LQCLOUD_API_KEY`.

## Compile options and dialect

The `LQCloudCompiler` lowers TyxonQ operations to the SDK's supported gate set.
Explicit measurements are required. Add a barrier before the final measurement
block where scheduling requires it; TyxonQ handles that detail during lowering.

```python
import tyxonq as tq

circuit = tq.Circuit(2)
circuit.h(0).cx(0, 1).measure_z(0).measure_z(1)
results = circuit.run(
    provider="lqcloud",
    device="MQ02",
    shots=64,
    physical_qubits=[0, 1],
    wait_async_result=True,
)
```

`physical_qubits[i]` is passed as the SDK `initial_layout`. Omit it only when the
platform default layout is acceptable.

## Submit, query and cancel

The driver calls the SDK's `backend.run()` once per submission and does not
automatically retry. Use `wait_async_result=False` to keep the task handle:
task_result = tasks[0]
details = tq.api.get_task_details(task_result)
```

Query operations access the original job only. Cancellation is supported when
the SDK task is still cancellable.

## Device naming

Device names come from the live platform API and are prefixed with `lqcloud::`
in catalog listings. Do not treat a device name from one account as permanent;
availability and topology can change.

```python
print(tq.api.list_devices(provider="lqcloud"))
```

## Result shape

```python
{
    "result": {"00": 15, "11": 18},
    "uni_status": "completed",
    "error": "",
    "result_meta": {
        "result": {"00": 15, "11": 18},
        "uni_status": "completed",
        "result_meta": {
            "job_id": "task_...",
            "device": "MQ02",
            "shots": 64,
            "probability": {},
            "result_format": "counts",
            "raw": {},
        },
    },
}
```

The nested `result_meta.result_meta` object preserves the upstream job
information. Normalized states are `queued`, `running`, `completed`, `failed`,
`cancelled`, `error` and `unknown`.

## Offline verification and live opt-in

The example defaults to offline lowering:

```bash
PYTHONPATH=src python examples/cloud/run_circuit_on_lqcloud.py \
  --physical-qubits 0,1,2,3
```

Add `--run-online`, a current device ID and a verified physical mapping only
when you intend to submit a real job.

## Limitations

- Gate circuits only: no pulse, waveform, script task, batch circuit,
  dynamical decoupling or readout correction through this provider.
- Supported gates include `h`, `x`, `y`, `z`, `s`, `sdg`, `t`, `tdg`, `rx`,
  `ry`, `rz`, `cx`, `cy`, `cz`, `swap`, `iswap`, `reset`, `barrier` and
  `measure`.
- `rxx`, `ryy`, `rzz`, arbitrary matrices and noise operations are rejected
  locally before submission.
- When credentials are absent or the platform is unreachable, the hardware
  portion of the device list is empty.
