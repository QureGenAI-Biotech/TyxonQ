# TyxonQ Cloud

## Status and scope

The canonical provider is `tyxonq`; `default` and `native` are aliases. It is the
native TyxonQ Cloud path for the Homebrew_S2 processor and related cloud devices.
The provider supports local compilation, asynchronous execution, cancellation and
pulse execution. Its manifest declares IR as the core output.

Use this provider for the shortest path from a TyxonQ `Circuit` to a real device:

```python
import tyxonq as tq

circuit = tq.Circuit(2)
circuit.h(0).cx(0, 1).measure_z(0).measure_z(1)

results = (
    circuit.compile()
    .device(provider="tyxonq", device="homebrew_s2", shots=1024)
    .run(wait_async_result=True)
)
print(results[0]["result"])
```

## Installation and SDK constraints

No vendor SDK is required. Install TyxonQ itself:

```bash
pip install tyxonq
```

The cloud endpoint is read from `TYXONQ_BASE_URL` and the protocol version from
`TYXONQ_API_VERSION`. The built-in defaults are the TyxonQ Cloud endpoint and
`v1`.

## Credentials

Set the token explicitly, through the process-scoped helper, or through the
environment:

```python
import getpass
import tyxonq as tq

tq.set_token(getpass.getpass("TyxonQ token: "), provider="tyxonq", device="homebrew_s2")
```

```bash
export TYXONQ_API_KEY="your_api_key"
```

See {doc}`credentials` for the full precedence order.

## Compile options and dialect

`Circuit.compile()` is normally a chainable no-op for this provider; the two-layer
compiler selects the native TyxonQ dialect during execution. Use typed options
when you need explicit control:

```python
circuit.compile(route=False, optimize=0)
```

Do not use `passes=` or an optimization-level argument. The current typed
keywords are `platform`, `output`, `basis_gates`, `decompose`, `route`,
`optimize`, `simplify`, `device_rule`, `target` and `options`.

## Submit, query and cancel

```python
tasks = (
    circuit.compile()
    .device(provider="tyxonq", device="homebrew_s2", shots=256)
    .run(wait_async_result=False)
)

task = tasks[0]
details = tq.api.get_task_details(task, wait=True)
tq.api.remove_task(task)
```

Cancellation is supported by this provider. Only cancel a task you own, and do
not resubmit a cancelled or failed task as an implicit retry.

## Device naming

Device IDs such as `homebrew_s2` are supported directly. Device catalog entries
and task metadata may use a namespaced form such as `tyxonq::homebrew_s2`;
drivers normalize the prefix before calling the cloud API.

```python
print(tq.api.list_devices(provider="tyxonq"))
```

## Result shape

Each task result contains:

- `result`: bitstring-to-counts mapping;
- `uni_status`: normalized task state such as `completed` or `failed`;
- `result_meta`: task ID, device, raw response and execution metadata;
- `postprocessing`: output of the configured counts postprocessing stage.

Check that the counts sum equals the requested shot count before analysis.
Bitstring order follows the platform measurement order stored in `result_meta`.

## Offline verification and live opt-in

Start with the statevector simulator and the same circuit:

```python
result = circuit.compile().device(device="statevector").run(shots=1024)
```

Then list live devices and submit a small shot count. A live device ID is an
explicit opt-in; TyxonQ does not silently redirect simulator calls to hardware.

## Limitations

- Hardware execution requires valid credentials and a visible device.
- `shots=0` is for exact simulator/state access, not for hardware sampling.
- Pulse execution requires a pulse-capable target and a calibrated program;
  gate and pulse paths are not interchangeable.
- Result bitstrings must not be reversed unless `result_meta` says the platform
  measures in the opposite order.
