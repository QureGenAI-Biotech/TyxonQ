# IBM

## Status and scope

The canonical provider id `ibm` is registered as an interoperability skeleton.
It exists so provider discovery, driver resolution and translator experiments
have a stable location. It is **not** a production hardware connection.

The manifest declares no asynchronous execution, query support or cancellation.
The driver returns an empty device list and raises `NotImplementedError` for
submission and query.

## Installation and SDK constraints

No IBM-specific extra is installed by TyxonQ. Do not infer access to IBM
backends from the presence of this provider id.

## Credentials

There is no production credential path in this skeleton. Do not send an IBM
token to this provider or store one in TyxonQ configuration for it.

## Compile options and dialect

TyxonQ's Qiskit interop can still emit OpenQASM 2 or Qiskit circuits for
external IBM tooling:

```python
import tyxonq as tq

circuit = tq.Circuit(2)
circuit.h(0).cx(0, 1).measure_z(0).measure_z(1)
circuit.compile(platform="qiskit", output="qasm2")
```

That statement is a local translation. It does not submit through the `ibm`
provider.

## Submit, query and cancel

```python
import tyxonq as tq

print(tq.api.list_devices(provider="ibm"))  # []
```

Calling submission or task query through this provider is not wired yet and
raises `NotImplementedError`. Cancellation is unavailable.

## Device naming

No device catalog is exposed. Names used by external IBM tooling do not become
TyxonQ device IDs until a real adapter is implemented.

## Result shape

No normalized hardware result is produced by this provider.

## Offline verification and live opt-in

There is no live opt-in. Use a supported provider from
{doc}`index` for hardware execution, or export QASM2 locally and submit it with
IBM's own tooling under its own account controls.

## Limitations

- Skeleton only; no submission, query or cancellation.
- No live device list.
- No production access claim.
- Any future adapter should live in `src/tyxonq/platforms/ibm/` and keep
  vendor-specific rules out of the device-independent compiler core.
