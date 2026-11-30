# SpinQLab

## Status and scope

The canonical provider is `spinqlab`. It is a separate SpinQLab Link adapter for
laboratory NMR pulse experiments; it does not use SpinQ cloud accounts or SSH
keys and is not the gate-cloud path described in {doc}`spinq`.

The current implementation is a feasibility adapter. It has fake-SDK lifecycle
coverage for native rectangular pulses but no live-device acceptance claim.

## Installation and SDK constraints

The adapter targets `spinqlablink==1.0.2`. Keep it separate from the SpinQit
environment if your laboratory setup requires different transport or SDK
versions.

```bash
python -m pip install -e .
```

## Credentials

SpinQLab uses TCP laboratory credentials, not a cloud token:

```bash
export TYXONQ_SPINQLAB_HOST="device_ip"
export TYXONQ_SPINQLAB_PORT=8181
export TYXONQ_SPINQLAB_ACCOUNT="lab_account"
export TYXONQ_SPINQLAB_PASSWORD="lab_password"
```

Confirm the pulse amplitude, duration, channel and experiment type with the
device owner before connecting.

## Compile options and dialect

The adapter maps a TyxonQ `Constant` waveform to SpinQLab's native rectangular
pulse:

```python
Pulse(path=0, phase=0, amplitude=100, width=40, detuning=0)
```

The fields are validated locally:

| Field | Range |
|---|---|
| `path` | `0` for hydrogen or `1` for phosphorus |
| `width` | `(0, 200000]` microseconds |
| `amplitude` | `[0, 100]` percent |
| `phase` | `[0, 360]` degrees |
| `detuning` | `[0, 10000]` Hz |

TyxonQ's 2 GHz waveform sampling rate is used only to convert duration to
microseconds. It does not mean SpinQLab accepts 2 GHz arbitrary samples.

## Submit, query and cancel

The driver performs one experiment per call: connect, log in, register an NMR
experiment, set native pulse parameters, execute, read the result, log out and
disconnect. `shots=1` is required; TyxonQ does not implicitly translate shots
into `repeat`. Cancellation is not supported.

## Device naming

There is no public device catalog. The host and port identify the laboratory
instrument. `tq.api.list_devices(provider="spinqlab")` exposes only the adapter
surface, not a guaranteed hardware inventory.

## Result shape

Results contain the native experiment summary and an expectation value derived
by the driver. Keep the raw payload in `result_meta` for laboratory records.
Do not treat a fake-SDK result as a calibrated physical measurement.

## Offline verification and live opt-in

```bash
PYTHONPATH=src python examples/cloud/run_pulse_on_spinqlab.py
```

The example generates a 40 microsecond, 50 percent amplitude, 90 degree phase
native pulse without connecting. Add `--run-online` only after the device owner
approves the parameters.

## Limitations

- Only `Constant` waveforms map to the native rectangular pulse.
- Gaussian, DRAG, user sampled arrays and general TQASM/OpenPulse conversions
  are rejected before a TCP connection is opened.
- No multi-channel scheduling, arbitrary microwave or magnet pulses, or
  compile-time gradient optimization.
- No live-device pulse result is claimed.
- Keep SpinQLab SDK, TCP and device rules in the platform adapter, not in the
  device-independent pulse compiler.
