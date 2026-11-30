<h2><p align="center">TyxonQ</p></h2>
<h3><p align="center">An industrial-ready, hardware-realistic quantum computing framework</p></h3>

[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](https://opensource.org/licenses/Apache-2.0)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue)](https://www.python.org/downloads/)
[![Quantum Hardware](https://img.shields.io/badge/Quantum%20Hardware-Canonical%20Providers-brightgreen)](docs/source/hardware/index.rst)

For other languages: [中文](README_cn.md) · [日本語](README_jp.md)

TyxonQ is a quantum programming framework built around real execution
constraints. One chain API takes a circuit from stable IR through a typed,
two-layer compiler to simulators or canonical hardware providers, then returns
counts-first results with explicit metadata. The same model supports quantum
chemistry, dynamics, pulse control and quantum machine learning.

## Why TyxonQ

- **Hardware is a first-class target.** Provider ids, dialects, credentials,
  topology, shots and task state are explicit rather than hidden in a backend
  object.
- **One stable circuit IR.** Algorithms, compilers and devices exchange a small
  `Circuit` representation plus typed metadata.
- **Two-layer compiler.** Device-independent optimization is separated from
  vendor dialect lowering under `src/tyxonq/platforms/<vendor>/`.
- **Counts-first execution.** Drivers normalize task status, counts and raw
  metadata; postprocessing works on sampled distributions.
- **Real numerical workloads.** `ArrayBackend`, native SBD, SQD GPU backends,
  waveform IR and reproducible dynamics share the same execution contracts.
- **Canonical provider registry.** `tyxonq`, `qcos`, `lqcloud`, `guodun`,
  `spinq`, `spinqlab`, `quafu` and `ibm` each have one documented path.

## Quick start

Install:

```bash
pip install tyxonq
```

Build once, verify locally, then run on hardware:

```python
import getpass
import tyxonq as tq

circuit = tq.Circuit(2)
circuit.h(0).cx(0, 1).measure_z(0).measure_z(1)

local = (
    circuit.compile()
    .device(provider="simulator", device="statevector", shots=1024)
    .run()
)
print(local[0]["result"])

tq.set_token(
    getpass.getpass("Token: "),
    provider="tyxonq",
    device="homebrew_s2",
)
live = (
    circuit.compile()
    .device(provider="tyxonq", device="homebrew_s2", shots=256)
    .run(wait_async_result=True)
)
print(live[0]["uni_status"], live[0]["result"])
```

Use explicit measurement. A no-argument `compile()` is a chainable no-op;
translation uses typed options such as `platform`, `output`, `basis_gates`,
`route`, `optimize` and `device_rule`.

### Quantum chemistry

```python
from tyxonq.applications.chem import UCCSD, HEA
from tyxonq.applications.chem.molecule import h2

uccsd = UCCSD(mol=h2, run_fci=True)
energy = uccsd.kernel(shots=0)

hea = HEA(molecule=h2, layers=2)
hea_energy = hea.kernel(shots=0)

print(f"UCCSD: {energy:.8f} Ha")
print(f"HEA:   {hea_energy:.8f} Ha")
```

There is no public `Molecule` class; use a PySCF `Mole` or a builder from
`tyxonq.applications.chem.molecule`.

### Pulse and QASM2

```python
from tyxonq import Circuit
from tyxonq.compiler.pulse_compiler import PulseCompiler

circuit = Circuit(2).h(0).cx(0, 1).measure_z(0).measure_z(1)

compiler = PulseCompiler()
pulse_circuit = compiler.compile(
    circuit,
    device_params={
        "qubit_freq": [5.0e9, 5.1e9],
        "anharmonicity": [-330e6, -320e6],
    },
    output="pulse_ir",
    inline_pulses=False,
)

circuit.compile(platform="qiskit", output="qasm2")
```

`inline_pulses=False` preserves waveform objects and autograd; `True` produces
a self-contained form for serialization and TQASM export.

## Supported hardware providers

| Provider | Target | Path | Documentation |
|---|---|---|---|
| `tyxonq` | TyxonQ Cloud / Homebrew_S2 | Native IR and OpenQASM 2 | [TyxonQ](docs/source/hardware/tyxonq.md) |
| `qcos` | China Mobile WuYue cloud | Qiskit through WuYueSDK | [QCOS](docs/source/hardware/qcos.md) |
| `lqcloud` | LQCloud | Native gate lowering and topology | [LQCloud](docs/source/hardware/lqcloud.md) |
| `guodun` | QCIS hardware | Gate-level QCIS and native pulses | [Guodun](docs/source/hardware/guodun.md) |
| `spinq` | SpinQ Cloud | Native SpinQit circuit | [SpinQ](docs/source/hardware/spinq.md) |
| `spinqlab` | SpinQLab Link | Constant-pulse feasibility | [SpinQLab](docs/source/hardware/spinqlab.md) |
| `quafu` | BAQIS Quafu | OpenQASM 2 | [Quafu](docs/source/hardware/quafu.md) |
| `ibm` | IBM interoperability | Skeleton only | [IBM](docs/source/hardware/ibm.md) |

RiverONE is a QML integration, not a hardware provider; see
[the QML guide](docs/source/user_guide/qml.rst).

## Repository layout

```text
src/tyxonq/
  core/            Circuit IR, Hamiltonian, waveforms and types
  compiler/        gate compiler, pulse compiler and compile API
  platforms/       canonical provider registry and vendor dialects
  devices/         simulators and hardware drivers
  numerics/        ArrayBackend, accelerator helpers and native SBD
  postprocessing/  counts analysis, mitigation and shadows
  applications/    chemistry, dynamics, spin and QML workflows
  libs/            reusable circuits, encodings, optimizers and kernels
examples/
  getting_started/ algorithms/ chemistry/ pulse/ cloud/
  quantum_dynamics/ benchmarks/ ml_drug_design/ qml/ qmmm/
```

## Performance snapshot

A representative 2026-11-30 run of
`examples/benchmarks/framework_performance_comparison.py` (6 qubits, 4 layers,
10 TFIM VQE steps) measured average step time:

| Implementation | Seconds per step |
|---|---:|
| TyxonQ PyTorch autograd | 0.0062 |
| PennyLane `default.qubit` | 0.0099 |
| TyxonQ NumPy `value_and_grad` | 0.0296 |
| Qiskit Estimator-style path | 0.0473 |
| TyxonQ shot-based path | 2.2962 |

These are point-in-time API/workload measurements, not universal framework
claims or CI thresholds. Current numerics and Metal results are in the
[performance snapshot](docs/source/technical_references/performance_leadership.rst).

## Documentation map

- [Documentation home](docs/source/index.rst) — start here
- [Quantum hardware](docs/source/hardware/index.rst) — providers, credentials and execution
- [User guide](docs/source/user_guide/index.rst) — circuits, compiler, devices, numerics, pulse, QML
- [Tutorials](docs/source/tutorials/index.rst) — task-oriented examples
- [API reference](docs/source/api/index.rst) — generated API pages
- [Technical references](docs/source/technical_references/index.rst) — architecture and dated studies
- [Technical whitepaper](TYXONQ_TECHNICAL_WHITEPAPER.md) — current architecture report

## Contributing and license

Contributions should preserve the compiler/platform boundary and add tests for
both offline and live paths. Live provider tests must remain opt-in.

TyxonQ is released under the Apache License 2.0.
