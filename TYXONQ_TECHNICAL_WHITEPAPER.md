# TyxonQ Technical Architecture Report

## TyxonQ: a hardware-realistic quantum computing framework

## Abstract

TyxonQ is an industrial-ready quantum programming framework designed around the
real execution chain: stable circuit IR, typed compilation, canonical provider
drivers, counts-first results and explicit postprocessing. The framework keeps
device-independent algorithms separate from vendor dialects, while making
hardware constraints visible at the API boundary.

The current architecture has six central properties:

1. A stable `Circuit` IR shared by algorithms, compilers and devices.
2. A two-layer compiler that separates device-independent passes from provider
   dialect lowering.
3. A canonical provider runtime with manifests, drivers and explicit capability
   declarations.
4. Counts-first result semantics with normalized status, metadata and
   postprocessing.
5. An `ArrayBackend` protocol for general numerical work, plus native CUDA and
   Metal SBD solvers for SQD selected-CI.
6. Realistic pulse, chemistry and dynamics workflows that do not hide hardware
   constraints behind simulation conveniences.

Detailed current measurements are in
[`docs/source/technical_references/performance_leadership.rst`](docs/source/technical_references/performance_leadership.rst);
this report describes architecture and contracts rather than claiming permanent
framework superiority.

## 1. Design context

Quantum software frameworks often fail at the handoff between an algorithm and
a real device. The algorithm sees an idealized circuit; the compiler sees a
vendor target; the driver sees a task submission; and the user receives
provider-specific results. TyxonQ makes each handoff explicit:

```text
Problem
  -> Hamiltonian / model
  -> Circuit IR
  -> typed compilation
  -> CompiledProgram
  -> device execution
  -> normalized counts
  -> postprocessing
```

This chain supports two execution paths:

- **Numeric path**: exact statevector, MPS or density-matrix simulation, with
  PyTorch autograd where needed.
- **Device path**: sampled execution on simulators or real hardware, with
  shots, topology and provider metadata preserved.

The two paths share circuit and Hamiltonian representations. They do not pretend
that sampled counts are state vectors or that a numerical result proves
hardware readiness.

## 2. Source layout

```text
src/tyxonq/
  core/            Circuit IR, Hamiltonian, waveforms and types
  compiler/        gate compiler, pulse compiler and compile API
  platforms/       canonical provider registry and vendor dialects
  devices/         simulator and hardware drivers
  numerics/        ArrayBackend, accelerator helpers and native SBD
  postprocessing/  counts analysis, mitigation and shadows
  applications/    chemistry, dynamics, spin and QML workflows
  libs/            reusable circuits, encodings, optimizers and kernels
```

Vendor-specific code belongs under `platforms/<vendor>/`. Device-independent
compiler stages must not import vendor SDKs. This boundary keeps routing,
lowering and driver behavior in the dialect layer without weakening the core IR.

## 3. Stable circuit IR

`Circuit` stores qubit count, operations, parameters and metadata. The core
fields are intentionally small; richer compiler and provider data lives in
metadata.

```python
import tyxonq as tq

circuit = tq.Circuit(2)
circuit.h(0).cx(0, 1)
circuit.measure_z(0).measure_z(1)
```

Measurements are explicit for hardware jobs. The IR does not silently add a
measurement block, and the public API has no `measure_all` method.

Waveforms are also IR objects. `tyxonq.core.ir.waveforms` owns waveform
definitions; `from tyxonq import waveforms` is an established public alias.
Numerical sampling and pulse simulation consume those definitions without
owning them.

## 4. Two-layer compiler

`Circuit.compile` accepts typed keywords:

```text
platform, output, basis_gates, decompose, route, optimize, simplify,
device_rule, target, options
```

The legacy engine keyword remains only as a compatibility alias. A no-argument
`compile()` is a chainable no-op. There is no generic pass-list argument and no
external optimization-level argument.

The first layer performs device-independent decomposition, routing,
optimization and simplification. The second layer lowers the result to a target
dialect such as Qiskit, OpenQASM 2, QCIS or a native SpinQ/LQCloud format.

```python
# Local typed compilation
compiled = circuit.compile(basis_gates=["h", "rz", "cx"], optimize=2)

# Explicit QASM2 interoperability
circuit.compile(platform="qiskit", output="qasm2")
```

Provider compilation returns a `CompiledProgram` with layout, measurement and
runtime metadata. `platforms/execution.py` validates, submits and queries that
program; it does not recompile it.

Hamiltonian grouping is a library capability in
`tyxonq.libs.hamiltonian_encoding.hamiltonian_grouping`. Shot count is a runtime
device option. Neither is represented as a user-facing compiler pass.

## 5. Canonical provider runtime

Provider ids come from `src/tyxonq/platforms/registry.py`:

| Provider | Scope | Status |
|---|---|---|
| `tyxonq` | TyxonQ Cloud / Homebrew_S2; aliases `default`, `native` | Supported |
| `qcos` | WuYue cloud through `wuyue` SDK | Supported |
| `lqcloud` | LQCloud gate lowering and topology | Supported |
| `guodun` | QCIS gates and native-gate pulse-QCIS | Supported |
| `spinq` | SpinQit native gate circuits | Supported with isolated SDK environment |
| `spinqlab` | SpinQLab Link constant pulses | Experimental feasibility adapter |
| `quafu` | BAQIS Quafu OpenQASM 2 submission | Supported |
| `ibm` | IBM interoperability skeleton | Skeleton only |

Each manifest declares compiler, driver, topology and capabilities. Drivers own
login, one-shot submission, query and optional cancellation. They never
silently resubmit failed tasks, widen shot counts or invent physical layouts.

```python
results = (
    circuit.compile()
    .device(provider="tyxonq", device="homebrew_s2", shots=1024)
    .run(wait_async_result=True)
)
```

Provider-scoped credentials resolve from explicit arguments, `tq.set_token`,
TyxonQ environment variables and, where supported, provider SDK variables.
Non-TyxonQ providers do not fall back to `TYXONQ_API_KEY`.

## 6. Counts-first results

A normalized result payload contains:

- `result`: bitstring-to-counts mapping;
- `uni_status`: normalized task state;
- `error`: provider error text;
- `result_meta`: task id, device, layout and raw response;
- `postprocessing`: configured counts analysis output.

```python
counts = results[0]["result"]
status = results[0]["uni_status"]
total = sum(counts.values())
```

Hardware bitstrings follow the platform measurement order recorded in
`result_meta`. Users must not reverse bitstrings without that metadata. A
completed result must have a count total consistent with the requested shots.

Postprocessing operates on counts and includes expectation evaluation,
readout mitigation, classical shadows and metrics. It never claims that sampled
hardware returned a state vector.

## 7. Numerics boundary

`ArrayBackend` covers NumPy, PyTorch, CuPy and MLX. Simulator engines, general
tensor kernels and new numerical kernels use it. Direct NumPy or SciPy use is
allowed in compiler dialects, PySCF interfaces, dynamics integrators,
serialization and scalar postprocessing.

Automatic array selection follows CuPy CUDA, MLX Metal and PyTorch CPU. Device
placement for PyTorch remains under PyTorch's own API; `set_backend` selects a
backend name or instance.

SQD is deliberately different. Its automatic path follows CUDA SBD, then Metal
SBD, then PyTorch CPU. It does not automatically select PyTorch MPS. Missing
native dependencies cause a CPU fallback before dispatch; native kernel or
numerical errors always raise.

## 8. Native SBD acceleration

`numerics/sbd/cuda/` keeps the RIKEN SBD CUDA FP64 path behind pinned sources,
patches and hash-based provenance. `numerics/sbd/metal/` implements a
single-device Apple GPU SBD solver with MLX/MSL kernels for H@c, S² and
Davidson.

The Metal implementation keeps PySCF connection-table construction and small
Hermitian FP64 `eigh` on the host. Long vectors and principal contractions use
MLX/Metal. RDM defaults to CPU; optional Metal RDM accelerates only the
opposite-spin 2-RDM.

Golden validation is independent: CPU FP64 PySCF checks H@c, S², energy,
residual and RDMs. Native call counters prove actual GPU execution. No skipped
CUDA test is interpreted as a passed CUDA test.

The public SQD entry point is:

```python
from tyxonq.applications.chem.algorithms.sqd.gpu import solve_sci_gpu

result, report = solve_sci_gpu(
    ci_strings, h1e, eri, norb, nelec, backend="gpu"
)
```

Reports expose requested backend, resolved backend, device, selection reason,
precision mode, RDM backend and fallback status.

## 9. Pulse IR and waveform lowering

Pulse compilation converts gates to pulse operations, inlines calibration
definitions and schedules pulses:

```text
GateToPulsePass -> PulseLoweringPass -> PulseSchedulingPass
```

`inline_pulses=False` keeps waveform objects and autograd support.
`inline_pulses=True` produces a self-contained representation for JSON
serialization and TQASM 0.2 export. Virtual-Z gates are frame updates; adjacent
RZ operations on the same qubit are merged automatically.

```python
from tyxonq import Circuit
from tyxonq.compiler.pulse_compiler import PulseCompiler

circuit = Circuit(2).h(0).cx(0, 1).measure_z(0).measure_z(1)
compiler = PulseCompiler()
pulse_circuit = compiler.compile(circuit, output="pulse_ir", inline_pulses=False)
```

Vendor pulse rules remain in platform adapters. Guodun uses current `GetPulse`
calibration and native gate templates; SpinQLab supports only the native
rectangular pulse mapped from `Constant` waveforms. There is no generic guessed
conversion from arbitrary waveforms to a vendor dialect.

## 10. Quantum chemistry and AIDD

Chemistry uses PySCF molecule objects and TyxonQ ansatzes. There is no public
`tyxonq.applications.chem.Molecule` class.

```python
from tyxonq.applications.chem import UCCSD
from tyxonq.applications.chem.molecule import h2

uccsd = UCCSD(mol=h2, run_fci=True)
energy = uccsd.kernel(shots=0)
```

The chemistry stack includes UCCSD, HEA, KUPCCGSD, PUCCD, LUCJ initialization,
SQD sampling workflows and selected-CI solvers. Quantum AIDD builds on the same
Hamiltonian and execution contracts, with hardware-realistic sampling available
without rewriting the chemistry model.

QNG is an optimizer utility, not a compiler stage:

```python
from tyxonq.libs.optimizer.qng import qng_metric

metric = qng_metric(state_fn, params, eps=1e-5, kernel="qng")
```

## 11. Dynamics and QM/MM

The dynamics layer defines models, circuits and observables independently of
hardware providers. Analytic or exact-diagonalization references, Trotter and
time-window convergence, finite-shot intervals and raw-record manifests form a
validation ladder before hardware pilots.

QM/MM integration connects quantum dynamics with molecular mechanics. Device
selection remains an execution concern. Hardware records are evidence for a
specific setup, not provider dependencies of the dynamics APIs and not
quantum-advantage demonstrations.

## 12. Reproducibility and performance

Performance is recorded with scripts under `examples/benchmarks/`, environment
details, commands and dates. Unit tests do not contain timing thresholds.
Correctness is decided by numerical golden checks and explicit validation, not
by relaxed tolerances.

The current user-facing snapshot includes framework comparison, numerics
workloads and a small-scale Metal SBD check. Dated research records remain in
`technical_references/` for adopted changes, negative results and build
provenance. No permanent "industry-leading" claim is made.

## 13. Current boundaries

- `ibm` is a skeleton; no production access is claimed.
- `spinqlab` has fake-SDK lifecycle coverage only; no live-device result is
  claimed.
- Pulse exports are not proof of hardware acceptance.
- Hardware bitstrings and layouts must be interpreted through `result_meta`.
- SBD Metal is single-device and mixed-precision; it is not an end-to-end FP64
  migration.
- Skipped CUDA tests and offline mocks must not be reported as live hardware
  validation.

## 14. Documentation

The documentation follows the same architecture as the code:

- `docs/source/index.rst`: product entry point
- `docs/source/hardware/`: canonical providers, credentials and execution model
- `docs/source/user_guide/`: task-oriented workflow guides
- `docs/source/tutorials/`: beginner, intermediate and advanced examples
- `docs/source/api/`: generated API reference
- `docs/source/technical_references/`: architecture and dated studies

This report is the root technical architecture document and remains at
`TYXONQ_TECHNICAL_WHITEPAPER.md`.
