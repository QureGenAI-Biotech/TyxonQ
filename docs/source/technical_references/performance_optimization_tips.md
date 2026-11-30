# Performance Guidelines

This page contains current recommendations only. Dated measurements and
experiment boundaries are in `performance_leadership`,
`numerics_optimization_report` and `sbd_metal_optimization`.

## Execute a circuit once per energy evaluation

Build the Hamiltonian once and evaluate all Pauli terms against the same state
or count distribution. Do not rebuild or rerun a circuit inside an observable
loop.

Recommended order:

1. compile once with the typed options required by the target;
2. obtain one statevector, MPS result or count distribution;
3. compute expectations, postprocessing and mitigation from that result.

Hamiltonian term grouping belongs to
`tyxonq.libs.hamiltonian_encoding.hamiltonian_grouping`. Shot count is a device
execution option (`shots=`), not a compiler pass. Do not describe shot scheduling
as a user-facing compilation stage.

## Choose an execution path deliberately

- Algorithm development and gradients: numeric or device path with PyTorch
  autograd.
- Deployment without PyTorch: NumPy numeric path with built-in gradients.
- Real-device semantics: device path with `shots > 0`, used after numeric
  validation.
- Low-entanglement large states: evaluate MPS rather than dense statevectors.
- Apple Silicon SBD: use the native Metal path, with its documented precision
  and single-device limits.

## Let typed compilation handle circuit changes

Use `Circuit.compile(platform=..., output=..., basis_gates=..., route=...,
optimize=...)` for translation and optimization. There is no `passes=` argument and no external optimization-level argument. A
no-argument `compile()` is a chainable no-op.

## Select a backend with evidence

- NumPy: few dependencies and deterministic results; useful for validation.
- PyTorch: autograd and batching; useful for VQE and QAOA.
- CuPy: NVIDIA GPU array workloads.
- MLX: native SBD/SQD kernels on Apple Silicon.

Do not assume that small circuits are always faster on NumPy. Backend choice
depends on circuit size, precision, batch size and whether gradients are needed.

## Keep measurement and correctness separate

- Correctness is decided by tests and numerical golden checks, not by relaxed
  tolerances.
- Performance comes from scripts under `examples/benchmarks/` with cold-start
  and steady-state samples.
- No timing threshold belongs in unit tests.
- Every performance claim must include the environment, command and date.
