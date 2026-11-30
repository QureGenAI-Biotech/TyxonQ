# TyxonQ Examples

This directory contains runnable learning, reproduction, and benchmark scripts.
Examples are not part of pytest default discovery.

## Layout

- `getting_started/`: minimal circuit, compilation, Hamiltonian, and API entry points.
- `algorithms/`: VQE, QAOA, gradients, noise, and general algorithm workflows.
- `chemistry/`: LUCJ/SQD/EWF and molecular workflow examples.
- `pulse/`: pulse programming, calibration tutorial, and defcal examples.
- `cloud/`: TyxonQ Cloud and third-party provider submission examples.
- `quantum_dynamics/`: quantum dynamics and QD benchmarks.
- `qmmm/`: QM/MM and molecular dynamics workflows.
- `benchmarks/`: performance, scaling, and profiling scripts.
- `ml_drug_design/`: GQE/SMILES transfer-learning workflow.
- `qml/`: RiverONE quantum machine learning workflow.
- `provider_template/`: minimal files for adding a new provider.

## Conventions

- Prefer the unified chain API: `Circuit.compile().device(...).run(...)`.
- Hardware examples must fail safely when credentials are absent; use `--run-online`
  or explicit credentials only when the script documents live submission.
- Benchmark scripts are for reproduction and profiling, not correctness gates.

Detailed user documentation lives in `docs/source/`; provider and chemistry guides
are linked from the Sphinx navigation.
