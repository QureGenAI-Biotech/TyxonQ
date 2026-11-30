# Unified Numerics Backend Policy

This policy records the 2026-11 audit result. It prioritizes reproducible
workflows and deliverable execution paths over the convenience of forcing every
module through a single backend abstraction.

## Audit summary

| Area | Unified backend status | Decision |
|---|---|---|
| `devices/simulators/{statevector,mps,density_matrix}/engine.py` | Uses `ArrayBackend` through `get_backend` | Keep |
| `libs/quantum_library/kernels/*` | Array operations use the numerics backend | Keep |
| `core/ir/circuit.py` and selected VQE wavefunctions | Uses `get_backend` | Keep |
| `compiler/` | No real numerical simulation calls | Direct NumPy/SDK use is allowed |
| `applications/chem/dynamics/` | NumPy and SciPy propagation | Direct use is allowed |
| VQE wavefunction layer | Mixed NumPy and `get_backend` | Known debt; no behavior change in this refactor |
| `postprocessing/readout.py` | Backend array then NumPy scalar operations | Known debt; no behavior change in this refactor |

The `get_backend` call in LQCloud topology refers to a hardware SDK method, not
to TyxonQ's numerics backend.

## Must use the unified backend

- `tyxonq.numerics` itself;
- simulator engines;
- general tensor operators;
- new numerical kernels;
- array operations in the SQD GPU business layer.

## Direct dependencies are allowed

- PySCF ecosystem code, including SQD sampling and VQE PySCF interfaces;
- SciPy integrators and matrix exponentials;
- hardware SDK work such as LQCloud and Guodun waveform/topology handling;
- serialization and scalar statistics in postprocessing.

## Removed paper-only APIs

These names were removed because production code never called them and the
documented signatures did not match tests:

- `vectorize_or_fallback`
- `VectorizationPolicy`
- `safe_for_vectorization`
- `warn_as_error`
- `is_valid_vectorization_policy`
- `tyxonq.numerics.vectorization_checks`

## Backend inventory

`ArrayBackend` covers `numpy`, `pytorch`, `cupy` and `metal` (MLX). General
automatic selection follows CuPy CUDA, MLX Metal and PyTorch CPU. cuPyNumeric
has reached end of life and was removed. CUDA-Q is not a general array backend.

SQD uses the native CUDA or Metal SBD algorithms in `numerics/sbd/`, or PyTorch
CPU. It follows the hardware priority strictly and does not silently downgrade
on numerical failure. See `technical_references/sqd_gpu_backends` for details.
