# Numerics Acceleration Audit

This audit records the boundary between unified array backends and code that is
allowed to depend directly on NumPy, SciPy, PySCF or SDKs. Static priority labels
are no longer treated as measured speedups; the 2026-11-19 results are in
`numerics_optimization_report`.

## Backend boundaries

- General arrays: `numpy`, `pytorch`, `cupy` and `metal` (MLX). Automatic
  selection follows CuPy CUDA, MLX Metal and PyTorch CPU.
- SQD: native CUDA SBD, native Metal SBD, then PyTorch CPU. CuPy is not used as
  an SCI solver.
- MLX Metal must not silently downcast FP64/complex128 or host-fallback
  `expm` and data-dependent `nonzero`.
- CuPy `expm` still crosses the NumPy/SciPy host boundary.
- Independent CPU golden routines are correctness references, not performance
  migration targets.

## Devices and simulator kernels

Statevector, density-matrix and general gate kernels already use `ArrayBackend`
through `get_backend` and should remain there. The MPS engine was changed so
the backend instance reaches initialization, gates, SVD, truncation and
reconstruction. SVD errors now propagate instead of falling back to NumPy.

Global ZZ crosstalk construction, expectation values that cross into
NumPy/OpenFermion, probability serialization and sampling remain host-boundary
operations until a same-precision end-to-end benchmark proves an overall gain.

## Compiler and platform dialects

The gate and pulse compilers have no significant array hotspots. Small 4x4 and
2x2 matrices stay on the host. LQCloud and Guodun NumPy use is waveform
serialization and SDK-boundary work, not a general numerical kernel. Vendor
rules remain under `src/tyxonq/platforms/<vendor>/`.

## Chemistry

Adopted:

- EWF DMET fragment contribution reuse.
- LUCJ initial objective reuse.
- SBD CUDA/Metal dispatch with explicit dependency and numerical errors.
- Metal H@c, S² and Davidson kernels with CPU FP64 golden validation.

Deferred or retained:

- `quantum_info` spectral decomposition until a same-precision CUDA measurement
  shows an end-to-end gain.
- EWF and LUCJ resident GPU tensors; local devices lack FP64/complex128 support.
- SKQD integral rotation; the existing five-operand optimized contraction is
  already fast.
- SQD RDM on Metal; current CPU RDM has not been shown to dominate total time.
- Standalone CPU validation is retained as an independent golden path.

## Postprocessing

Readout matrix construction uses the unified backend. Inverse mitigation keeps
SciPy FP64 `pinv` and the counts host boundary. Improving `2^n` Pauli-term loops
or shot bit expansion must preserve bit order, integer width and serialization
semantics.

## Removed APIs

The following paper-only vectorization APIs were removed because production
code never called them:

- `vectorize_or_fallback`
- `VectorizationPolicy`
- `safe_for_vectorization`
- `warn_as_error`
- `is_valid_vectorization_policy`
- `tyxonq.numerics.vectorization_checks`

Future `device`/`to` support in `ArrayBackend` must be evaluated separately
against `torch.device` and CuPy stream semantics.
