# SQD GPU Backend Architecture

This is a dated technical record. For current user-facing numbers, see
`performance_leadership`.

## Two separate concerns

`tyxonq.numerics.get_backend()` provides general arrays: NumPy, CuPy, PyTorch
and MLX. SQD selected-CI is a specialized SBD solver path; native SBD is not a
general array backend.

Automatic hardware priority is the same for both:

1. CUDA available: general arrays use CuPy; SQD uses native CUDA SBD.
2. CUDA unavailable and Metal available: general arrays use MLX; SQD uses native
   MLX/Metal SBD.
3. Neither available: both use PyTorch CPU.

`get_backend(None)` preserves global configuration and NumPy default behavior.
Only `get_backend("auto")` applies the automatic selection. Explicit PyTorch
CUDA or MPS requests remain available for general arrays; SQD does not
automatically choose PyTorch CUDA/MPS.

## Fallback rules

SQD users set one `backend=` value:

- `"gpu"` or `"auto"`: CUDA SBD, then Metal SBD, then PyTorch CPU;
- `"cpu"`: PyTorch CPU;
- `"cuda"`/`"sbd"` or `"metal"`: explicit accelerator request.

An unavailable explicit accelerator, device or runtime raises a
`RuntimeWarning` and falls back to PyTorch CPU **before dispatch only**. Native
kernel exceptions, non-convergence or residual/RDM failures always raise and do
not switch backend. CPU FP64 golden checks are acceptance criteria, not runtime
selection conditions.

## Native SBD boundaries

### CUDA

`numerics/sbd/cuda/solver.py` keeps the RIKEN SBD CUDA FP64 path. Pinned sources,
patches and hashes are in `cuda/SOURCES.json`. The toolchain is nvcc, OpenMPI,
pybind11, mpi4py and OpenBLAS. `numerics/sbd/__init__.py` is the public algorithm
entry point; CUDA and Metal implementations are peer subpackages.

### Metal

`numerics/sbd/metal/solver.py` and `kernels.metal` implement:

- alpha same-spin, beta same-spin and mixed-spin H@c;
- MLX-resident connection tables, coefficients, operator images and Davidson
  vectors;
- two-pass Gram-Schmidt, thick restart and an independent final H@c residual;
- native S² transitions, fermionic signs and scattering;
- setup-time metadata caching and real native call counters.

PySCF connection-table construction and small Hermitian FP64 `eigh` operations
remain on the host, matching the original algorithm. Long-vector contractions
use deterministic FP32 accumulation and do not depend on process-global MLX GEMM
precision settings.

Metal RDM defaults to CPU and reports `rdm_backend="cpu"`. Optional Metal RDM
accelerates only the opposite-spin 2-RDM; 1-RDM and same-spin 2-RDM remain CPU
FP64. Scale limits, Q60 compensation and failed golden checks raise instead of
silently downgrading.

The implementation does not promise MPI/NCCL, multi-node, multi-GPU determinant
sliding, distributed Allreduce or end-to-end FP64 CUDA equivalence.

## Target spin and root selection

`solve_sci` and `solve_sci_gpu` keep their five positional arguments, return
structure and backend priority. Metal `spin_tolerance` is keyword-only with a
default of `1e-4`. When `spin_sq` is set, the solver filters converged roots in
the target subspace by measured S² and explicitly fails when no valid root
exists. Unconstrained lowest roots that fail a variational-bound check are
retried under an internal policy rather than returned as known wrong roots.

Reports distinguish the selected root from all solve attempts. `gpu_history`
stores physical energies, not soft spin-penalty eigenvalues.

## RDM and persistent CPU validator

Production RDMs use `spin_rdms(..., algorithm="auto")` with a PySCF fallback out
of threshold. `full_cpu` validation forces `algorithm="pyscf"` so the optimized
factorized path cannot act as its own golden.

On POSIX, validation reuses an isolated PySCF interpreter, but every request
resends current coefficients, integrals, labels, thread count and reference
mode. Results from a previous request are never reused. Forked children close
only inherited copies, multithreaded callers serialize submissions, and the
parent pipe reaps workers at process exit.

## Public entry point

```python
from tyxonq.applications.chem.algorithms.sqd.gpu import solve_sci_gpu

result, report = solve_sci_gpu(
    ci_strings, h1e, eri, norb, nelec, backend="gpu"
)
```

Compatibility aliases such as `solve_sci_cuda`, `make_cuda_sci_solver`,
`make_sbd_sci_solver` and `solve_sci_sbd` remain. Reports include
`requested_backend`, `resolved_backend`, `device`, `selection_reason`,
`precision_mode`, `rdm_backend` and `used_cpu_fallback`, plus the legacy
`backend` key. Metal reports also include `native_metal_calls` and phased
timings.

Removed facilities include the unwired `MetalSolverBackend`, Objective-C++/pybind11
and standalone metallib build, cuPyNumeric, vectorization leftovers, SQD PyTorch
CUDA/MPS automatic solving and numerical Metal fallbacks.
