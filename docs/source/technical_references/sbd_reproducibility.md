# SBD Sources, Builds and Numerical Reproduction

This is a dated reproducibility record. For the current user-facing result, see
`performance_leadership`. Metal optimization history is in
`sbd_metal_optimization`.

## Fixed sources

The native SBD algorithm comes from RIKEN `r-ccs-cms/sbd`, with GPU algorithm
reference arXiv:2601.16637. `src/tyxonq/numerics/sbd/cuda/SOURCES.json` is the
single source of truth for pinned commits and SHA256 hashes:

- Core: `https://github.com/r-ccs-cms/sbd.git`, commit
  `93ebabec6c841d0ade706018b053795d8c1db9bd`.
- Python wrapper: `https://github.com/Qiskit/sbd-eigensolver-python`, commit
  `b49c22b54813be1e0344ba52f8ffd03e3825433e`.
- License: Apache-2.0.

`nvcc.patch` contains local stability fixes for two-pass Gram-Schmidt,
near-linear-dependent directions and an independent final residual. Its hash is
part of the build cache and provenance.

## CUDA build

Dependencies: NVIDIA CUDA/nvcc, OpenMPI, pybind11, mpi4py, OpenBLAS, Python
development headers and git.

```bash
python -m pip install 'tyxonq[cuda]'
python -m tyxonq.numerics.sbd.cuda.build --output-dir /absolute/path/to/sbd-build
export TYXONQ_SBD_EXTENSION_DIR=/absolute/path/to/sbd-build
```

`prepare_source()` accepts only hash-matched fixed sources, copies them into an
isolated cache and applies the patch there. It never mutates a user-provided
source tree. The resulting `sbd_build.json` records commands, compiler versions,
binding and kernel hashes, patched source hashes and extension hashes.

CUDA compilation and numerical tests were not run on the Apple Silicon
validation machine. A skipped CUDA test is not a passed CUDA test.

## Metal build

Metal needs no separate C++ extension or prebuilt metallib:

```bash
python -m pip install 'tyxonq[metal]'
```

The runtime JIT-compiles `numerics/sbd/metal/kernels.metal` through
`mlx.core.fast.metal_kernel`. Directly calling the native entry point raises
when MLX/Metal is unavailable. Through public `backend="gpu"`/`"metal"`
dispatch, an unavailable environment warns and records a CPU fallback. JIT or
native numerical failures always raise; they never trigger a numerical fallback.

## Golden protocol

The same `h1e`, chemically ordered `eri`, `ci_strings` and electron counts are
used throughout. FP64 coefficients are normalized before comparison.

1. **H@c**: PySCF `direct_spin1.absorb_h1e(..., fac=0.5)` and
   `selected_ci.contract_2e` provide an independent FP64 golden. Full and
   partial determinant spaces, alpha/beta/mixed spin and beta chunking are
   covered.
2. **S²**: PySCF `selected_ci.contract_ss` checks transitions, fermionic signs
   and empty-occupation boundaries.
3. **Energy and residual**: the final vector is renormalized and one independent
   final H@c is computed before checking Rayleigh energy, residual and
   elementwise CPU error.
4. **RDM and spin**: spin blocks, total RDMs, particle number, Hermiticity,
   energy and S² are checked. `full_cpu` validation forces `algorithm="pyscf"`
   and calls the original PySCF RDM routines; the optimized production path
   cannot validate itself.
5. **Real execution**: `native_metal_calls` must show actual H@c and S² gather
   and contract calls.
6. **Validator lifecycle**: workers are rebuilt after exceptions, death, thread
   changes or fork. `close()` is idempotent and releases device pools.

Default Metal tolerances are `2e-5` for H@c/S², `1e-4` for residual and RDM
energy, and `2e-5` for S²/RDM consistency. Tolerances are not widened to hide
algorithmic errors.

## Reproduction commands

```bash
python -m pytest \
  tests_core_module/test_numerics_metal_arrays.py \
  tests_applications_chem/test_sqd_metal_backend.py -q

PYTHONPATH=src python examples/benchmarks/sqd_gpu_benchmark.py --help
PYTHONPATH=src python examples/benchmarks/sqd_metal_scaling.py --help
```

Record setup, solve, RDM and validation phases separately. Do not judge the H@c
kernel from an end-to-end run dominated by standalone CPU validation.
