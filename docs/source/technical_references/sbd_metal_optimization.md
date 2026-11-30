# Metal SBD Optimization Record

This is a dated engineering record for the native Apple GPU SBD implementation.
It is not the current user-facing performance summary; see
`performance_leadership`. Build and golden details are in
`sbd_reproducibility`.

Status date: 2026-11-19.

## Conclusions

1. Metal SBD H@c, S² and Davidson execute on the Apple GPU. Evidence comes from
   explicit `mx.gpu` streams, native MSL call counters, `mx.eval` completion and
   independent CPU FP64 golden checks.
2. In the PR21 fixed 40-cycle FP32 profile, Metal H@c was faster than CPU FP32
   from 4356 to 23409 determinants. The solver was still slower at 4356 and
   faster from 8281. A fixed-cycle profile is not a converged energy result.
3. In the two-round multi-molecule scan after PR21, water, ammonia and methane
   stable crossed CPU from 8281 determinants. At 23409 determinants the overall
   wall-clock reductions were 61.11%/62.60%, 49.54%/54.34% and 54.11%/55.39%.
4. PySCF's `OpenMP is not available` warning comes from CPU thread settings and
   does not indicate whether Metal was used.
5. Correctness, real execution and speed are separate claims. A GPU stream or
   `native_metal_calls > 0` is not a speed result.
6. The implementation remains single-device. It does not claim MPI/NCCL,
   multi-node, multi-GPU or end-to-end FP64 equivalence.

## Scope

```text
tyxonq.numerics.sbd
├── cuda/   CUDA SBD, pinned sources, patches and build resources
└── metal/  single Apple GPU MLX/MSL SBD
    ├── solver.py       connection table, H@c, S², Davidson, execution evidence
    └── kernels.metal   native MSL kernels
```

General array backends and SBD algorithms are separate. SQD automatic dispatch
follows CUDA SBD, then Metal SBD, then PyTorch CPU. Missing native dependencies
fall back before dispatch; native numerical failures always raise.

Metal targets single-device real restricted selected-CI. Connection-table
construction and small Hermitian FP64 `eigh` remain on the host. Long vectors,
H@c, S² and the Davidson iteration use MLX/Metal. RDM defaults to CPU; optional
Metal covers only the opposite-spin 2-RDM.

## Implementation history

- The unwired `MetalSolverBackend`, Objective-C++/pybind11 and standalone
  metallib path were removed.
- MLX arrays and `mx.fast.metal_kernel` now implement all three H@c spin cases,
  S² and Davidson.
- Tests set the global MLX default to CPU before invoking Metal operators, then
  verify that native operators still record GPU streams.
- Timing stops only after `mx.eval`, avoiding lazy queueing as false completion.
- A CSR fused scatter experiment was correct but slower and was reverted.
- Replacing deterministic pair contraction with default `mx.matmul` failed the
  golden because of low-precision NAX behavior. With `MLX_ENABLE_TF32=0`, the
  full-FP32 path passed correctness but did not show a consistent speed win, so
  the production default is unchanged.

## Data layout

H@c has three contribution types: alpha same-spin, beta same-spin and mixed
spin. The CPU/PySCF setup builds the connection table. Metal caches pairs,
outer indices, addresses, signs, pair matrices and work vectors.

The retained `gather_slots` mapping stores source determinant addresses and
fermionic signs for every slot. Uncovered pair/outer slots use sign zero, so a
direct gather produces a complete temporary matrix. Pair contractions generate
signed link contributions directly, avoiding a second gather.

Three layout errors were caught only by staged golden checks:

1. uninitialized holes when the connection table did not cover all slots;
2. incorrect temporary row width, which must include all `outer x chunk`
   columns;
3. treating mixed-spin `(beta_link, alpha)` contributions as same-spin data.

Each fused step is compared stage by stage before running full H@c and then
end-to-end residual, energy and RDM checks.

## Benchmark protocol

`examples/benchmarks/sqd_metal_scaling.py` uses deterministic real integrals,
`nelec=(2,2)` and 36 to 23409 determinants. JIT, connection-table setup and CPU
golden acquisition are excluded from steady-state timings. Each run records
samples, median, range, precision, iteration count, H@c count, convergence,
independent residual and ratios against CPU FP32 and PyTorch MPS.

PyTorch MPS is benchmark-only. It does not change the production SQD backend
selection. MPS lacks `eigh`, so only the small Davidson projection matrix is
explicitly placed on CPU FP64; long vectors and H@c remain on MPS.

Fixed-cycle non-converged runs are workload profiles. They must not be quoted
as ground-state energies or speedups for a converged solve.

## Reproduction

```bash
PYTHONPATH=src python examples/benchmarks/sqd_metal_scaling.py \
  --norb 4 6 8 10 --repeats 5 --output metal_three_way.json

PYTHONPATH=src python examples/benchmarks/sqd_metal_scaling.py \
  --norb 12 14 15 16 17 18 --repeats 5 --output metal_break_even.json
```

For a full-FP32 MLX GEMM experiment, set `MLX_ENABLE_TF32=0` before process
start. Retained optimizations must keep all H@c, S², energy and residual golden
checks; speed must not come from reduced work, hidden CPU time or loosened
tolerances.
