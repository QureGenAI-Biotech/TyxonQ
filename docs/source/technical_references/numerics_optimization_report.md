# Numerics Optimization Report

This is a dated research record, not the user-facing performance summary. For
current point-in-time results, see `performance_leadership`.

Date: 2026-11-19
Benchmark: `examples/benchmarks/numerics_acceleration_benchmark.py`

## Method

The optimization work followed this protocol:

1. profile a real workload;
2. estimate the Amdahl upper bound from the measured stage shares;
3. make independent changes;
4. verify numerical and API equivalence;
5. repeat in two independent processes.

An isolated operator speedup was not accepted as an application-level gain. The
adoption threshold was at least a 5% improvement in a representative end-to-end
median, reproduced in a second process. Small boundary cases were not used as
evidence.

Environment: macOS arm64, Python 3.11.8, NumPy 2.4.6, SciPy 1.15.3, PyTorch
2.8.0, PySCF 2.14.0 and MLX 0.32.4. Timings are steady-state medians in
milliseconds. Python peak memory was measured separately with `tracemalloc` and
is not a complete native memory measurement.

## Adopted changes

### MPS backend propagation and native SVD

The MPS engine now propagates its backend instance through initialization, gate
application, SVD, truncation and reconstruction. The implicit NumPy SVD fallback
was removed; unsupported precision or device combinations now raise instead of
silently changing backend.

| Scale | Baseline | R1 | R2 | Final |
| --- | ---: | ---: | ---: | ---: |
| Small | 0.314 | 0.298 | 0.299 | 0.301 |
| Medium | 1.070 | 0.982 | 0.968 | 1.013 |
| Large | 5.074 | 4.412 | 4.215 | 4.369 |

The large case improved in both repeated runs and in the final combined run.
Tensor checksums and bond shapes were unchanged. These numbers are NumPy
complex128 CPU results, not GPU results.

### EWF DMET fragment reuse

The same DMET kernel no longer recomputes cumulants, projectors and fourth-order
ERI contractions for fragment details and total energy. The global density and
effective-potential corrections remain in `dmet_total_energy`.

| Scale | Baseline | R1 | R2 | Final |
| --- | ---: | ---: | ---: | ---: |
| Small | 8.197 | 7.941 | 7.718 | 8.687 |
| Medium | 57.802 | 54.841 | 53.003 | 53.387 |
| Large | 66.902 | 57.999 | 58.150 | 59.507 |

`fragment_dmet_energy` calls per real kernel fell from four to two. All energies
matched the baseline.

### LUCJ initial objective reuse

When SciPy requests the loss at the same `x0` already computed for the loss
history, the optimizer now reuses that value and gradient. Later points are not
cached. Restricted and alpha/beta paths each avoid one full PyTorch forward and
backward pass. Loss histories, callbacks and final values matched the baseline.

| Scale | Baseline | R1 | R2 | Final |
| --- | ---: | ---: | ---: | ---: |
| Small | 14.779 | 11.749 | 11.857 | 11.729 |
| Medium | 13.051 | 10.903 | 11.190 | 11.446 |
| Large | 18.576 | 16.553 | 16.429 | 17.050 |

The SciPy parameter and gradient boundary remains NumPy CPU and FP64.

## Correctness and memory

- MPS NumPy/PyTorch CPU statevectors differed by at most `1.97e-17`.
- EWF golden energies, open-shell cases, density gradients and scanner tests
  passed.
- LUCJ restricted and alpha/beta optimization traces matched point by point.
- New keyword parameters have compatible defaults; no new application-level
  hardware dispatch layer was introduced.
- Python peak memory did not grow with problem scale for the adopted changes.

## Changes not adopted

- `quantum_info`: the large dense case spent about 60% of its time in Hermitian
  spectral decomposition and only 0.55% in RDM construction. Eliminating all
  RDM work could not reach the 5% threshold. MLX Metal and PyTorch MPS lacked a
  same-precision complex128 path.
- EWF/LUCJ resident GPU tensors: existing contractions were already optimized;
  local Apple Silicon devices did not meet the FP64/complex128 requirement.
- SKQD and readout: existing optimized contractions and SciPy FP64 `pinv` host
  boundaries were retained.
- SQD RDM on Metal: no staged profile showed that RDM dominated total runtime.

See `numerics_acceleration_audit` for the area-by-area audit and
`sbd_metal_optimization` for the dated SBD studies.
