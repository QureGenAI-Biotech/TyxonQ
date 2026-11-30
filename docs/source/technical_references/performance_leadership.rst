.. _performance_leadership:

===================
Performance Snapshot
===================

This page records the current, reproducible performance snapshot for TyxonQ.
It replaces earlier framework comparisons and long-term performance guarantees:
benchmarks are point-in-time observations, not CI thresholds.

Measured on 2026-11-30 with Python 3.11.8 on macOS arm64, NumPy 2.4.6,
PyTorch 2.8.0, PySCF 2.14.0 and MLX 0.32.4. Commands and scripts are listed
below.

Framework comparison
====================

Source: ``examples/benchmarks/framework_performance_comparison.py``. Scenario:
6 qubits, 4 layers, 10 TFIM VQE steps. Times are average seconds per step from
one representative run.

.. list-table:: Current VQE step time
   :header-rows: 1
   :widths: 40 20 40

   * - Implementation
     - Average step time
     - Note
   * - **TyxonQ PyTorch autograd**
     - **0.0062 s**
     - Fastest in this run
   * - PennyLane default.qubit
     - 0.0099 s
     - Approximately 1.6x slower than TyxonQ autograd
   * - TyxonQ NumPy ``value_and_grad``
     - 0.0296 s
     - No PyTorch dependency
   * - Qiskit Estimator-style path
     - 0.0473 s
     - Approximately 7.6x slower than TyxonQ autograd
   * - TyxonQ shot-based path
     - 2.2962 s
     - Hardware-realistic sampling, not a numeric-path substitute

These numbers compare specific APIs and methods on one workload; they do not
claim universal framework superiority.

Numerics workloads
==================

Source: ``examples/benchmarks/numerics_acceleration_benchmark.py`` with
``--suite all --repeats 5``. Values are steady-state median milliseconds from
one representative run.

.. list-table:: Numerics workload medians
   :header-rows: 1
   :widths: 25 25 25 25

   * - Suite
     - Small
     - Medium
     - Notes
   * - MPS
     - 0.3011 ms
     - 0.9703 ms
     - NumPy complex128 circuit evolution
   * - quantum-info
     - 0.1235 ms
     - 1.3517 ms
     - RDM, entropy, fidelity, negativity, trace distance
   * - EWF
     - 6.2393 ms
     - 45.6229 ms
     - SCF setup recorded separately
   * - LUCJ
     - 10.3970 ms
     - 9.6530 ms
     - Small/medium problem shapes differ
   * - SKQD
     - 0.0941 ms
     - 0.1145 ms
     - Five-operand optimized ERI rotation
   * - Readout
     - 0.0692 ms
     - 0.3149 ms
     - 100000-shot inverse mitigation

Metal SBD small-scale check
===========================

Source: ``examples/benchmarks/sqd_metal_scaling.py --norb 4 6 8 10
--repeats 3 --max-cycles 40``. Ratios below are ``Metal / CPU FP32`` or
``Metal / MPS``; values below 1 mean Metal is faster.

.. list-table:: Metal SBD representative ratios
   :header-rows: 1
   :widths: 20 25 25 25 25

   * - Determinants
     - H@C Metal/CPU32
     - Solver Metal/CPU32
     - H@C Metal/MPS
     - Solver Metal/MPS
   * - 36
     - 11.527
     - 11.880
     - 0.463
     - 0.466
   * - 225
     - 2.654
     - 8.939
     - 0.157
     - 0.469
   * - 784
     - 0.963
     - 6.078
     - 0.150
     - 0.512
   * - 2025
     - 0.942
     - 3.120
     - 0.219
     - 0.458

At these small sizes Metal is still slower than CPU FP32 but faster than MPS.
The larger, two-round PR21 crossover data remains a dated research record in
``sbd_metal_optimization`` and is not replaced by this small-scale snapshot.

Reproduction commands
=====================

.. code-block:: bash

   PYTHONPATH=src python examples/benchmarks/framework_performance_comparison.py

   PYTHONPATH=src python examples/benchmarks/numerics_acceleration_benchmark.py \
     --suite all --scale small --repeats 5

   PYTHONPATH=src python examples/benchmarks/numerics_acceleration_benchmark.py \
     --suite all --scale medium --repeats 5

   PYTHONPATH=src python examples/benchmarks/sqd_metal_scaling.py \
     --norb 4 6 8 10 --repeats 3 --max-cycles 40

Scope
=====

- Performance is not asserted in unit tests and has no CI hard threshold.
- Results are point-in-time observations; rerun before quoting them.
- Historical optimization reports remain valuable evidence but are not the
  user-facing performance summary.
