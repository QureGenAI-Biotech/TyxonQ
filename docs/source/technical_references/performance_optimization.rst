========================
Performance Optimization
========================

This document provides practical guidance for optimizing current TyxonQ
workloads. Measured point-in-time results are in :doc:`performance_leadership`.

General Optimization Principles
================================

1. Choose device execution for hardware validation and the numeric path for
   fast iteration.
2. Group commuting Pauli terms with
   :mod:`tyxonq.libs.hamiltonian_encoding.hamiltonian_grouping` before sampling.
3. Select the backend by workload: NumPy for deterministic small cases, PyTorch
   for gradients, CuPy/MLX where supported.
4. Use typed ``compile`` controls such as ``optimize``, ``simplify``, ``decompose``,
   ``route`` and ``basis_gates``.
5. Set shot counts at execution time with ``.device(..., shots=...)``.

Device Path Optimization
========================

1. Measurement Grouping
-----------------------

Pauli-term grouping is a Hamiltonian-encoding utility, not a compile pass.

.. code-block:: python

   from tyxonq.libs.hamiltonian_encoding.hamiltonian_grouping import (
       group_qubit_operator_terms,
   )

   constant, groups = group_qubit_operator_terms(qop, n_qubits)

Group compatible terms before building measurement circuits so fewer circuit
executions are needed for the same Hamiltonian.

2. Shot Allocation
------------------

Shot counts are runtime settings. There is no ``shot_scheduler`` compile pass.

.. code-block:: python

   result = (
       circuit
       .compile(optimize=2)
       .device(provider="simulator", device="statevector", shots=4096)
       .run()
   )

3. Light-cone Simplification
----------------------------

Use ``simplify=True`` to prune operations that do not affect measurements.

.. code-block:: python

   simplified = circuit.compile(simplify=True)

4. Hardware-Specific Compilation
---------------------------------

**Use Qiskit Transpiler**: For IBM hardware, leverage Qiskit's optimizations

.. code-block:: python

   # Use Qiskit transpiler for hardware-specific optimization
   compiled = c.compile(
       platform="qiskit",
       output="qasm",
       optimize=3
   )

**Performance Gain**: Hardware-specific gate set, connectivity-aware routing

Numeric Path Optimization
=========================

1. Backend Selection
--------------------

**NumPy Backend**
  - **Use for**: Development, small systems (n < 12 qubits)
  - **Performance**: Moderate, CPU-bound
  
**PyTorch Backend**
  - **Use for**: Gradient-based optimization, ML integration
  - **Performance**: Automatic differentiation, GPU support
  
**CuPy Backend**
  - **Use for**: Large systems requiring GPU acceleration
  - **Performance**: High throughput on CUDA GPUs

**Example**:

.. code-block:: python

   import tyxonq as tq
   
   # Development: NumPy
   tq.set_backend("numpy")
   
   # Gradient optimization: PyTorch
   tq.set_backend("pytorch")
   
   # Large-scale GPU: CuPy
   tq.set_backend("cupy")

2. Statevector Simulation
--------------------------

**Engine Selection**:

- **Statevector**: Fast, O(2^n) memory, for pure states
- **Density Matrix**: O(4^n) memory, for mixed states/noise
- **MPS**: O(poly(n)) memory, for low-entanglement systems

**Example**:

.. code-block:: python

   # Statevector for pure states (fastest)
   result = c.device(provider="simulator", device="statevector").run()
   
   # MPS for large low-entanglement systems
   result = c.device(provider="simulator", device="mps", bond_dim=128).run()

**Performance Guide**:

- n ≤ 12: Statevector (< 1 GB memory)
- 12 < n ≤ 20: Statevector with GPU (CuPy)
- n > 20: MPS for low-entanglement, or cluster simulation

3. Tensor Contraction Optimization
-----------------------------------

**Use opt_einsum**: Optimized tensor contraction paths

.. code-block:: python

   import opt_einsum as oe
   
   # TyxonQ automatically uses opt_einsum for complex contractions
   # Manual optimization example:
   path, path_info = oe.contract_path('ij,jk,kl->il', A, B, C, optimize='optimal')

**Performance Gain**: 2-10x speedup for complex tensor networks

Quantum Chemistry Optimization
===============================

1. Active Space Approximation
------------------------------

**Problem**: Full molecular Hamiltonian requires too many qubits

**Solution**: Select chemically important orbitals

**Example**:

.. code-block:: python

   from tyxonq.applications.chem import UCCSD
   from pyscf import gto, scf
   
   mol = gto.Mole()
   mol.atom = 'H 0 0 0; H 0 0 0.74'
   mol.basis = '6-31g'  # Larger basis
   mol.build()
   
   mf = scf.RHF(mol).run()
   
   # Use active space (4 electrons, 4 orbitals)
   uccsd = UCCSD(mol, n_elec_active=4, n_orb_active=4)

**Performance Gain**: Reduces qubits from 10+ to 4, enables larger molecules

2. Ansatz Selection
-------------------

**UCCSD**
  - **Accuracy**: High
  - **Cost**: Expensive (many parameters, deep circuits)
  - **Use for**: Small molecules requiring high accuracy

**HEA**
  - **Accuracy**: Moderate
  - **Cost**: Efficient (shallow circuits)
  - **Use for**: Larger molecules, hardware execution

**k-UpCCGSD**
  - **Accuracy**: High with multiple tries
  - **Cost**: Expensive but parallelizable
  - **Use for**: Production calculations

**pUCCD**
  - **Accuracy**: Moderate (paired excitations only)
  - **Cost**: Efficient
  - **Use for**: Strongly correlated systems

3. Gradient Computation
-----------------------

**Parameter-Shift Rule** (Device Path)
  - **Method**: Evaluate circuit at shifted parameters
  - **Cost**: 2 * n_params circuit evaluations
  - **Use for**: Hardware execution, noisy simulation

**Automatic Differentiation** (Numeric Path)
  - **Method**: PyTorch autograd
  - **Cost**: Single forward + backward pass
  - **Use for**: Algorithm development, fast iteration

**Example**:

.. code-block:: python

   import tyxonq as tq
   from tyxonq.applications.chem import UCCSD
   
   # Numeric path: autograd
   tq.set_backend("pytorch")
   uccsd = UCCSD(mol)
   energy, grad = uccsd.energy_and_grad(params)  # Fast autograd
   
   # Device path: parameter-shift
   uccsd = UCCSD(mol)
   energy, grad = uccsd.energy_and_grad(params, shots=1024)  # Hardware-realistic

Memory Management
=================

1. Statevector Memory
---------------------

**Memory Requirements**:

.. code-block:: python

   # Memory = 2^n * 16 bytes (complex128)
   # n=10: 16 KB
   # n=20: 16 MB
   # n=30: 16 GB
   # n=40: 16 TB (not feasible)

**Optimization**: Use MPS for n > 25 with low entanglement

2. Batch Processing
-------------------

**Problem**: Multiple circuits overwhelm memory

**Solution**: Batch execution with memory cleanup

.. code-block:: python

   results = []
   for batch in circuit_batches:
       batch_results = device.batch_run(batch, shots=1024)
       results.extend(batch_results)
       # Memory cleanup happens between batches

3. Caching Strategy
-------------------

**TyxonQ Caching**: Hamiltonians, MPO matrices, CI mappings

**Clear Cache**:

.. code-block:: python

   from tyxonq.applications.chem import clear_cache
   
   # Clear chemistry caches between runs
   clear_cache()

Parallel Execution
==================

1. Circuit-Level Parallelism
-----------------------------

**Use batch_run**: Execute multiple circuits in parallel

.. code-block:: python

   # Sequential
   results = [device.run(c, shots=1024) for c in circuits]
   
   # Parallel (if supported by device)
   results = device.batch_run(circuits, shots=1024)

2. Shot-Level Parallelism
--------------------------

**Hardware**: Automatically parallelized by QPU

**Simulator**: Multi-threading for shot sampling

.. code-block:: python

   # NumPy backend uses multi-threading for shots
   import os
   os.environ["OMP_NUM_THREADS"] = "8"  # 8 threads

3. Parameter Optimization Parallelism
--------------------------------------

**VQE with multiple initial guesses**: Run in parallel

.. code-block:: python

   from concurrent.futures import ProcessPoolExecutor
   
   def optimize_with_init(init_params):
       uccsd = UCCSD(mol)
       return uccsd.kernel(init_params=init_params)
   
   # Parallel optimization with different initializations
   with ProcessPoolExecutor(max_workers=4) as executor:
       results = list(executor.map(optimize_with_init, init_param_list))

Benchmarking and Profiling
===========================

1. Timing Framework
-------------------

**Separate Staging and Execution**:

.. code-block:: python

   import time
   
   # Staging time (compilation, setup)
   start = time.time()
   compiled = c.compile(optimize=2)
   staging_time = time.time() - start
   
   # Execution time (circuit running)
   start = time.time()
   result = compiled.device(provider="simulator", device="statevector", shots=4096).run()
   execution_time = time.time() - start
   
   print(f"Staging: {staging_time:.3f}s, Execution: {execution_time:.3f}s")

2. Performance Metrics
----------------------

**Key Metrics**:

- **Circuit executions**: Fewer is better (via grouping)
- **Total shots**: Fewer for target accuracy (via scheduling)
- **Gate count**: Lower depth (via simplification)
- **Memory usage**: Within hardware limits
- **Wall-clock time**: End-to-end latency

3. Profiling Tools
------------------

**Python Profiling**:

.. code-block:: bash

   # Profile TyxonQ script
   python -m cProfile -o profile.stats your_script.py
   
   # Analyze with snakeviz
   pip install snakeviz
   snakeviz profile.stats

**GPU Profiling** (PyTorch/CuPy):

.. code-block:: python

   import torch
   
   # PyTorch profiler
   with torch.profiler.profile() as prof:
       energy = uccsd.kernel(shots=0)
   
   print(prof.key_averages().table(sort_by="cuda_time_total"))

Common Performance Pitfalls
============================

1. **Missing measurement grouping**: repeated circuit execution
2. **Uniform shot allocation**: avoidable shots
3. **Wrong backend for use case**: NumPy for large systems → OOM
4. **Deep UCCSD on hardware**: Circuit too deep for current devices
5. **Ignoring active space**: Full molecule → too many qubits
6. **No caching cleanup**: Memory leaks in long runs
7. **Sequential circuit execution**: Miss parallelization opportunities

Performance Best Practices
===========================

1. **Start with numeric path**: Fast iteration for algorithm development
2. **Validate with device path**: Ensure hardware-realistic behavior
3. **Use appropriate backend**: NumPy → PyTorch → CuPy as needed
4. **Use the right optimization tools**: Hamiltonian grouping, runtime shot counts, typed compile simplification
5. **Profile before optimizing**: Measure, don't guess
6. **Batch circuit execution**: Amortize overhead
7. **Monitor memory usage**: Avoid OOM with MPS or active space

Conclusion
==========

TyxonQ's architecture provides multiple optimization levers:

- **Hamiltonian- and runtime-aware**: Pauli grouping and shot allocation
- **Execution flexibility**: Device vs. numeric paths
- **Backend selection**: NumPy/PyTorch/CuPy/MLX
- **Domain-specific**: Active space, ansatz selection, cloud offloading

By understanding these mechanisms and applying them appropriately, users can achieve:

- fewer circuit executions through measurement grouping
- fewer total shots through shot scheduling
- faster parameter gradients through autograd where applicable
- workload-specific acceleration from GPU/native kernels

For current measured results, see :doc:`performance_leadership`. Reproducible scripts live in ``examples/benchmarks/``.
