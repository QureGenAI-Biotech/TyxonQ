Architecture Overview
=====================

TyxonQ is a modular quantum computing framework built around the core workflow: **问题 → 哈密顿量 → 电路 → 编译 → 执行 → 后处理**. This document provides an overview of TyxonQ's actual architecture based on the technical whitepaper and codebase.

.. contents:: Table of Contents
   :local:
   :depth: 3

Core Workflow
=============

TyxonQ implements the complete quantum computing pipeline:

.. code-block:: text

    问题定义 (Problem Definition)
           ↓
    哈密顿量构建 (Hamiltonian Construction)  
           ↓
    量子电路构建 (Quantum Circuit Building)
           ↓
    编译优化 (Compilation & Optimization)
           ↓
    设备执行 (Device Execution)
           ↓
    后处理 (Postprocessing)

System Architecture
==================

TyxonQ adopts a layered, modular architecture:

.. code-block:: text

    ┌───────────────────────────────────────────────────────────┐
    │                Applications Layer                           │
    │    Quantum Chemistry • Optimization • Machine Learning      │
    └───────────────────────────────────────────────────────────┘
                                 │
    ┌───────────────────────────────────────────────────────────┐
    │                 Core Framework                               │
    │    Stable IR • Compiler • Device Abstraction • Numerics    │
    └───────────────────────────────────────────────────────────┘
                                 │
    ┌───────────────────────────────────────────────────────────┐
    │               Execution Engines                              │
    │    Statevector • Density Matrix • MPS • Hardware           │
    └───────────────────────────────────────────────────────────┘

Key Architectural Innovations
============================

1. **Stable IR as System Contract**
2. **Compiler-Driven Measurement Optimization** 
3. **Explicit Numeric and Circuit Execution**
4. **Counts-First Semantics**
5. **Single ArrayBackend Protocol**

Stable IR (Intermediate Representation)
======================================

TyxonQ's core IR is minimal and stable:

.. code-block:: python

    from tyxonq.core.ir.circuit import Circuit
    
    # Minimal design: num_qubits + ops sequence
    circuit = Circuit(num_qubits=2)
    circuit.h(0)      # ops: [('h', 0)]
    circuit.cx(0, 1)  # ops: [('h', 0), ('cx', 0, 1)]
    
    # Core structure:
    # - circuit.num_qubits: int
    # - circuit.ops: List[Any] - operation sequence
    # - circuit.metadata: Dict - compiler metadata

Chain API Design
===============

TyxonQ's signature chain API makes execution flow explicit:

.. code-block:: python

    import tyxonq as tq
    
    # Set numeric backend
    tq.set_backend("numpy")  # or "pytorch", "cupy"
    
    # Build circuit
    circuit = tq.Circuit(2).h(0).cx(0, 1)
    
    # Chain execution: compile → device → run
    result = (
        circuit
        .compile(passes=["measurement_rewrite", "shot_scheduler"])
        .device(provider="simulator", device="statevector", shots=1024)
        .run()
    )

Compiler Pipeline
================

Compiler transforms circuits with measurement optimization:

.. code-block:: python

    # Native compiler pipeline
    final_pipeline = [
        "rewrite/auto_measure",      # Add measurements
        "rewrite/gates_transform",   # Gate transformations  
        "measurement_rewrite",       # Group measurements
        "shot_scheduler"              # Optimize shot allocation
    ]

**Key Features:**
- Measurement grouping metadata elevation
- Deterministic shot scheduling
- Multiple compiler engines (native, qiskit)

Device Abstraction
==================

Unified device interface:

.. code-block:: python

    # Simulator devices
    statevector_result = (
        circuit
        .device(provider="simulator", device="statevector", shots=1024)
        .run()
    )
    
    density_matrix_result = (
        circuit
        .device(provider="simulator", device="density_matrix", shots=1024) 
        .run()
    )
    
    mps_result = (
        circuit
        .device(provider="simulator", device="matrix_product_state", shots=1024)
        .run()
    )
    
    # Hardware devices
    hardware_result = (
        circuit.compile(output="qasm")
        .device(provider="tyxonq", device="homebrew_s2", shots=1024)
        .run()
    )

Simulation Engines
=================

Statevector Engine
-----------------

.. code-block:: python

    # Located: src/tyxonq/devices/simulators/statevector/engine.py
    class StatevectorEngine:
        name = "statevector"
        capabilities = {"supports_shots": True}
        
        def __init__(self, backend_name=None):
            self.backend = get_backend(backend_name)
        
        def run(self, circuit, shots=None, **kwargs):
            # Statevector simulation
            # Memory: O(2^n)
            pass

Density Matrix Engine
--------------------

.. code-block:: python

    # Located: src/tyxonq/devices/simulators/density_matrix/engine.py
    class DensityMatrixEngine:
        name = "density_matrix"
        capabilities = {"supports_shots": True}
        
        def run(self, circuit, shots=None, **kwargs):
            # Density matrix simulation with noise support
            # Memory: O(4^n)
            pass

Matrix Product State Engine
--------------------------

.. code-block:: python

    # Located: src/tyxonq/devices/simulators/matrix_product_state/engine.py  
    class MatrixProductStateEngine:
        name = "matrix_product_state"
        capabilities = {"supports_shots": True}
        
        def run(self, circuit, shots=None, **kwargs):
            # MPS simulation for low entanglement
            # Memory: O(poly(n))
            pass

Numeric Backend System
=====================

ArrayBackend Protocol:

.. code-block:: python

    # Located: src/tyxonq/numerics/api.py
    from tyxonq.numerics.api import get_backend
    import tyxonq as tq
    
    # Supported backends
    tq.set_backend("numpy")        # Default, CPU
    tq.set_backend("pytorch")      # GPU + autodiff
    tq.set_backend("cupy")  # GPU accelerated
    
    # Get backend for operations
    backend = get_backend()
    array = backend.zeros((4, 4), dtype=backend.complex64)

Explicit Execution Paths
=======================

Circuit execution uses the chain API; VQE algorithms additionally expose direct
numerical evaluation without constructing a runtime object:

.. code-block:: python

    result = circuit.device(
        provider="simulator", device="statevector", shots=4096
    ).run()

    from tyxonq.applications.chem import UCCSD, molecule
    uccsd = UCCSD(molecule.h2)
    energy = uccsd.energy(shots=0)
    energy, grad = uccsd.energy_and_grad(shots=0)
    sampled = uccsd.energy(shots=2048)

Quantum Chemistry Stack
======================

Location: `src/tyxonq/applications/chem/`

HEA, UCCSD, ROUCCSD, KUPCCGSD and PUCCD provide the public execution methods.
``UCC`` is their shared chemistry/model base class and stores no execution options.
``vqe/execution.py`` contains shared validation, measurement and optimization helpers;
HEA execution lives in ``hea.py``, while module-level UCC orchestration lives in
``ucc_base.py``. ``vqe/wavefunction/ucc_numeric.py`` and ``libs/`` contain numerical implementations.

Postprocessing
=============

Counts-first semantics with unified postprocessing:

.. code-block:: python

    # Located: src/tyxonq/postprocessing/
    from tyxonq.postprocessing import metrics
    from tyxonq.postprocessing.error_mitigation import apply_zne, apply_dd, apply_rc
    
    # Basic expectation values
    ez = metrics.expectation(counts, z=[0, 1])
    ex = metrics.expectation(counts, x=[0, 1])
    
    # Error mitigation
    mitigated_result = apply_zne(circuit, executor, num_to_average=3)

Libraries
========

Circuit Library
--------------

Location: `src/tyxonq/libs/circuits_library/`

.. code-block:: python

    # Reusable circuit templates
    from tyxonq.libs.circuits_library.qiskit_real_amplitudes import build_circuit_from_template

Quantum Library
--------------

Location: `src/tyxonq/libs/quantum_library/`

.. code-block:: python

    # Numeric kernels for gates
    from tyxonq.libs.quantum_library.kernels.gates import (
        gate_h, gate_rz, gate_rx, gate_cx_4x4
    )
    
    # Density matrix operations
    from tyxonq.libs.quantum_library.kernels.density_matrix import (
        init_density, apply_1q_density, apply_2q_density
    )

Hamiltonian Encoding
-------------------

Location: `src/tyxonq/libs/hamiltonian_encoding/`

.. code-block:: python

    # OpenFermion integration
    from openfermion import QubitOperator

Cloud Integration
================

Location: `src/tyxonq/cloud/`

TyxonQ Hardware Driver:

.. code-block:: python

    # Located: src/tyxonq/devices/hardware/tyxonq/driver.py
    # Cloud API integration for TyxonQ hardware
    
    def submit_task(device, source, shots=1024, **kwargs):
        # Submit to TyxonQ cloud API
        pass
    
    def get_task_details(task, wait=True):
        # Poll for results
        pass

Directory Structure
==================

Actual source code organization:

.. code-block:: text

    src/tyxonq/
    ├── core/                       # Stable IR and operations
    │   ├── ir/
    │   │   ├── circuit.py          # Circuit IR with chain API
    │   │   └── pulse.py            # Pulse-level IR
    ├── compiler/                   # Compilation pipeline
    │   ├── api.py
    │   └── compile_engine/
    │       ├── native/             # Native compiler
    │       └── qiskit/             # Qiskit adapter
    ├── devices/                    # Device abstraction
    │   ├── base.py                 # Device protocol
    │   ├── simulators/
    │   │   ├── statevector/
    │   │   ├── density_matrix/
    │   │   └── matrix_product_state/
    │   └── hardware/
    │       └── tyxonq/driver.py    # TyxonQ hardware
    ├── numerics/                   # ArrayBackend protocol
    │   ├── api.py
    │   └── backends/
    │       ├── numpy_backend.py
    │       ├── pytorch_backend.py
    │       └── cupy_backend.py
    ├── postprocessing/             # Unified postprocessing
    │   ├── metrics.py
    │   └── error_mitigation.py
    ├── applications/               # Domain applications
    │   └── chem/                   # Quantum chemistry
    │       ├── algorithms/
    │       ├── runtimes/
    │       └── molecule.py
    └── libs/                       # Library components
        ├── circuits_library/
        ├── quantum_library/
        └── hamiltonian_encoding/

Performance Characteristics
=========================

.. code-block:: text

    Engine              | Memory      | Best Use Case
    --------------------|-------------|---------------------------
    Statevector         | O(2^n)     | Pure states, < 20 qubits
    Density Matrix      | O(4^n)     | Noise modeling, < 15 qubits  
    Matrix Product State| O(poly(n)) | Low entanglement, large n

Configuration
============

.. code-block:: python

    # Global configuration
    import tyxonq as tq
    
    # Backend configuration
    tq.set_backend("numpy")  # or "pytorch", "cupy"
    
    # Device defaults
    tq.device(provider="simulator", device="statevector", shots=2048)
    tq.compile(compile_engine="native")
    
    # Use defaults
    result = tq.Circuit(2).h(0).cx(0, 1).run()

.. note::
   This architecture overview is based on TyxonQ's actual implementation
   as documented in the technical whitepaper and source code.

.. seealso::
   
   - :doc:`contributing` - Development guidelines
   - :doc:`extending_tyxonq` - Extension guide  
   - :doc:`custom_devices` - Device development
   - :doc:`testing_guidelines` - Testing practices