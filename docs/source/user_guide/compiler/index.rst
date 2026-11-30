==================
Compiler Pipeline
==================

The TyxonQ compiler turns a high-level :class:`tyxonq.Circuit` into an IR,
source string or hardware dialect through one typed entry point. Platform-specific
lowering lives in ``tyxonq.compiler.platforms``; measurement grouping and shot
planning are separate libraries/runtime options, not compiler pass names.

.. contents:: Contents
   :depth: 2
   :local:

Entry points
============

- :func:`tyxonq.compiler.api.compile` returns a ``CompileResult`` dictionary.
- :meth:`tyxonq.Circuit.compile` forwards the same typed arguments and supports
  chaining. With no explicit arguments it is a no-op.

.. code-block:: python

   import tyxonq as tq
   from tyxonq.compiler.api import compile

   circuit = tq.Circuit(2).h(0).cx(0, 1)

   result = compile(circuit, platform="tyxonq", output="ir", optimize=2)
   compiled = result["circuit"]

   chained = (
       tq.Circuit(2)
       .h(0)
       .cx(0, 1)
       .compile(platform="tyxonq", optimize=2, simplify=True)
       .device(provider="simulator", device="statevector", shots=1024)
       .run()
   )

Typed controls
==============

.. list-table:: Common compile arguments
   :header-rows: 1
   :widths: 20 35 45

   * - Argument
     - Meaning
     - Typical use
   * - ``platform``
     - Target compiler/platform
     - ``tyxonq``, ``pulse``, ``lqcloud``, ``guodun``, ``qiskit``
   * - ``output``
     - Output representation
     - ``ir``, ``qasm2``, ``qasm3``, ``qiskit``, platform dialect
   * - ``basis_gates``
     - Native gate set
     - Decomposition target
   * - ``decompose``
     - Enable or configure decomposition
     - ``True``, ``False``, ``DecomposeSpec``
   * - ``route``
     - Enable or configure routing
     - ``True``, ``False``, ``RoutingSpec``
   * - ``optimize``
     - Optimization level 0–3
     - ``0`` for debugging, higher for production
   * - ``simplify``
     - Light-cone simplification
     - Sparse-measurement circuits
   * - ``device_rule``
     - Device capabilities
     - Coupling map and qubit count
   * - ``options``
     - Platform-specific options
     - Dialect-specific parameters

Platforms and dialects
======================

Core compilation stays device-agnostic. Hardware-facing code lives under
``tyxonq.compiler.platforms.<vendor>`` and translates the common compilation
result into each provider's native dialect. Do not add hardware-specific passes
to ``gate_compiler`` or ``pulse_compiler``.

Pulse compilation
=================

Select pulse compilation with ``platform="pulse"`` or use
:func:`tyxonq.compiler.api.compile_pulse`. Pulse output can be ``pulse_ir``,
``tqasm`` or OpenQASM 3 with ``defcal`` blocks.

Measurement grouping
====================

Pauli-term grouping is available through
:mod:`tyxonq.libs.hamiltonian_encoding.hamiltonian_grouping`:

.. code-block:: python

   from tyxonq.libs.hamiltonian_encoding.hamiltonian_grouping import (
       group_qubit_operator_terms,
   )

   constant, groups = group_qubit_operator_terms(qop, num_qubits)

Runtime shot counts belong to device execution, for example
``.device(..., shots=4096).run()``. There is no ``shot_scheduler`` compile pass.

Best practices
==============

1. Start with ``compile(optimize=0)`` while debugging.
2. Validate physical qubit mappings before hardware submission.
3. Use platform dialects only through ``tyxonq.compiler.platforms``.
4. Profile complete workloads before enabling extra transforms.
5. Reuse compiled results when the circuit and options are unchanged.

Related resources
=================

- :doc:`/api/compiler/index` - Compiler API reference
- :doc:`../devices/index` - Device execution guide
- :doc:`/api/core/index` - Core API
- :doc:`/technical_references/performance_leadership` - Current performance snapshot
