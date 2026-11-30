=================
Advanced Examples
=================

These examples show current patterns for expectation values, grouped Pauli
terms, gradients and typed compilation.

Expectation values from counts
==============================

.. code-block:: python

   import tyxonq as tq
   from tyxonq.postprocessing.counts_expval import expval_pauli_terms

   circuit = tq.Circuit(2)
   circuit.h(0).cx(0, 1).measure_z(0).measure_z(1)

   results = (
       circuit.compile()
       .device(provider="simulator", device="statevector", shots=4096)
       .run()
   )
   values = expval_pauli_terms(results[0]["result"], terms)

Build the term list once and evaluate all terms against the same counts. Do not
rerun the circuit for each observable.

Hamiltonian grouping
====================

.. code-block:: python

   from tyxonq.libs.hamiltonian_encoding.hamiltonian_grouping import (
       group_qubit_operator_terms,
   )

   constant, groups = group_qubit_operator_terms(qop, num_qubits)

Grouping is a library utility, not a compiler pass. Shot count is a runtime
device option.

Parameter-shift gradient
========================

.. code-block:: python

   from tyxonq.libs.quantum_library.kernels.common import parameter_shift_gradient

   gradient = parameter_shift_gradient(energy_fn, params)

For automatic differentiation, use the PyTorch backend and ``Circuit.state()``.
See :doc:`../user_guide/advanced/autograd_support` and
:doc:`../tutorials/advanced/quantum_natural_gradient`.

Typed compilation
=================

.. code-block:: python

   compiled = circuit.compile(
       platform="qiskit",
       output="qasm2",
       basis_gates=["cx", "cz", "h", "rz"],
   )

Repository examples
===================

- ``examples/algorithms/``
- ``examples/chemistry/``
- ``examples/pulse/``
- ``examples/cloud/``
- ``examples/benchmarks/``

See also :doc:`../api/compiler/index` and :doc:`../technical_references/performance_leadership`.
