=================
Extending TyxonQ
=================

TyxonQ is extended through stable contracts, not by editing device-independent
core code with vendor details.

Extension points
================

- new gate or circuit templates under ``tyxonq.libs``;
- numerical backends under ``tyxonq.numerics``;
- provider dialects and drivers under ``tyxonq.platforms/<vendor>/``;
- chemistry or dynamics workflows under ``tyxonq.applications``;
- postprocessing utilities under ``tyxonq.postprocessing``.

Compiler extensions
===================

Use typed compilation options through ``Circuit.compile``:

.. code-block:: python

   compiled = circuit.compile(
       platform="qiskit",
       output="qasm2",
       basis_gates=["cx", "cz", "h", "rz"],
   )

A custom compiler should live in a platform package when it targets a specific
vendor dialect. Keep general decomposition and routing in the device-independent
compiler.

Provider extensions
===================

A provider needs:

1. a canonical id and manifest;
2. a dialect compiler if the hardware has a native language;
3. a driver with ``run``, ``get_task_details`` and optional ``remove_task``;
4. capability declarations for topology, cancellation, pulse and layout;
5. offline tests with a fake SDK and opt-in live tests.

See :doc:`/hardware/execution_workflow` for the shared execution contract.

Testing extensions
==================

.. code-block:: python

   import tyxonq as tq

   circuit = tq.Circuit(2)
   circuit.h(0).cx(0, 1).measure_z(0).measure_z(1)
   assert circuit.num_qubits == 2

Test normalized result shape and error paths, not only successful counts.
