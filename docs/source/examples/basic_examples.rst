===============
Basic Examples
===============

These examples use the current typed API and explicit measurement.

Bell state
==========

.. code-block:: python

   import tyxonq as tq

   circuit = tq.Circuit(2)
   circuit.h(0).cx(0, 1).measure_z(0).measure_z(1)

   results = (
       circuit.compile()
       .device(provider="simulator", device="statevector", shots=1024)
       .run()
   )
   print(results[0]["result"])

GHZ state
=========

.. code-block:: python

   n = 5
   circuit = tq.Circuit(n)
   circuit.h(0)
   for i in range(n - 1):
       circuit.cx(i, i + 1)
   for i in range(n):
       circuit.measure_z(i)

   results = (
       circuit.compile()
       .device(provider="simulator", device="mps", shots=1024)
       .run()
   )

Parameterized circuit
=====================

.. code-block:: python

   theta = tq.Param("theta")
   circuit = tq.Circuit(2)
   circuit.ry(0, theta).cx(0, 1).measure_z(0).measure_z(1)

Compile with typed options
==========================

.. code-block:: python

   compiled = circuit.compile(
       basis_gates=["h", "rz", "cx"],
       optimize=2,
       simplify=True,
   )

There is no generic ``compile_circuit`` helper and no external
optimization-level argument in the current public API.

Repository examples
===================

- ``examples/getting_started/circuit_compiler.py``
- ``examples/getting_started/circuit_chain_demo.py``
- ``examples/algorithms/``
- ``examples/benchmarks/``

See also :doc:`../getting_started/quickstart` and :doc:`../user_guide/core/index`.
