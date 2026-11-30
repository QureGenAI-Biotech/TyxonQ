==========================
Your First Quantum Circuit
==========================

This guide builds and runs a Bell state, then shows how the same circuit moves
to a hardware provider.

Build the circuit
=================

.. code-block:: python

   import tyxonq as tq

   circuit = tq.Circuit(2)
   circuit.h(0).cx(0, 1)
   circuit.measure_z(0).measure_z(1)

The H gate creates superposition and CNOT entangles the two qubits. The two
``measure_z`` calls make the circuit executable on hardware.

Run the circuit
===============

.. code-block:: python

   results = (
       circuit.compile()
       .device(provider="simulator", device="statevector", shots=1024)
       .run()
   )
   print(results[0]["result"])
   # Approximately {'00': 512, '11': 512}

Inspect the state
=================

.. code-block:: python

   bell = tq.Circuit(2).h(0).cx(0, 1)
   psi = bell.state(form="numpy")
   print(psi)
   # [0.707..., 0., 0., 0.707...]

The state is ordered by the simulator's qubit convention. For hardware counts,
use ``result_meta`` rather than assuming the same bit order.

Parameterized circuits
======================

.. code-block:: python

   theta = tq.Param("theta")
   circuit = tq.Circuit(2)
   circuit.ry(0, theta).cx(0, 1).measure_z(0).measure_z(1)

For gradient work, select the PyTorch numerically and call ``state()`` with a
tensor parameter. See :doc:`../user_guide/advanced/autograd_support`.

Move to hardware
================

.. code-block:: python

   results = (
       circuit.compile()
       .device(provider="tyxonq", device="homebrew_s2", shots=256)
       .run(wait_async_result=True)
   )

Before a live run, check credentials, topology, gate support and shot count on
the provider page in :doc:`../hardware/index`.

Next steps
==========

- :doc:`first_chemistry`
- :doc:`../user_guide/core/index`
- :doc:`../user_guide/compiler/index`
- :doc:`../tutorials/index`
