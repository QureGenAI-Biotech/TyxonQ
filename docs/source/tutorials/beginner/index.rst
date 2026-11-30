=================
Beginner Tutorials
=================

Start here if you are new to TyxonQ. All examples use explicit measurements and
typed device options.

Build a Bell state
==================

.. code-block:: python

   import tyxonq as tq

   circuit = tq.Circuit(2)
   circuit.h(0).cx(0, 1)
   circuit.measure_z(0).measure_z(1)

Run on simulators
=================

.. code-block:: python

   statevector = (
       circuit.compile()
       .device(provider="simulator", device="statevector", shots=1000)
       .run()
   )

   mps = (
       circuit.compile()
       .device(provider="simulator", device="mps", shots=1000)
       .run()
   )

   print(statevector[0]["result"])
   print(mps[0]["result"])

Choose a simulator
==================

- ``statevector``: exact dense state for small circuits;
- ``density_matrix``: mixed states and noise;
- ``mps``: low-entanglement circuits with larger qubit counts.

Use ``shots=0`` only for exact state access, never for hardware.

Next steps
==========

- :doc:`../../getting_started/first_circuit`
- :doc:`../../getting_started/quickstart`
- :doc:`../intermediate/index`
