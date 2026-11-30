========
Core API
========

The core package provides the stable circuit IR, Hamiltonian representation,
waveform definitions and execution entry points. Advanced method references are
in :doc:`circuit_methods`.

.. autoclass:: tyxonq.Circuit
   :members:
   :undoc-members:
   :show-inheritance:

Circuit construction
====================

.. code-block:: python

   from tyxonq import Circuit

   circuit = Circuit(2)
   circuit.h(0).cx(0, 1)
   circuit.measure_z(0).measure_z(1)

Add measurements explicitly. There is no ``measure_all`` method in the current
public IR.

State access
============

.. code-block:: python

   psi = circuit.state(engine="statevector", form="numpy")
   psi_alias = circuit.wavefunction(form="numpy")

``state()`` and ``wavefunction()`` return simulator states, not hardware counts.
Use ``Circuit.run()`` for sampled results.

Execution
=========

.. code-block:: python

   results = (
       circuit.compile()
       .device(provider="simulator", device="statevector", shots=1024)
       .run()
   )
   counts = results[0]["result"]
   status = results[0]["uni_status"]

Use canonical provider ids for hardware. See :doc:`/hardware/index`.

Hamiltonians
============

.. autoclass:: tyxonq.Hamiltonian
   :members:
   :undoc-members:

Waveforms
=========

Waveforms are part of the core IR and are used by the pulse compiler:

.. code-block:: python

   from tyxonq import waveforms

   drag = waveforms.Drag(amp=0.5, duration=100, sigma=20, beta=0.2)
   constant = waveforms.Constant(amp=0.5, duration=100)

Generated references
====================

.. toctree::
   :maxdepth: 1

   generated/tyxonq.core.rst
   generated/tyxonq.core.ir.rst
   generated/tyxonq.core.ir.circuit.rst
   generated/tyxonq.core.ir.pulse.rst
   generated/tyxonq.core.ir.waveforms.rst
   generated/tyxonq.core.types.rst
   generated/tyxonq.core.errors.rst

See also
========

- :doc:`circuit_methods`
- :doc:`/user_guide/core/index`
- :doc:`/api/compiler/index`
- :doc:`/api/devices/index`
