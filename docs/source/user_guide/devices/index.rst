==================
Device Abstraction
==================

The device layer provides one execution surface for simulators and real
hardware. It stores provider, device, shot count and vendor options on the
circuit, then normalizes task results.

.. contents:: Contents
   :depth: 2
   :local:

Simulators
==========

.. code-block:: python

   import tyxonq as tq

   circuit = tq.Circuit(2).h(0).cx(0, 1)
   circuit.measure_z(0).measure_z(1)

   results = (
       circuit.compile()
       .device(provider="simulator", device="statevector", shots=1024)
       .run()
   )

Available engines:

- ``statevector``: dense state simulation;
- ``density_matrix``: mixed states and noise;
- ``matrix_product_state`` or ``mps``: low-entanglement circuits.

Use ``shots=0`` only for exact simulator/state access. Hardware execution
requires a positive shot count.

Hardware
========

.. code-block:: python

   results = (
       circuit.compile()
       .device(provider="tyxonq", device="homebrew_s2", shots=1024)
       .run(wait_async_result=True)
   )

Provider ids come from the registry: ``tyxonq``, ``qcos``, ``lqcloud``,
``guodun``, ``spinq``, ``spinqlab``, ``quafu`` and ``ibm``. See
:doc:`../../hardware/index` for capabilities and status.

Noise simulation
================

.. code-block:: python

   result = circuit.with_noise("depolarizing", p=0.05).run(shots=1024)

Noise configured here is a local simulation model. It is not a promise about a
hardware device's noise or calibration.

Results
========

``Circuit.run`` returns normalized payloads with ``result`` counts,
``uni_status``, ``error``, ``result_meta`` and ``postprocessing``. Hardware
providers may return one payload per submitted task.

.. toctree::
   :maxdepth: 1

   noise_simulation

See also
========

- :doc:`/api/devices/index`
- :doc:`/hardware/execution_workflow`
- :doc:`../numerics/index`
