===========
Quick Start
===========

This guide runs one circuit first on a local simulator and then on a supported
hardware provider. The circuit code stays the same.

Install TyxonQ
==============

.. code-block:: bash

   pip install tyxonq

Build a Bell circuit
====================

.. code-block:: python

   import tyxonq as tq

   circuit = tq.Circuit(2)
   circuit.h(0).cx(0, 1)
   circuit.measure_z(0).measure_z(1)

Explicit measurements are required for hardware execution. TyxonQ does not
silently add a measurement block to a circuit.

Run locally
===========

.. code-block:: python

   local = (
       circuit.compile()
       .device(provider="simulator", device="statevector", shots=1024)
       .run()
   )
   print(local[0]["result"])
   # Approximately {'00': 512, '11': 512}

``Circuit.run`` returns a list of normalized result payloads. Use
``result[0]["result"]`` for counts and ``result[0]["uni_status"]`` for status.

Run on hardware
===============

.. code-block:: python

   import getpass

   tq.set_token(getpass.getpass("Token: "), provider="tyxonq", device="homebrew_s2")

   live = (
       circuit.compile()
       .device(provider="tyxonq", device="homebrew_s2", shots=256)
       .run(wait_async_result=True)
   )
   print(live[0]["uni_status"], live[0]["result"])

Use canonical provider ids from :doc:`../hardware/index`. A hardware device id
is an explicit live submission.

Compile options
===============

A no-argument ``compile()`` is a chainable no-op. Use typed options when you
need explicit translation:

.. code-block:: python

   compiled = circuit.compile(
       basis_gates=["h", "rz", "cx"],
       optimize=2,
   )

The full option set is ``platform``, ``output``, ``basis_gates``, ``decompose``,
``route``, ``optimize``, ``simplify``, ``device_rule``, ``target`` and
``options``. See :doc:`../user_guide/compiler/index`.

Numerical state access
======================

For exact state access without sampling:

.. code-block:: python

   psi = circuit.state(form="numpy")
   print(psi.shape)  # (4,)

Use ``shots=0`` for exact simulator execution, never for hardware sampling.

Next steps
==========

- :doc:`first_circuit` - circuit construction details
- :doc:`first_chemistry` - a first VQE calculation
- :doc:`../hardware/execution_workflow` - compile, submit, query and counts
- :doc:`../api/index` - generated API reference
