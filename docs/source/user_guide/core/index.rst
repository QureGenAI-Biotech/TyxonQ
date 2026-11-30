==============
Core Module
==============

The core module defines the stable circuit IR and the public objects used by
compilers, devices and applications.

Circuit IR
==========

.. code-block:: python

   import tyxonq as tq

   circuit = tq.Circuit(2)
   circuit.h(0).cx(0, 1)
   circuit.measure_z(0).measure_z(1)

A circuit stores its qubit count, operations and metadata. Metadata carries
compiler and provider information such as layout, measurement mapping and pulse
libraries.

Gates and parameters
====================

.. code-block:: python

   theta = tq.Param("theta")
   circuit = tq.Circuit(1)
   circuit.rx(0, theta).rz(0, 0.25)

Use the PyTorch numeric backend when gradients through ``state()`` are needed.

State and counts
================

.. code-block:: python

   psi = circuit.state(form="numpy")
   results = (
       circuit.compile()
       .device(provider="simulator", device="statevector", shots=1024)
       .run()
   )

``state()`` is a simulator API. Hardware execution returns normalized counts in
``results[0]["result"]``.

Error handling
==============

.. code-block:: python

   try:
       results = circuit.compile().device(
           provider="tyxonq", device="homebrew_s2", shots=1024
       ).run(wait_async_result=True)
   except Exception as exc:
       print(f"Execution failed: {exc}")

Check ``uni_status`` and ``error`` in returned payloads for provider-level
failures that do not raise.

Best practices
==============

- Add measurements explicitly.
- Keep metadata for debugging compiled circuits.
- Verify locally before hardware submission.
- Use canonical provider ids only.

See also :doc:`/api/core/index`, :doc:`/api/core/circuit_methods` and
:doc:`/hardware/execution_workflow`.
