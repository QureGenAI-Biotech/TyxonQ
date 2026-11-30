========================
Hardware Execution Model
========================

Every hardware target follows the same execution model:

.. code-block:: text

   Circuit IR
     -> typed compilation for a provider dialect
     -> CompiledProgram with layout, measurement and runtime metadata
     -> provider driver submits one task
     -> task query normalizes status and counts
     -> optional postprocessing on counts

This is a contract, not a promise that every provider supports every feature.
Check the capability table in :doc:`index` and the limits on each provider page.

1. Build the circuit
====================

Add measurements explicitly. TyxonQ does not silently add a measurement block to
hardware circuits.

.. code-block:: python

   import tyxonq as tq

   circuit = tq.Circuit(2)
   circuit.h(0).cx(0, 1).measure_z(0).measure_z(1)

Use ``measure_z(...)`` or ``add_measure(...)``. Providers that apply a physical
layout interpret ``physical_qubits[i]`` as the physical qubit assigned to logical
qubit ``i``.

2. Compile with typed options
=============================

``Circuit.compile`` accepts these typed keywords:

.. code-block:: text

   platform, output, basis_gates, decompose, route, optimize, simplify,
   device_rule, target, options

The legacy engine keyword remains as a compatibility alias for ``platform``; new
code should use ``platform``. A no-argument ``compile()`` is a chainable no-op
that marks intent; it does not perform a translation by itself.

The two-layer compiler first produces a device-independent optimized IR and then
lowers it into the provider dialect. For most providers the dialect is selected
from the provider name during execution, so the chain form is sufficient:

.. code-block:: python

   chain = circuit.compile()

For a QASM2-only target such as ``quafu``, request the translation explicitly:

.. code-block:: python

   circuit.compile(platform="qiskit", output="qasm2")

3. Bind a device
================

``Circuit.device`` stores execution options on the circuit and returns the same
circuit for chaining:

.. code-block:: python

   circuit.device(
       provider="tyxonq",
       device="homebrew_s2",
       shots=1024,
   )

4. Submit and query
===================

``Circuit.run`` submits the compiled program and normalizes each task result.
Use ``wait_async_result=True`` to wait for a terminal status; use ``False`` when
you want to keep the task handle and query it later.

.. code-block:: python

   results = (
       circuit.compile()
       .device(provider="tyxonq", device="homebrew_s2", shots=1024)
       .run(wait_async_result=True)
   )

   task_result = results[0]
   print(task_result["uni_status"])
   print(task_result["result"])

Most hardware drivers return a list with one result payload per submitted task.
Keep ``result_meta`` for provider job IDs, device names, raw responses and layout
information.

Cancellation is available only where the manifest declares it. Check the
provider page before calling :py:func:`Circuit.cancel`; ``qcos``, ``spinq``,
``spinqlab`` and ``quafu`` do not expose cancellation through their upstream
interfaces.

5. Work from counts
===================

Hardware results are counts first. Do not assume that a provider returns a state
vector or that probabilities were sampled into fake counts.

.. code-block:: python

   counts = results[0]["result"]
   total = sum(counts.values())

Verify that ``total`` equals the requested shot count before interpreting the
distribution. Bitstrings follow the provider measurement order recorded in
``result_meta``; do not reverse them without checking that metadata.

Postprocessing is configured on the circuit and applied after normalized counts
are available:

.. code-block:: python

   results = (
       circuit.postprocessing(method="readout_mitigation")
       .device(provider="tyxonq", device="homebrew_s2", shots=1024)
       .run(wait_async_result=True)
   )

6. Verify offline before going live
====================================

For every provider in this section:

* list the devices visible to your credentials with ``tq.api.list_devices``;
* compile locally and inspect the generated dialect or QASM where an example or
  helper is provided;
* confirm the current topology, disabled qubits and couplers when the provider
  exposes them;
* start with a small shot count;
* submit only one live task and then query that task ID.

TyxonQ drivers do not automatically resubmit failed jobs, widen shot counts or
invent a different physical layout.
