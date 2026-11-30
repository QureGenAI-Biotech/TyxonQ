===========
Devices API
===========

The device layer exposes simulator execution and canonical hardware providers
through the same ``Circuit`` chain. This page documents the shared surface;
provider-specific setup is in :doc:`/hardware/index`.

.. contents:: Contents
   :depth: 2
   :local:

Simulator execution
===================

.. code-block:: python

   from tyxonq import Circuit

   circuit = Circuit(2)
   circuit.h(0).cx(0, 1).measure_z(0).measure_z(1)

   results = (
       circuit.compile()
       .device(provider="simulator", device="statevector", shots=1024)
       .run()
   )
   print(results[0]["result"])

Available simulator devices include ``statevector``, ``density_matrix`` and
``matrix_product_state`` (also available as ``mps``). Use ``shots=0`` only for
exact simulator/state access.

Hardware execution
==================

.. code-block:: python

   import tyxonq as tq

   results = (
       circuit.compile()
       .device(provider="tyxonq", device="homebrew_s2", shots=1024)
       .run(wait_async_result=True)
   )

Provider ids are canonical: ``tyxonq``, ``qcos``, ``lqcloud``, ``guodun``,
``spinq``, ``spinqlab``, ``quafu`` and ``ibm``. Do not use ``local`` or ``cloud``
as provider names.

Device discovery
================

.. code-block:: python

   import tyxonq as tq

   print(tq.api.list_devices(provider="tyxonq"))
   print(tq.api.list_devices(provider="qcos"))

Some providers expose a static catalog because their SDK has no discovery API.
Others query live devices and require credentials.

Global defaults
===============

.. code-block:: python

   import tyxonq as tq

   tq.device(provider="simulator", device="statevector", shots=2048)
   defaults = tq.get_device_defaults()

Call-time options on ``device()`` and ``run()`` override these defaults.

Task helpers
============

.. code-block:: python

   import tyxonq as tq

   details = tq.api.get_task_details(task, wait=True)
   cancelled = tq.api.remove_task(task)

Cancellation is available only where the provider manifest declares it. Query
and cancel operations act on existing task handles; they never resubmit a job.

Result shape
============

A normalized result payload contains:

- ``result``: bitstring-to-counts mapping;
- ``uni_status``: normalized task state;
- ``error``: provider error text;
- ``result_meta``: provider job id, device, layout and raw response;
- ``postprocessing``: configured counts analysis output.

Check that counts sum to the requested shot count before analysis. Hardware
bitstrings follow the measurement order recorded in metadata.

Generated references
====================

.. toctree::
   :maxdepth: 1

   generated/tyxonq.devices.rst
   generated/tyxonq.devices.base.rst
   generated/tyxonq.devices.hardware.rst
   generated/tyxonq.devices.hardware.session.rst
   generated/tyxonq.devices.hardware.topology.rst

See also
========

- :doc:`/user_guide/devices/index`
- :doc:`/hardware/execution_workflow`
- :doc:`/api/core/index`
