==============
Cloud Examples
==============

These examples use canonical provider ids. Provider-specific setup, credentials
and status are documented in :doc:`../hardware/index`.

.. note::
   A hardware device id is an explicit live submission. Validate locally first.

Local verification
==================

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

List available devices
======================

.. code-block:: python

   import tyxonq as tq

   print(tq.api.list_devices(provider="tyxonq"))
   print(tq.api.list_devices(provider="qcos"))
   print(tq.api.list_devices(provider="lqcloud"))

Hardware submission
===================

.. code-block:: python

   import getpass
   import tyxonq as tq

   tq.set_token(getpass.getpass("Token: "), provider="tyxonq", device="homebrew_s2")

   results = (
       circuit.compile()
       .device(provider="tyxonq", device="homebrew_s2", shots=256)
       .run(wait_async_result=True)
   )
   print(results[0]["uni_status"], results[0]["result"])

Provider-specific options are passed through ``device()`` or ``run()``. For
example, Guodun uses ``physical_qubits`` and Quafu requires a prior
``compile(platform="qiskit", output="qasm2")``.

Task query and cancellation
===========================

.. code-block:: python

   details = tq.api.get_task_details(results[0], wait=True)

   # Only for providers that declare cancellation
   tq.api.remove_task(results[0])

Do not resubmit a failed task as an implicit retry.

Repository examples
===================

- ``examples/cloud/cloud_api_task.py``
- ``examples/cloud/cloud_api_devices.py``
- ``examples/cloud/run_circuit_on_guodun.py``
- ``examples/cloud/run_circuit_on_lqcloud.py``
- ``examples/cloud/run_circuit_on_spinq.py``
- ``examples/cloud/run_circuit_on_quafu.py``
- ``examples/qml/riverone_qml.py``

See also
========

- :doc:`../hardware/execution_workflow`
- :doc:`../hardware/tyxonq`
- :doc:`../user_guide/qml`
