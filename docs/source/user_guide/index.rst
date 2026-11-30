==========
User Guide
==========

The User Guide is organized by task: build an intermediate representation,
compile it for a target, execute it on a simulator or real device, then analyze
the counts. Hardware-specific setup lives in :doc:`../hardware/index`.

Workflow
========

.. code-block:: python

   import tyxonq as tq

   circuit = tq.Circuit(2)
   circuit.h(0).cx(0, 1).measure_z(0).measure_z(1)

   results = (
       circuit.compile()
       .device(provider="tyxonq", device="homebrew_s2", shots=1024)
       .postprocessing()
       .run(wait_async_result=True)
   )

   counts = results[0]["result"]
   status = results[0]["uni_status"]

Use ``device(device="statevector")`` with the same circuit for local verification
before switching to a hardware provider. ``Circuit.device`` takes keyword
options; do not pass a positional device string in new code.

Sections
========

.. toctree::
   :maxdepth: 2
   :caption: Core workflow

   core/index
   compiler/index
   devices/index
   postprocessing/index

.. toctree::
   :maxdepth: 2
   :caption: Execution layers

   numerics/index
   pulse/index
   qml
   advanced/index

Related documentation
=====================

- :doc:`../hardware/index` - canonical providers, credentials and live execution
- :doc:`../quantum_chemistry/index` - Quantum Computing Chemistry (QCC) and Quantum AIDD
- :doc:`../quantum_chemistry/qmmm` - QM/MM and molecular dynamics
- :doc:`../quantum_chemistry/dynamics` - quantum dynamics validation ladder
- :doc:`../tutorials/index` - step-by-step examples
- :doc:`../api/index` - generated API reference
- :doc:`../libraries/index` - reusable circuit, encoding and optimizer libraries
