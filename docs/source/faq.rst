==========================
Frequently Asked Questions
==========================

Installation
============

How do I install TyxonQ?
------------------------

.. code-block:: bash

   pip install tyxonq

For development from source:

.. code-block:: bash

   git clone https://github.com/QureGenAI-Biotech/TyxonQ.git
   cd TyxonQ
   python -m pip install -e .

What Python version is required?
--------------------------------

TyxonQ targets Python 3.10 through 3.12. Provider SDKs may impose narrower
constraints; see the single provider page in :doc:`hardware/index`.

How do I configure the numeric backend?
---------------------------------------

.. code-block:: python

   from tyxonq.numerics import get_backend, set_backend

   set_backend("numpy")    # default CPU backend
   set_backend("pytorch")  # autograd and batching
   set_backend("cupy")     # NVIDIA GPU arrays

``set_backend`` selects a backend name or instance. Device placement is handled
by the backend's own API. See :doc:`user_guide/numerics/index`.

Circuits
========

How do I create and measure a circuit?
--------------------------------------

.. code-block:: python

   import tyxonq as tq

   circuit = tq.Circuit(2)
   circuit.h(0).cx(0, 1)
   for qubit in range(circuit.num_qubits):
       circuit.measure_z(qubit)

TyxonQ does not require a ``measure_all`` convenience method; add explicit Z
measurements with ``measure_z`` or ``add_measure``. Hardware providers require
explicit measurement.

How do I use parameterized gates?
---------------------------------

.. code-block:: python

   import tyxonq as tq

   theta = tq.Param("theta")
   circuit = tq.Circuit(1)
   circuit.rx(0, theta)

Compilation
===========

How do I compile a circuit?
---------------------------

.. code-block:: python

   compiled = circuit.compile(
       basis_gates=["h", "rz", "cx"],
       optimize=2,
   )

The typed options are ``platform``, ``output``, ``basis_gates``, ``decompose``,
``route``, ``optimize``, ``simplify``, ``device_rule``, ``target`` and
``options``. There is no ``passes`` argument. A no-argument ``compile()`` is a
chainable no-op.

Where is measurement grouping?
------------------------------

Hamiltonian term grouping is in
``tyxonq.libs.hamiltonian_encoding.hamiltonian_grouping``. Shot count is a
device runtime option, not a compiler pass.

Execution
=========

How do I run on a simulator?
----------------------------

.. code-block:: python

   results = (
       circuit.compile()
       .device(provider="simulator", device="statevector", shots=1024)
       .run()
   )
   print(results[0]["result"])

Use ``shots=0`` only for exact simulator/state access, not hardware sampling.

How do I run on real hardware?
------------------------------

.. code-block:: python

   import getpass
   import tyxonq as tq

   tq.set_token(getpass.getpass("Token: "), provider="tyxonq", device="homebrew_s2")

   results = (
       circuit.compile()
       .device(provider="tyxonq", device="homebrew_s2", shots=1024)
       .run(wait_async_result=True)
   )

Use only canonical provider ids from :doc:`hardware/index`. See
:doc:`hardware/credentials` for token precedence and environment variables.

Why did my hardware job fail validation?
----------------------------------------

Common causes are missing measurements, unsupported gates, stale topology,
disabled qubits or couplers, invalid physical mapping and invalid shot counts.
Check the provider page and the normalized ``error`` field in the result.

Performance
===========

Where are current performance numbers?
--------------------------------------

See :doc:`technical_references/performance_leadership`. Benchmarks are
point-in-time observations with commands and environment details, not CI
thresholds.

Where are the pulse specifications?
-----------------------------------

See :doc:`user_guide/pulse/index`. Vendor pulse rules are documented under the
matching provider in :doc:`hardware/index`.

Resources
=========

- :doc:`getting_started/index`
- :doc:`hardware/index`
- :doc:`user_guide/index`
- :doc:`api/index`
