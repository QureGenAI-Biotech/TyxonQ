VQE Execution Control
=====================

HEA and the concrete UCC-family algorithms expose execution directly through
``shots``, ``provider`` and ``device``. There is no VQE runtime layer and no
``runtime=`` constructor or method argument.

Execution contract
------------------

``shots=0`` (default)
   Direct, deterministic numerical evaluation. No ``Circuit.run()`` call is made.

``shots>0``
   Gate-level circuit execution with grouped Pauli measurements and counts.

``provider`` and ``device``
   Default to ``simulator`` and ``statevector`` on the circuit path. ``None``
   provider is normalized to ``simulator``; it never selects numerical mode.

Basic usage
-----------

.. code-block:: python

   from tyxonq.applications.chem import UCCSD, molecule

   uccsd = UCCSD(molecule.h2)
   energy = uccsd.energy()                 # direct numeric, shots=0
   energy, grad = uccsd.energy_and_grad()  # analytic numeric gradient

   sampled = uccsd.energy(
       shots=4096, provider="simulator", device="statevector"
   )
   optimized = uccsd.kernel(shots=0)

The same control applies to HEA, ROUCCSD, KUPCCGSD and PUCCD. UCC numerical
engines are selected with ``numeric_engine="statevector"``, ``"civector"``,
``"civector-large"`` or ``"pyscf"`` on the ``shots=0`` path.

Safety and ambiguity rules
--------------------------

- Hardware providers require positive shots for circuit execution. Hardware plus
  ``shots=0`` emits ``UserWarning``, ignores provider/device and uses the VQE
  algorithm-level numeric engine without calling ``Circuit.run`` or submitting a job.
- ``noise``, readout correction, asynchronous waiting and other circuit-only
  options are rejected with ``shots=0`` instead of being silently ignored.
- ``numeric_engine`` is valid only with ``shots=0``.
- Negative, Boolean and non-integer shots are rejected.
- ``kernel()`` defaults to ``shots=0`` for simulator/local execution and 2048
  for an explicitly selected hardware provider.
- The removed ``runtime=`` argument raises ``TypeError`` with migration help.

Implementation boundary
-----------------------

``UCC`` remains the shared chemistry/model base class. Public execution methods
live on concrete algorithms and delegate to stateless private functions.
Numerical mathematics is implemented by ``wavefunction/`` and ``libs/``;
grouped measurement uses ``Circuit.run(provider=..., device=..., shots=...)``.

Advanced topics
---------------

.. toctree::
   :maxdepth: 2

   architecture
   runtime_optimization
   numerical_methods

Related resources
-----------------

- :doc:`../algorithms/index`
- :doc:`../fundamentals/index`
- :doc:`/user_guide/devices/index`
