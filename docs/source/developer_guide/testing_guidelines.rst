===================
Testing Guidelines
===================

Tests should verify correctness, API contracts and provider boundaries. Keep
performance measurements in scripts under ``examples/benchmarks/``.

Unit tests
==========

.. code-block:: python

   import tyxonq as tq

   def test_bell_counts():
       circuit = tq.Circuit(2)
       circuit.h(0).cx(0, 1).measure_z(0).measure_z(1)

       results = (
           circuit.compile()
           .device(provider="simulator", device="statevector", shots=1000)
           .run()
       )
       counts = results[0]["result"]
       assert sum(counts.values()) == 1000
       assert "00" in counts and "11" in counts

Avoid timing assertions in unit tests.

Provider tests
==============

- Use fake SDKs by default.
- Gate live tests behind an explicit environment opt-in.
- Never commit tokens, private keys or real task IDs.
- Verify that cancel and query operate only on existing task handles.
- Check both normalized result fields and raw metadata.

Numerical tests
===============

Use independent CPU FP64 goldens for numerical kernels. Do not relax tolerances
to hide algorithmic errors. For SBD, validate H@c, S², residual, energy and RDMs
separately.

Compilation tests
=================

Test the typed ``Circuit.compile`` options directly:

.. code-block:: python

   compiled = circuit.compile(basis_gates=["rz", "cx"], optimize=2)
   assert compiled is not None

Do not test removed pass-list or external optimization-level APIs.

Documentation tests
===================

Code examples must import only current public APIs. Canonical provider ids come
from ``src/tyxonq/platforms/registry.py``.
