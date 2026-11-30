VQE Execution Architecture
==========================

.. code-block:: text

   HEA / UCCSD / ROUCCSD / KUPCCGSD / PUCCD
                       |
                 shots validation
                  /           \
             shots=0         shots>0
               |                 |
       wavefunction + libs   grouped Pauli circuits
       direct numerics        Circuit.run + counts

``UCC`` is a shared physical-model base class, not an execution runtime. Public
methods on concrete algorithms are thin adapters over stateless functions.
Hardware providers require positive shots, preventing accidental conversion of
analytic requests into hardware submissions.
