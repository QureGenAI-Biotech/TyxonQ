UCC Numerical Methods
=====================

Numerical evaluation is selected per call with ``shots=0``. No runtime object
is involved.

Engines
-------

``statevector``
   Evolves the full ``2^n`` state. Supports full-state, CI and Circuit initial
   states and existing NumPy/PyTorch numeric backend facilities.

``civector``
   Operates in the determinant CI space with cached operator tensors.

``civector-large``
   Uses the non-cached large-system variant of the CI operations.

``pyscf``
   Delegates determinant operations and Hamiltonian contraction to PySCF.

Example
-------

.. code-block:: python

   from tyxonq.applications.chem import UCCSD, molecule

   model = UCCSD(molecule.h2, numeric_engine="statevector")
   energy = model.energy(shots=0)
   energy, gradient = model.energy_and_grad(shots=0)

   model_ci = UCCSD(molecule.h2, numeric_engine="civector")
   ci = model_ci.civector()

Shared implementation
---------------------

The module-level UCC orchestration in ``ucc_base.py`` calls thin numeric functions in
``wavefunction/ucc_numeric.py``. These functions reuse:

- ``statevector_ops.py`` for full-state evolution and analytic gradients;
- ``civector_ops.py`` for cached and non-cached CI operations;
- ``pyscf_civector.py`` for PySCF CI operations;
- ``ci_state_mapping.py`` for determinant-string and state conversion;
- ``hamiltonian_builders.apply_op`` for Hamiltonian application.

The shared ``UCC`` base class supplies chemistry data, excitation operators and
wavefunction/RDM queries. It does not store execution mode or device options.
