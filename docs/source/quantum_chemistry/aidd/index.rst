============
Quantum AIDD
============

**Quantum AIDD** is the application layer that turns Quantum Computing
Chemistry (QCC) calculations into reproducible microscopic data for AI-driven
drug discovery. TyxonQ keeps the circuit, shot count, backend and result
metadata attached to every quantity produced for downstream models.

Scope
=====

Quantum AIDD in TyxonQ covers:

- molecular electronic energies and correlation energies;
- RDMs, occupancies and sampled observables;
- Hamiltonian and active-space construction workflows;
- chemistry data generation for quantum machine-learning models;
- QMMM and dynamics-derived descriptors for atomistic environments.

A minimal chemistry data source
===============================

.. code-block:: python

   from tyxonq.applications.chem import UCCSD
   from tyxonq.applications.chem.molecule import h2

   uccsd = UCCSD(mol=h2, run_fci=True)
   exact_energy = uccsd.kernel(shots=0)

   sampled_energy = uccsd.kernel(
       shots=2048,
       provider="tyxonq",
       device="homebrew_s2",
   )

Store the numeric result, sampled result and execution metadata together.
Downstream AI models must not treat hardware samples as exact state vectors.

Drug-discovery integrations
===========================

- ``examples/ml_drug_design/gqe_smiles/`` connects quantum kernels and SMILES
  representations.
- ``examples/qml/riverone_qml.py`` loads a trained RiverONE VQC and emits X, Y
  and Z basis QASM2 for simulator or TyxonQ hardware execution.
- :doc:`../qmmm` provides QM/MM-derived quantities in molecular environments.
- :doc:`../dynamics` provides time-dependent descriptors and spectra.

Boundaries
==========

Quantum AIDD does not claim automatic clinical or pharmaceutical validation.
It provides reproducible quantum-derived features and energies with explicit
provenance; application-level validation remains the responsibility of the
downstream workflow.

See also
========

- :doc:`../index` - Quantum chemistry chapter overview
- :doc:`../lucj_sqd` - LUCJ + SQD sampled chemistry
- :doc:`/user_guide/qml` - RiverONE QML integration
