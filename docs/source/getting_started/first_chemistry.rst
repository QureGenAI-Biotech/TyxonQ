=========================================
Your First Quantum Chemistry Calculation
=========================================

TyxonQ uses PySCF molecule objects and provides VQE ansatzes such as UCCSD and
HEA. There is no public ``tyxonq.applications.chem.Molecule`` class.

Create a molecule
=================

.. code-block:: python

   from pyscf import gto
   from tyxonq.applications.chem.molecule import h2

   # h2 is a prepared PySCF-compatible molecule at 0.741 Angstrom.
   # You can also build your own:
   h2_custom = gto.M(
       atom=[["H", [0.0, 0.0, 0.0]], ["H", [0.0, 0.0, 0.741]]],
       basis="sto-3g",
       charge=0,
       spin=0,
   )

Run UCCSD with exact numerical state access
===========================================

.. code-block:: python

   from tyxonq.applications.chem import UCCSD

   uccsd = UCCSD(mol=h2, run_fci=True)
   energy = uccsd.kernel(shots=0)
   print(f"UCCSD energy: {energy:.8f} Hartree")

``shots=0`` is the numerical path. Use positive shots with an explicitly
configured device when you want sampling semantics.

Run a hardware-efficient ansatz
===============================

.. code-block:: python

   from tyxonq.applications.chem import HEA

   hea = HEA(molecule=h2, layers=2)
   hea_energy = hea.kernel(shots=0)
   print(f"HEA energy: {hea_energy:.8f} Hartree")

Other ansatzes
==============

The chemistry package also exposes ``KUPCCGSD`` and ``PUCCD``. For sampled
SQD workflows, see :doc:`../quantum_chemistry/lucj_sqd`.

Device execution
================

Chemistry kernels accept runtime execution options. Use canonical provider ids
and configure credentials before requesting hardware:

.. code-block:: python

   energy_sampled = uccsd.kernel(
       shots=1024,
       provider="tyxonq",
       device="homebrew_s2",
   )

This is an explicit live run. Validate the same circuit numerically first.

Next steps
==========

- :doc:`../quantum_chemistry/index`
- :doc:`../hardware/execution_workflow`
- :doc:`../technical_references/performance_leadership`
