================
Applications API
================

This page documents the current quantum-chemistry application entry points.
TyxonQ algorithms accept PySCF ``Mole``/``RHF`` objects or builder functions
from :mod:`tyxonq.applications.chem.molecule`; there is no public ``Molecule``
class in the current API.

Chemistry algorithms
====================

UCCSD
-----

.. autoclass:: tyxonq.applications.chem.UCCSD
   :members: kernel, energy, energy_and_grad
   :show-inheritance:

.. code-block:: python

   from tyxonq.applications.chem import UCCSD
   from tyxonq.applications.chem.molecule import h2o

   mol = h2o()
   uccsd = UCCSD(mol, init_method="mp2")
   energy = uccsd.kernel(shots=0)

HEA
---

.. autoclass:: tyxonq.applications.chem.HEA
   :members: kernel, energy, energy_and_grad, get_circuit
   :show-inheritance:

.. code-block:: python

   from tyxonq.applications.chem import HEA
   from tyxonq.applications.chem.molecule import water

   mol = water()
   hea = HEA(molecule=mol, layers=3, mapping="parity")
   energy = hea.kernel(shots=0)

KUPCCGSD
--------

.. autoclass:: tyxonq.applications.chem.KUPCCGSD
   :members: kernel
   :show-inheritance:

.. code-block:: python

   from tyxonq.applications.chem import KUPCCGSD
   from tyxonq.applications.chem.molecule import h2o

   model = KUPCCGSD(h2o(), k=2, init_method="mp2")
   energy = model.kernel(shots=0)

PUCCD
-----

.. autoclass:: tyxonq.applications.chem.PUCCD
   :members: kernel, make_rdm1, make_rdm2
   :show-inheritance:

.. code-block:: python

   from tyxonq.applications.chem import PUCCD
   from tyxonq.applications.chem.molecule import h2o

   model = PUCCD(h2o(), init_method="mp2")
   energy = model.kernel(shots=0)

LUCJ
----

.. autoclass:: tyxonq.applications.chem.LUCJ
   :members: get_circuit
   :show-inheritance:

Molecule builders
=================

.. automodule:: tyxonq.applications.chem.molecule
   :members: h_chain, h_ring, h_square, h_cube, water, nh3, bh3, benzene, h2o, lih
   :undoc-members:

.. code-block:: python

   from tyxonq.applications.chem.molecule import h_chain, water

   h4 = h_chain(n_h=4, bond_distance=0.8)
   h2o_custom = water(bond_length=0.96, bond_angle=104.5, basis="6-31g")

Common workflows
================

Please refer to ``examples/chemistry/`` and the quantum chemistry user guide
for complete VQE, active-space, dynamics and sampling workflows.

See also
========

- :doc:`/quantum_chemistry/index` - Quantum Chemistry User Guide
- :doc:`/quantum_chemistry/algorithms/index` - Algorithm Details
- :doc:`/examples/chemistry_examples` - Chemistry Examples
