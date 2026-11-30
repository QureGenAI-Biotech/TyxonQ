=============================
QM/MM and Molecular Dynamics
=============================

TyxonQ can act as a quantum-chemistry force provider inside molecular dynamics.
The QM region is solved by a correlated electronic solver such as UCCSD, HEA or
SQD, while nuclear gradients are reused from PySCF's analytic gradient
machinery. MM back-reaction forces are added for electrostatic embedding.

This capability makes **Quantum Computing Chemistry (QCC)** usable in
atomistic simulation rather than only in single-point energy calculations.

The scanner interface
=====================

The main entry point is :func:`tyxonq.applications.chem.interfaces.qc_scanner`.
It returns a callable that maps coordinates in Bohr to an energy in Hartree and
a gradient in Hartree/Bohr:

.. code-block:: python

   from tyxonq.applications.chem.interfaces import qc_scanner

   scan = qc_scanner(
       "O 0 0 0; H 0 -0.757 0.587; H 0 0.757 0.587",
       basis="sto-3g",
       active_space=(4, 4),
       method="uccsd",
   )
   energy, gradient = scan(coords_bohr)

Supported solver names include ``"uccsd"``, ``"rouccsd"`` for open-shell cases,
``"hea"`` and ``"sqd"``. Use ``subspace="frozen"`` for smooth MD energy
surfaces; a stochastic subspace is not suitable for analytic gradients.

Electrostatic embedding
=======================

MM point charges can be injected into the QM Hamiltonian and updated inside an
MD loop:

.. code-block:: python

   scan = qc_scanner(
       spec,
       basis="sto-3g",
       active_space=(4, 4),
       method="uccsd",
       mm_charges=(mm_coords_bohr, mm_charges_e),
   )
   energy, qm_gradient = scan(coords_bohr)
   mm_gradient = scan.mm_gradient()
   scan.set_mm_charges(new_mm_coords)

Periodic systems use PySCF Ewald embedding through ``mm_lattice`` plus
``rcut_ewald`` and ``rcut_hcore``. Geometry validity is enforced at
construction and after each environment update.

MD engine adapters
==================

The same scanner is exposed through thin adapters:

.. list-table::
   :header-rows: 1
   :widths: 20 80

   * - Engine
     - Adapter
   * - ASE
     - ``TyxonQCalculator`` with region partitioning and QM/MM forces
   * - i-PI
     - ``TyxonQDriver`` for LAMMPS + i-PI + TyxonQ three-process runs
   * - OpenMM
     - Mixed systems and native electrostatic embedding
   * - MDI
     - ``TyxonQMdiEngine`` with the lattice embedding channel

Hardware path
=============

HEA can forward runtime options to the device layer, so the same QM/MM workflow
can run on a simulator or a canonical hardware provider:

.. code-block:: python

   scan = qc_scanner(
       spec,
       basis="sto-3g",
       active_space=(4, 4),
       method="hea",
       solver_kwargs={
           "runtime": "device",
           "provider": "tyxonq",
           "device": "homebrew_s2",
           "shots": 2048,
       },
   )

Set provider credentials before a live run. Gate and sampled paths must be
validated with exact numerics first.

Limits
======

- MM back-reaction forces reuse upstream analytic expressions without
  post-HF orbital-response terms.
- Strict NVE energy-conservation diagnostics are not valid on embedded paths.
- SQD subspace changes make the energy surface non-smooth and are not suitable
  for standard MD gradients.
- Hardware results are counts first; MD forces require a validated solver path.

See :doc:`/tutorials/advanced/qmmm_md_integration` for the full adapter map and
``examples/qmmm/`` for runnable workflows.
