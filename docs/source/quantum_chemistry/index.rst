==================
Quantum Chemistry
==================

This chapter is the first-level home for **Quantum Computing Chemistry (QCC)**
in TyxonQ. It covers molecular electronic structure, **Quantum AIDD**, QM/MM
coupling to molecular dynamics, and validated quantum dynamics workflows.
Hardware execution is treated as part of the chemistry stack, not as an
afterthought.

What this chapter covers
========================

**Quantum Computing Chemistry (QCC)**
   Build molecular Hamiltonians, prepare correlated ansatzes, evaluate energies
   and RDMs, and move the same problem from exact numerics to sampled hardware.

**Quantum AIDD**
   Produce quantum-derived microscopic data with explicit circuits, shots,
   backends and metadata for AI-driven drug discovery pipelines.

**QM/MM and molecular dynamics**
   Use TyxonQ electronic solvers as the QM region inside ASE, OpenMM, i-PI,
   LAMMPS and MDI workflows, with electrostatic embedding and analytic forces.

**Quantum dynamics**
   Validate Trotter, pulse, spectral and nonadiabatic dynamics against exact
   references before finite-shot or hardware pilots.

Quick start: molecular energy
=============================

.. code-block:: python

   import tyxonq as tq
   from tyxonq.applications.chem import UCCSD, HEA
   from tyxonq.applications.chem.molecule import h2

   uccsd = UCCSD(mol=h2, run_fci=True)
   energy = uccsd.kernel(shots=0)

   hea = HEA(molecule=h2, layers=2)
   hea_energy = hea.kernel(shots=0)

   print(f"UCCSD: {energy:.8f} Ha")
   print(f"HEA:   {hea_energy:.8f} Ha")

``shots=0`` is the deterministic numeric path. Positive shots use device
sampling and preserve counts metadata.

From chemistry to hardware
==========================

The chemistry algorithms accept runtime execution options. Use canonical
provider ids and explicit credentials when moving to a real device:

.. code-block:: python

   uccsd.kernel(
       shots=2048,
       provider="tyxonq",
       device="homebrew_s2",
   )

See :doc:`/hardware/index` for provider status and
:doc:`/hardware/execution_workflow` for the shared submit/query/result model.

Chapter map
===========

.. toctree::
   :maxdepth: 2

   fundamentals/index
   algorithms/index
   molecule/index
   runtimes/index
   aidd/index
   qmmm
   dynamics
   lucj_sqd

Related resources
=================

- :doc:`/api/applications/index` - applications API
- :doc:`/examples/chemistry_examples` - chemistry examples
- :doc:`/tutorials/advanced/qmmm_md_integration` - full QM/MM tutorial
- :doc:`/technical_references/performance_leadership` - current measurements
