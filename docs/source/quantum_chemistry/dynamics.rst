================
Quantum Dynamics
================

TyxonQ treats quantum dynamics as part of the chemistry stack. Models, circuits,
observables and validation records are defined independently of a hardware
provider, while device selection remains an execution concern.

This supports **Quantum Computing Chemistry (QCC)** studies that go beyond
ground-state energies: time evolution, spectra, correlation functions,
transport, nonadiabatic transitions and experimental pairing.

Execution layers
================

The dynamics package provides several complementary routes:

.. list-table::
   :header-rows: 1
   :widths: 28 72

   * - Route
     - Purpose
   * - Exact numerical
     - Reference evolution and cross-checks for small model systems
   * - Circuit / Trotter
     - Hardware-realistic circuits with typed compilation and counts
   * - Pulse
     - Waveform-level evolution using the pulse IR
   * - Spectral
     - Dynamical structure factors, windows and correlation-to-spectrum tools
   * - Spin and exciton
     - Static structure factors, transport and diffusion observables
   * - Nonadiabatic
     - Ehrenfest and surface-hopping interfaces for molecular dynamics

Public helpers are available from the dynamics package:

.. code-block:: python

   from tyxonq.applications.chem.dynamics import (
       build_trotter_circuit,
       evolve_exact,
       compute_sqw,
       population_trajectory,
   )

Validation ladder
=================

A dynamics study should progress through explicit evidence levels:

1. analytic or exact-diagonalization reference;
2. Trotter, time-step and time-window convergence;
3. finite-shot intervals on a simulator;
4. compile-only preflight for the target provider;
5. reviewed hardware pilots and, only when justified, confirmed batches.

Hardware records use versioned manifests, circuit and record hashes, and
append-only raw records. Reports are rebuilt from counts rather than from
hand-picked summaries.

Representative example families
===============================

- ``examples/quantum_dynamics/qd/q1_exact_vs_trotter.py``
- ``examples/quantum_dynamics/qd/q2_pulse_dynamics.py``
- ``examples/quantum_dynamics/qd/q3_spectroscopy_routes.py``
- ``examples/quantum_dynamics/qd/q5_exciton_transport.py``
- ``examples/quantum_dynamics/qd/q6_nonadiabatic_dynamics.py``
- ``examples/quantum_dynamics/qd/q7_ase_md.py``
- ``examples/quantum_dynamics/qd/q8_solid_mvp_benchmarks.py``
- ``examples/quantum_dynamics/qd/q9_lqcloud_rabi_benchmark.py``
- ``examples/quantum_dynamics/qd/q10_qz03_floquet_dtc.py``

Q9 and Q10 are validation case studies on available QPUs, not provider
dependencies of the dynamics APIs and not quantum-advantage demonstrations.

See also
========

- :doc:`qmmm` for QM/MM and molecular-dynamics integration
- :doc:`/tutorials/advanced/index` for advanced dynamics tutorials
- :doc:`/hardware/execution_workflow` for the shared execution contract
