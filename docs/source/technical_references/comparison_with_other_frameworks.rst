===========================
Framework Comparison
===========================

This page compares architectural choices, not absolute performance. For
point-in-time measurements, see :doc:`performance_leadership`.

.. list-table::
   :header-rows: 1
   :widths: 24 26 26 24

   * - Area
     - Qiskit
     - PennyLane
     - TyxonQ
   * - Circuit representation
     - User-facing circuit with transpiler internals
     - Tape/transform graph
     - Explicit stable ``Circuit`` IR
   * - Compilation
     - Pass manager and transpiler stages
     - Device transforms and QNode
     - Typed two-layer compile API
   * - Execution result
     - Provider-dependent objects
     - Expectation-first returns
     - Normalized counts-first payloads
   * - Hardware adapters
     - IBM-centered ecosystem with providers
     - Plugin devices
     - Canonical registry with platform dialects
   * - Numerics
     - Aer and backend-specific paths
     - Interface device backends
     - ``ArrayBackend`` plus native SBD paths
   * - Chemistry
     - Qiskit Nature add-on
     - PennyLane QChem
     - Native chemistry application stack
   * - Gradients
     - Parameter-shift utilities
     - Autograd through QNode
     - Autograd and QNG utilities
   * - Pulse
     - Qiskit Pulse on supported backends
     - Limited pulse surface
     - Native pulse IR and TQASM 0.2

Interoperability
================

TyxonQ can emit Qiskit circuits and OpenQASM 2 with
``compile(platform="qiskit", output="qasm2")``. This is a translation boundary,
not a claim that TyxonQ replaces Qiskit's transpiler.

Hardware reality
================

TyxonQ keeps compile options, runtime shots, physical mapping and result metadata
explicit. That is the main difference from frameworks that hide these details
inside a backend object.

Scope
=====

No universal superiority claim is made. Each framework has different goals and
performance profiles; rerun the documented benchmarks for your workload.
