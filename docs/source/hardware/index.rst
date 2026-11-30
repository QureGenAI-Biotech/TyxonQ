================
Quantum Hardware
================

TyxonQ treats real hardware as a first-class target. The same ``Circuit`` object
moves from a local simulator to a vendor dialect, a queued cloud task, and a
counts-first result without changing the algorithm code.

The provider identifiers below are the canonical names registered in
``src/tyxonq/platforms/registry.py``. Use these exact names in
``.device(provider=...)``, ``tq.set_token(..., provider=...)`` and
``tq.api.list_devices(provider=...)``.

Supported providers
===================

.. list-table::
   :header-rows: 1
   :widths: 18 24 34 24

   * - Provider
     - Platform
     - Current scope
     - Status
   * - ``tyxonq``
     - TyxonQ Cloud / Homebrew_S2
     - Native IR and OpenQASM 2 submission, task management, gate and pulse paths
     - Supported; aliases ``default`` and ``native``
   * - ``qcos``
     - China Mobile WuYue quantum cloud
     - Qiskit-based submission through ``wuyue`` SDK
     - Supported integration
   * - ``lqcloud``
     - LQCloud
     - Native gate lowering, topology discovery, task query and cancel
     - Supported gate path
   * - ``guodun``
     - QuantumCTek / QCIS
     - Gate-level QCIS and current-calibration native-gate pulse-QCIS
     - Supported gate and native-pulse paths
   * - ``spinq``
     - SpinQ Cloud / SpinQit
     - Native SpinQit circuit, topology-aware routing and counts
     - Supported; SDK requires an isolated environment
   * - ``spinqlab``
     - SpinQLab Link
     - Constant-pulse feasibility adapter for laboratory NMR experiments
     - Experimental; no live-device claim
   * - ``quafu``
     - BAQIS Quafu
     - OpenQASM 2 submission to the superconducting quantum cloud
     - Supported QASM2 path
   * - ``ibm``
     - IBM interoperability
     - Provider skeleton and conversion surface
     - Skeleton only; no production access claim

RiverONE is a quantum machine-learning integration, not a hardware provider.
See :doc:`../user_guide/qml`.

How to read this section
========================

1. Read :doc:`execution_workflow` for the common compile-submit-query-result model.
2. Read :doc:`credentials` for token and environment-variable handling.
3. Open the single page for your canonical provider. Migration notes are folded
   into the matching provider page; there are no separate migration platforms.

.. toctree::
   :maxdepth: 2
   :caption: Hardware execution

   execution_workflow
   credentials
   tyxonq
   qcos
   lqcloud
   guodun
   spinq
   spinqlab
   quafu
   ibm
