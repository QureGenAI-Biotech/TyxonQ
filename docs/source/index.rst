====================================================
TyxonQ: Quantum Computing Chemistry on Real Hardware
====================================================

**TyxonQ** is an industrial-ready framework for **Quantum Computing Chemistry
(QCC)** and **Quantum AIDD** on real quantum hardware. It provides one chain
API from circuit construction to counts, a typed two-layer compiler, canonical
provider drivers, and counts-first postprocessing.

The framework is built around two coupled goals: realistic molecular
electronic structure on current devices, and chemistry data workflows that can
feed AI-driven drug discovery. The same circuit and Hamiltonian contracts are
used for exact numerical validation, sampled simulation and real hardware.

The design goal is not only to simulate circuits. It is to keep the same
algorithm code valid while moving from a local statevector to a vendor dialect,
a queued hardware task and a normalized result.

Why TyxonQ
==========

**Quantum Computing Chemistry (QCC)**
   Molecular Hamiltonians, UCCSD/HEA/KUPCCGSD/PUCCD ansatzes, LUCJ
   initialization, SQD selected-CI, and counts-first energy evaluation live in
   one application stack.

**Quantum AIDD**
   Quantum chemistry energies, RDMs, occupancies and sampled observables are
   produced with explicit provenance so they can be used as microscopic data
   for AI-driven drug discovery workflows.

**Hardware is a first-class target**
   Provider ids, dialects, credentials, topology, shots and task state are
   explicit. Drivers own submission, query and normalization; the compiler core
   stays device-independent.

**One execution chain**
   Build a circuit, bind a device, run, and postprocess without rewriting the
   algorithm for each platform.

.. code-block:: text

   Circuit IR -> typed compile -> device execution -> task query -> counts -> postprocessing

**Two-layer compiler**
   Device-independent decomposition and optimization are separated from the
   vendor dialect. ``Circuit.compile`` uses typed options such as ``platform``,
   ``output``, ``basis_gates``, ``route``, ``optimize`` and ``device_rule``.

**QMMM and quantum dynamics**
   TyxonQ plugs correlated electronic solvers into molecular-dynamics engines
   through QM/MM scanners, and provides a validated ladder for Trotter, pulse,
   spectral and nonadiabatic quantum dynamics.

A single workflow
=================

.. code-block:: python

   import tyxonq as tq

   circuit = tq.Circuit(2)
   circuit.h(0).cx(0, 1).measure_z(0).measure_z(1)

   # Local verification
   local = circuit.compile().device(device="statevector").run(shots=1024)
   print(local[0]["result"])

   # Real hardware with the same circuit
   live = (
       circuit.compile()
       .device(provider="tyxonq", device="homebrew_s2", shots=1024)
       .run(wait_async_result=True)
   )
   print(live[0]["uni_status"], live[0]["result"])

Hardware coverage
=================

Provider ids below are canonical. See :doc:`hardware/index` for capabilities,
credentials, dialects and status.

.. list-table::
   :header-rows: 1
   :widths: 20 40 40

   * - Provider
     - Target
     - Primary path
   * - ``tyxonq``
     - TyxonQ Cloud / Homebrew_S2
     - Native IR and OpenQASM 2
   * - ``qcos``
     - WuYue quantum cloud
     - Qiskit through WuYueSDK
   * - ``lqcloud``
     - LQCloud
     - Native gate lowering and topology
   * - ``guodun``
     - QCIS hardware
     - Gate-level QCIS and native pulses
   * - ``spinq``
     - SpinQ Cloud
     - Native SpinQit circuit
   * - ``spinqlab``
     - SpinQLab Link
     - Constant-pulse feasibility adapter
   * - ``quafu``
     - BAQIS Quafu
     - OpenQASM 2
   * - ``ibm``
     - IBM interoperability
     - Skeleton only

Documentation map
=================

.. toctree::
   :maxdepth: 2
   :caption: Get started

   getting_started/index

.. toctree::
   :maxdepth: 2
   :caption: Quantum hardware

   hardware/index

.. toctree::
   :maxdepth: 2
   :caption: Quantum computing chemistry

   quantum_chemistry/index

.. toctree::
   :maxdepth: 2
   :caption: User guide

   user_guide/index

.. toctree::
   :maxdepth: 2
   :caption: Tutorials

   tutorials/index

.. toctree::
   :maxdepth: 2
   :caption: API reference

   api/index

.. toctree::
   :maxdepth: 2
   :caption: Technical references

   technical_references/index

.. toctree::
   :maxdepth: 2
   :caption: Developer guide

   developer_guide/index

.. toctree::
   :maxdepth: 1
   :hidden:

   libraries/index
   examples/index
   faq
   glossary
   changelog
   bibliography

Community and support
=====================

- `GitHub repository <https://github.com/QureGenAI-Biotech/TyxonQ>`_
- `Issue tracker <https://github.com/QureGenAI-Biotech/TyxonQ/issues>`_
- `PyPI package <https://pypi.org/project/tyxonq>`_
- :doc:`developer_guide/contributing`

TyxonQ is released under the Apache License 2.0.

Indices and tables
==================

* :ref:`genindex`
* :ref:`modindex`
* :ref:`search`
