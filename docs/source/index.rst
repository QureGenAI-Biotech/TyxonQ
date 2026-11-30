============================================
TyxonQ: Hardware-Realistic Quantum Computing
============================================

**TyxonQ** is an industrial-ready quantum computing framework for building,
compiling and executing quantum programs against real devices. It provides one
chain API from circuit construction to counts, a typed two-layer compiler,
canonical provider drivers, and counts-first postprocessing.

The design goal is not only to simulate circuits. It is to keep the same
algorithm code valid while moving from a local statevector to a vendor dialect,
a queued hardware task and a normalized result.

Why TyxonQ
==========

**One execution chain**
   Build a circuit, bind a device, run, and postprocess without rewriting the
   algorithm for each platform.

.. code-block:: text

   Circuit IR -> typed compile -> device execution -> task query -> counts -> postprocessing

**Two-layer compiler**
   Device-independent decomposition and optimization are separated from the
   vendor dialect. ``Circuit.compile`` now takes typed options such as
   ``platform``, ``output``, ``basis_gates``, ``route``, ``optimize`` and
   ``device_rule``.

**Canonical device runtime**
   Provider names come from one registry. Drivers own submission, query,
   cancellation and result normalization; the compiler core stays
   device-independent.

**Counts-first postprocessing**
   Hardware results are sampled counts with status and metadata. Readout
   correction, expectation values and other analyses operate on those counts
   rather than on invented state vectors.

**Hardware-aware numerics**
   ArrayBackend, native SBD, SQD GPU backends, pulse IR and reproducible
   dynamics connect numerical workloads to realistic execution constraints.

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

   quantum_chemistry/index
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
