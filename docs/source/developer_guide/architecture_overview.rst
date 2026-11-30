====================
Architecture Overview
====================

TyxonQ implements the workflow **problem -> Hamiltonian -> circuit -> compile ->
execute -> postprocess**. The architecture keeps the circuit IR stable, separates
device-independent compilation from vendor dialects, and normalizes execution
results as counts.

.. contents:: Table of Contents
   :local:
   :depth: 2

Source layout
=============

.. code-block:: text

   src/tyxonq/
     core/            Circuit IR, Hamiltonian, waveforms and types
     compiler/        gate compiler, pulse compiler and compile API
     platforms/       canonical provider registry and vendor dialects
     devices/         simulator and hardware drivers
     numerics/        ArrayBackend, accelerator helpers and native SBD
     postprocessing/  counts analysis, mitigation and shadows
     applications/    chemistry, dynamics, spin and QML workflows
     libs/            reusable circuits, encodings, optimizers and kernels

Vendor-specific code belongs under ``platforms/<vendor>/``. Device-independent
compiler stages must not import a vendor SDK.

Stable IR
=========

The circuit IR is intentionally small: qubit count, operations, parameters and
metadata. Metadata carries compile results such as layout, measurement mapping,
pulse libraries and provider-specific execution information.

.. code-block:: python

   import tyxonq as tq

   circuit = tq.Circuit(2)
   circuit.h(0).cx(0, 1).measure_z(0).measure_z(1)

Do not rely on automatic measurement insertion for hardware jobs. Add
measurements explicitly.

Two-layer compiler
==================

``Circuit.compile`` accepts typed options:

.. code-block:: text

   platform, output, basis_gates, decompose, route, optimize, simplify,
   device_rule, target, options

The legacy engine keyword is a compatibility alias for ``platform``. A
no-argument ``compile()`` is a chainable no-op. There is no ``passes`` argument
and no external optimization-level argument.

The first layer optimizes the device-independent IR. The second lowers it to a
provider dialect such as Qiskit, QASM2, QCIS or a native SpinQ/LQCloud format.
Core measurement grouping lives in Hamiltonian encoding utilities; shot count
is a runtime device option.

Canonical device runtime
========================

Provider names come from ``src/tyxonq/platforms/registry.py``: ``tyxonq``,
``qcos``, ``lqcloud``, ``guodun``, ``spinq``, ``spinqlab``, ``quafu`` and
``ibm``. A manifest describes dialect, driver, topology and capabilities.

.. code-block:: python

   results = (
       circuit.compile()
       .device(provider="tyxonq", device="homebrew_s2", shots=1024)
       .run(wait_async_result=True)
   )

Drivers own login, one-shot submission, query and cancellation. They do not
automatically resubmit failed tasks or invent a physical layout.

Counts-first results
====================

A normalized result contains ``result`` counts, ``uni_status``, ``error``,
``result_meta`` and ``postprocessing``. Postprocessing reads counts and does not
pretend that hardware returned a state vector.

Numerics boundaries
===================

``ArrayBackend`` covers NumPy, PyTorch, CuPy and MLX. Simulator engines and
general kernels use it. PySCF/SciPy boundaries, compiler dialects and vendor SDK
work may use direct libraries. SQD uses native CUDA or Metal SBD, then PyTorch
CPU, with independent CPU FP64 golden checks.

Pulse and waveform IR
=====================

Pulse compilation converts gates to pulse operations, inlines calibration
definitions and schedules pulses. ``inline_pulses=False`` keeps waveform objects
and autograd support; ``inline_pulses=True`` produces a self-contained form for
serialization and cloud submission. Vendor pulse rules stay in platform adapters.

See also
========

- :doc:`../hardware/execution_workflow`
- :doc:`../hardware/index`
- :doc:`../user_guide/compiler/index`
- :doc:`../technical_references/whitepaper`
