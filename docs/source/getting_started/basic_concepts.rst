==============
Basic Concepts
==============

This page introduces the TyxonQ objects you use most often: circuits, gates,
measurements, compilation, devices and normalized results.

Circuit IR
==========

A :class:`tyxonq.Circuit` stores qubit count, operations, parameters and
metadata. It is the stable contract between algorithms, compilers and devices.

.. code-block:: python

   import tyxonq as tq

   circuit = tq.Circuit(2)
   circuit.h(0)
   circuit.cx(0, 1)

Use ``circuit.ops`` for the low-level operation sequence and
``circuit.metadata`` for compiler and provider metadata.

Gates
=====

TyxonQ supports single-qubit gates such as ``x``, ``y``, ``z``, ``h``, ``s``,
``t``, ``rx``, ``ry`` and ``rz``, plus two-qubit gates such as ``cx``, ``cy``,
``cz``, ``swap`` and ``iswap``.

.. code-block:: python

   circuit = tq.Circuit(2)
   circuit.h(0).rz(0, 0.25).cx(0, 1)

Measurement
===========

Measurement is explicit. ``measure_z(q)`` adds a computational-basis
measurement on one qubit; ``add_measure(*qubits)`` adds measurement instructions
for several qubits.

.. code-block:: python

   circuit.measure_z(0).measure_z(1)

For a symbolic state instead of samples, call ``state()``:

.. code-block:: python

   bell = tq.Circuit(2).h(0).cx(0, 1)
   psi = bell.state(form="numpy")
   # [0.707..., 0, 0, 0.707...]

Compilation
===========

Compilation is typed. The first layer optimizes the device-independent IR; the
second lowers it to a provider dialect.

.. code-block:: python

   result = circuit.compile(optimize=2, simplify=True)

There is no ``passes`` argument. Hamiltonian grouping lives in
``tyxonq.libs.hamiltonian_encoding.hamiltonian_grouping`` and shots are a device
runtime option.

Devices and results
===================

.. code-block:: python

   results = (
       circuit.compile()
       .device(provider="simulator", device="statevector", shots=1024)
       .run()
   )
   counts = results[0]["result"]
   status = results[0]["uni_status"]

Hardware results are counts first. ``result_meta`` carries provider job ids,
device details, layout information and raw responses. Do not reverse bitstrings
unless that metadata says the platform measurement order differs.

Backends
========

The numerics backend controls array execution for simulators and numerical
kernels:

.. code-block:: python

   from tyxonq.numerics import set_backend

   set_backend("numpy")    # deterministic CPU
   set_backend("pytorch")  # autograd and batching
   set_backend("cupy")     # NVIDIA GPU arrays

See :doc:`../user_guide/numerics/index` for policy and precision boundaries.
