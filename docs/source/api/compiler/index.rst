============
Compiler API
============

TyxonQ compilation is driven by typed keyword arguments on
:func:`tyxonq.compiler.api.compile` and :meth:`tyxonq.Circuit.compile`. Vendor
dialects live in ``tyxonq.platforms``; this page documents the shared entry
points.

.. autofunction:: tyxonq.compiler.api.compile

Typed compilation options
=========================

``compile`` accepts ``platform``, ``output``, ``basis_gates``, ``decompose``,
``route``, ``optimize``, ``simplify``, ``device_rule``, ``target`` and
``options``. It returns a ``CompileResult`` dictionary with ``circuit``,
``compiled_source`` and ``metadata`` keys.

- ``platform``: target platform or provider dialect.
- ``output``: ``"ir"``, ``"qasm2"``, ``"qasm3"``, ``"qiskit"`` or a dialect.
- ``basis_gates``: target native gate set.
- ``decompose``: boolean or a decomposition specification.
- ``route``: boolean or routing specification; uses ``device_rule``.
- ``optimize``: integer optimization level from 0 to 3.
- ``simplify``: light-cone simplification.
- ``device_rule``: device capabilities including ``coupling_map``.
- ``options``: platform-specific options.

The legacy engine keyword remains as a compatibility alias for ``platform`` but
is not used in new examples.

Examples
========

.. code-block:: python

   from tyxonq import Circuit
   from tyxonq.compiler.api import compile

   circuit = Circuit(3).h(0).cx(0, 1).cx(1, 2)

   result = compile(circuit)
   compiled = result["circuit"]
   source = result["compiled_source"]

   result = compile(
       circuit,
       basis_gates=["h", "rx", "ry", "rz", "cx"],
       optimize=2,
       simplify=True,
   )

   result = compile(
       circuit,
       platform="lqcloud",
       route=True,
       device_rule={"coupling_map": [[0, 1], [1, 2]]},
   )

   result = compile(circuit, platform="qiskit", output="qasm2")

Circuit.compile and chaining
============================

:meth:`tyxonq.Circuit.compile` forwards the same typed keywords and is designed
for chaining:

.. code-block:: python

   results = (
       Circuit(2)
       .h(0)
       .cx(0, 1)
       .measure_z(0)
       .measure_z(1)
       .compile(optimize=2, simplify=True)
       .device(provider="simulator", device="statevector", shots=1024)
       .run()
   )

With no explicit compilation arguments, ``Circuit.compile()`` is a no-op that
returns ``self``.

Pulse compilation
=================

.. autofunction:: tyxonq.compiler.api.compile_pulse

Pulse compilation accepts ``platform="pulse"`` through the shared compiler and
returns a ``PulseCompileResult`` with ``pulse_program``,
``compiled_pulse_schedule`` and ``metadata``.

Measurement grouping
====================

Pauli-term grouping is provided by
:mod:`tyxonq.libs.hamiltonian_encoding.hamiltonian_grouping`, not by a compiler
pass or a ``passes`` argument:

.. code-block:: python

   from tyxonq.libs.hamiltonian_encoding.hamiltonian_grouping import (
       group_qubit_operator_terms,
   )

   constant, groups = group_qubit_operator_terms(qop, num_qubits)

Shot count is a runtime device option. See
:doc:`/hardware/execution_workflow`.

See also
========

- :doc:`/user_guide/compiler/index`
- :doc:`/api/core/index`
- :doc:`/api/devices/index`
