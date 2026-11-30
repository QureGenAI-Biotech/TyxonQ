============
Compiler API
============

TyxonQ compilation is driven by typed keyword arguments on
:func:`tyxonq.compiler.api.compile` and :meth:`tyxonq.Circuit.compile`.
Hardware-specific lowering lives in ``tyxonq.compiler.platforms``; this page
documents the shared entry points.

.. autofunction:: tyxonq.compiler.api.compile

Typed compilation options
=========================

``compile(circuit, *, platform="tyxonq", output="ir", basis_gates=None,
decompose=True, route=False, optimize=0, simplify=False, device_rule=None,
options=None, compile_engine=None)`` returns a ``CompileResult`` dictionary
with ``circuit``, ``compiled_source`` and ``metadata`` keys.

- ``platform``: target platform, e.g. ``"tyxonq"``, ``"pulse"``,
  ``"lqcloud"``, ``"guodun"``, ``"qiskit"`` (interop alias).
- ``output``: ``"ir"``, ``"qasm2"``, ``"qasm3"``, ``"qiskit"`` or a platform
  dialect such as ``"qcis"``.
- ``basis_gates``: target native gate set.
- ``decompose``: ``True``/``False`` or a ``DecomposeSpec``.
- ``route``: ``True``/``False`` or a ``RoutingSpec``; uses ``device_rule``.
- ``optimize``: integer level from 0 to 3.
- ``simplify``: enable light-cone simplification.
- ``device_rule``: device capabilities, including ``coupling_map``.
- ``options``: platform-specific options.
- ``compile_engine``: deprecated alias for ``platform``.

Examples
========

.. code-block:: python

   from tyxonq import Circuit
   from tyxonq.compiler.api import compile

   circuit = Circuit(3).h(0).cx(0, 1).cx(1, 2)

   # Default: TyxonQ core compilation to IR.
   result = compile(circuit)
   compiled = result["circuit"]
   source = result["compiled_source"]

   # Optimize and target a basis gate set.
   result = compile(
       circuit,
       basis_gates=["h", "rx", "ry", "rz", "cx"],
       optimize=2,
       simplify=True,
   )

   # Route against a device coupling map.
   result = compile(
       circuit,
       platform="lqcloud",
       route=True,
       device_rule={"coupling_map": [[0, 1], [1, 2]]},
   )

   # Qiskit interoperability output.
   result = compile(circuit, platform="qiskit", output="qasm2")

Circuit.compile and chaining
============================

:meth:`tyxonq.Circuit.compile` forwards the same typed keywords and is designed
for chaining:

.. code-block:: python

   result = (
       Circuit(2)
       .h(0)
       .cx(0, 1)
       .compile(optimize=2, simplify=True)
       .device(provider="simulator", device="statevector", shots=1024)
       .run()
   )

With no explicit compilation arguments, ``Circuit.compile()`` is a no-op that
returns ``self``; this keeps existing chains valid.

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
pass or ``compile(passes=...)`` argument:

.. code-block:: python

   from tyxonq.libs.hamiltonian_encoding.hamiltonian_grouping import (
       group_qubit_operator_terms,
   )

   constant, groups = group_qubit_operator_terms(qop, num_qubits)

Bounds, filters and grouping options are described in
:mod:`tyxonq.libs.hamiltonian_encoding.hamiltonian_grouping`.

See also
========

- :doc:`/user_guide/compiler/index` - Compiler user guide
- :doc:`/api/core/index` - Core API
- :doc:`/api/devices/index` - Devices API
