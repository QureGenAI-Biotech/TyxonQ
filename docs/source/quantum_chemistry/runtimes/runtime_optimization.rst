VQE Execution Performance
=========================

VQE execution is function-based: concrete HEA/UCC algorithms select direct
numerics with ``shots=0`` or circuit measurement with positive shots.

Caching
-------

- UCC CI operator tensors and PySCF excitation operations use the existing
  content-keyed caches in ``wavefunction/``.
- CI/full-state conversion is shared by ``ci_state_mapping.py``.
- The optimizer caches only the latest identical parameter point during one
  ``kernel()`` call, avoiding duplicate energy and gradient evaluations.
- Execution configuration is local to a call; it is not stored on the ``UCC``
  base class or in a runtime object.

Measurement
-----------

Positive-shot execution groups compatible Pauli terms, appends X/Y basis
rotations, and explicitly calls ``Circuit.run(provider, device, shots)``.
Energy aggregation preserves group order, identity/core contributions and
little-endian bit-string semantics.

Gradients
---------

HEA uses backend differentiation numerically and the ±π/2 parameter-shift rule
on circuits. UCC-family circuit gradients retain their established shifted
energy formulas. The shared helpers batch parameter variants and measurement
groups into one execution list to avoid repeated circuit submissions.

PySCF integration
-----------------

``as_pyscf_solver()`` defaults to deterministic numerical optimization. Circuit
execution is selected with ``device_opts={"shots": 4096, "provider":
"simulator", "device": "statevector"}``. The adapter keeps its execution
configuration for introspection without storing it on the algorithm base class.

Validation
----------

Numerical/circuit cross-checks, gradients, RDMs, scanners and solver adapters
are covered by ``tests/applications/chem`` and its ``validation/`` subtree. Real
hardware submissions remain opt-in under ``tests/platform/``.
