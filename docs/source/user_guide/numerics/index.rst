================
Numerics Backend
================

TyxonQ provides an ``ArrayBackend`` interface for numerical work in simulators,
general kernels and new numerical code. It does not force every SciPy, PySCF or
vendor-SDK boundary through the same abstraction.

Choose a backend by workload, precision and reproducibility needs:

.. list-table::
   :header-rows: 1
   :widths: 24 34 42

   * - Backend
     - Best for
     - Constraint
   * - ``numpy``
     - Validation, small circuits, deterministic results
     - CPU only
   * - ``pytorch``
     - Autograd, parameterized circuits, batching
     - Use explicit device setup outside ``set_backend``
   * - ``cupy``
     - NVIDIA GPU array workloads
     - Requires CUDA and CuPy
   * - ``metal``
     - Native MLX/Metal kernels on Apple Silicon
     - Precision and single-device limits apply

.. code-block:: python

   from tyxonq.numerics import get_backend, set_backend

   set_backend("numpy")
   backend = get_backend()
   psi = backend.zeros(4, dtype=backend.complex128)

``set_backend`` selects a backend name or instance. Device placement belongs to
the backend's own API; do not pass a ``device=`` keyword to ``set_backend``.

Automatic device resolution
===========================

``tyxonq.numerics.accelerator`` resolves local CUDA, Metal and MPS accelerators
and provides synchronization and memory helpers. General automatic array
selection follows CuPy CUDA, then MLX Metal, then PyTorch CPU.

SQD is different: its automatic path follows CUDA SBD, then Metal SBD, then
PyTorch CPU. It does not use PyTorch MPS automatically and does not treat a
native numerical failure as a reason to switch backend.

Policy
======

Simulator engines, general tensor kernels and new numerical kernels must use
``ArrayBackend``. Direct NumPy/SciPy use is allowed in compiler dialects, PySCF
interfaces, dynamics integrators, serialization and scalar postprocessing.

The former ``vectorize_or_fallback``, ``VectorizationPolicy`` and
``vectorization_checks`` APIs were removed. See :doc:`backend_policy` for the
full audit result and :doc:`../../technical_references/numerics_acceleration_audit`
for evidence.

.. toctree::
   :maxdepth: 1

   backend_policy
