.. _quantum_natural_gradient:

===========================
Quantum Natural Gradient
===========================

The **Quantum Natural Gradient (QNG)** rescales a parameter gradient with the
Fubini-Study metric of the parameterized quantum state. It is an optimizer
utility, not a compiler stage.

Current TyxonQ provides the metric through
:func:`tyxonq.libs.optimizer.qng.qng_metric`. This page describes the current
API and a minimal VQE integration.

Overview
========

Standard gradient descent treats parameter space as Euclidean. Quantum states
instead live on a manifold with geometry described by the Fubini-Study metric.
QNG solves

.. math::

   \theta_{\text{new}} = \theta_{\text{old}} - \eta \, g^{-1}(\theta) \, \nabla E(\theta)

where :math:`g(\theta)` is the metric tensor and :math:`\nabla E(\theta)` is the
usual energy gradient.

The metric tensor is

.. math::

   g_{ij} = \text{Re}\langle\partial_i \psi|\partial_j \psi\rangle
            - \text{Re}\langle\partial_i \psi|\psi\rangle
              \langle\psi|\partial_j \psi\rangle

Current API
===========

.. autofunction:: tyxonq.libs.optimizer.qng.qng_metric

The callable ``f`` must map parameters to a one-dimensional state vector.
It accepts NumPy arrays, PyTorch tensors and other array-like inputs. The
returned metric is a real NumPy array of shape ``(num_params, num_params)``.

Use ``kernel="qng"`` for the projected Fubini-Study metric, or
``kernel="dynamics"`` for the unprojected dynamics metric.

Minimal VQE integration
=======================

The metric helper needs a *state-producing function*, not an already built
circuit. Build the circuit from candidate parameters inside the callable:

.. code-block:: python

    import numpy as np
    import torch
    import tyxonq as tq
    from tyxonq.libs.optimizer.qng import qng_metric

    tq.set_backend("pytorch")

    def build_ansatz(params):
        circuit = tq.Circuit(2)
        for i, theta in enumerate(params):
            circuit.ry(i % 2, theta=theta)
        circuit.cx(0, 1)
        return circuit

    def state_fn(values):
        return build_ansatz(values).state()

    params = torch.randn(4, requires_grad=True)
    optimizer = torch.optim.Adam([params], lr=0.05)

    for step in range(50):
        circuit = build_ansatz(params)
        psi = circuit.state()
        energy = torch.real(torch.conj(psi).T @ hamiltonian @ psi)
        energy.backward()

        grad = params.grad.clone()
        metric_np = qng_metric(state_fn, params.detach().cpu().numpy())
        metric = torch.as_tensor(
            metric_np, dtype=grad.dtype, device=grad.device
        )

        metric += 1e-6 * torch.eye(metric.shape[0], device=metric.device)
        natural_grad = torch.linalg.solve(metric, grad)

        optimizer.zero_grad()
        with torch.no_grad():
            params -= 0.05 * natural_grad

QNG does not replace energy-gradient computation. It rescales the existing
gradient with the geometry of the state manifold.

Regularization
==============

The metric can become ill-conditioned near singular points. Add a small ridge
before solving:

.. code-block:: python

    metric = metric + 1e-6 * torch.eye(metric.shape[0], device=metric.device)
    natural_grad = torch.linalg.solve(metric, grad)

If the solve still fails, investigate parameter symmetry, redundant ansatz
layers, or use a pseudoinverse deliberately:

.. code-block:: python

    natural_grad = torch.linalg.lstsq(metric, grad).solution

Block-diagonal approximation
============================

The current helper computes the full metric. For parameter blocks that can be
treated independently, call it on each block's state function:

.. code-block:: python

    def block_state_fn(values, block_id):
        full = params.detach().cpu().numpy().copy()
        start = block_id * block_size
        full[start:start + block_size] = values
        return build_ansatz(full).state()

    block_metric_np = qng_metric(
        lambda values: block_state_fn(values, block_id),
        params.detach().cpu().numpy()[start:start + block_size],
    )

This is an approximation and should be validated against the full metric on
small cases.

Scope and reproducibility
=========================

- QNG lives in ``tyxonq.libs.optimizer``; it is not a compiler-stage API.
- ``qng_metric`` computes a numerical Jacobian. Cost grows with parameter count
  and state dimension.
- It depends only on NumPy, but accepts PyTorch tensors through array conversion.
- Convergence claims are workload-specific; see
  :doc:`/technical_references/performance_leadership` for current measured results.

See Also
========

* :ref:`autograd_support` - Automatic differentiation basics
* :doc:`/quantum_chemistry/algorithms/index` - Chemistry algorithms
* :doc:`/technical_references/performance_leadership` - Current performance snapshot
