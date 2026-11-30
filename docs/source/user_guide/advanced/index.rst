===============
Advanced Topics
===============

This section covers optimization, automatic differentiation and extensibility.

.. toctree::
   :maxdepth: 1

   autograd_support

Automatic differentiation
=========================

.. code-block:: python

   import torch
   import tyxonq as tq

   from tyxonq.numerics import set_backend

   set_backend("pytorch")
   params = torch.randn(4, requires_grad=True)

   def state_fn(values):
       circuit = tq.Circuit(2)
       for i, value in enumerate(values):
           circuit.ry(i % 2, value)
       circuit.cx(0, 1)
       return circuit.state()

   psi = state_fn(params)
   energy = torch.real(torch.vdot(psi, hamiltonian @ psi))
   energy.backward()

Device placement is controlled by PyTorch, not by ``set_backend``. Use
``params.to("cuda")`` when appropriate and keep the Hamiltonian on the same
device.

Compilation strategy
====================

Compile once, reuse the compiled circuit, and evaluate all observables against
one state or count distribution. Use typed ``Circuit.compile`` options; there is
no generic pass list.

Validation workflow
===================

1. Verify analytically with ``state()`` and ``shots=0``.
2. Validate sampled semantics with a simulator and positive shots.
3. Submit one small job to a canonical hardware provider.
4. Check ``uni_status``, counts total and ``result_meta`` before analysis.

See also :doc:`/technical_references/performance_leadership` and
:doc:`/tutorials/advanced/index`.
