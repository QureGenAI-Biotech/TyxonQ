=================
Advanced Tutorials
=================

These tutorials assume familiarity with the chain API and typed compilation.

.. toctree::
   :maxdepth: 1

   quantum_natural_gradient
   pulse_three_level
   pulse_zz_crosstalk
   pulse_hybrid_mode_integration
   qmmm_md_integration

Quantum natural gradient
========================

.. code-block:: python

   import numpy as np
   from tyxonq.libs.optimizer.qng import qng_metric

   def state_fn(values):
       return build_ansatz(values).state()

   metric = qng_metric(state_fn, params.detach().cpu().numpy())
   metric += 1e-6 * np.eye(metric.shape[0])

The helper accepts a state-producing callable; it is not a compiler stage.

Three-level simulation
======================

Three-level pulse simulation models leakage into the \(|2\rangle\) state of a
superconducting qubit. It is a local physical model, not a hardware guarantee.

Hybrid pulse mode
=================

Hybrid mode keeps gate and pulse operations in one circuit. Use it when tuning a
subset of gates at pulse level while leaving the rest symbolic.

QM/MM integration
=================

The QM/MM tutorial connects quantum dynamics with molecular mechanics. Keep
quantum and classical integration details separate from hardware provider
configuration.
