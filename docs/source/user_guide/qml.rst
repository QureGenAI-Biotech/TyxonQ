==============================
Quantum Machine Learning Guide
==============================

RiverONE is a quantum machine-learning integration, not a hardware provider.
The current adapter reads one trained ``TQVQC`` from a RiverONE checkpoint,
converts amplitude input into circuits, and emits OpenQASM 2 for X, Y and Z
measurement bases. The resulting circuits can run locally or through the
canonical ``tyxonq`` provider.

Scope
=====

The adapter covers the quantum part of RiverONE's ``paramgen/vqc_models.py``:

1. load RX, RY and RZ parameters for one VQC from a checkpoint;
2. pad and normalize the input amplitude vector;
3. reproduce amplitude encoding and RiverONE's data re-upload semantics;
4. append variational layers and ring CNOT entanglement;
5. generate X, Y and Z measurement circuits;
6. lower them to OpenQASM 2;
7. run them on a simulator or submit them as one batch to TyxonQ Cloud.

It does not include RiverONE's classical ``WeightEncoder``, ``BlockHyper``,
full ``VQCWeightGenerator``, training or distillation pipeline. It is therefore
a quantum VQC execution adapter, not full RiverONE inference.

Public API
==========

.. code-block:: python

   from tyxonq.applications.qml import (
       RiverONEVQCSpec,
       load_riverone_vqc,
       riverone_to_qasm2,
   )

Checkpoint format
=================

``load_riverone_vqc()`` reads a PyTorch checkpoint on CPU. The top level must be
a dictionary containing a ``state`` dictionary. Parameter keys follow:

.. code-block:: text

   vqcs.<vqc_index>.variational.l<layer>_w<wire>.<rx|ry|rz>.params

Missing parameters, non-scalar values, invalid indices and ``NaN``/``Inf``
values are rejected before a circuit is built. PyTorch is required to read the
checkpoint; TorchQuantum is not.

Generate circuits
=================

.. code-block:: python

   import numpy as np
   from tyxonq.applications.qml import load_riverone_vqc, riverone_to_qasm2

   spec = load_riverone_vqc("path/to/checkpoint.pt", vqc_index=0)
   amplitudes = np.arange(1, (1 << spec.n_qubits) + 1, dtype=float)
   qasm_by_basis = riverone_to_qasm2(spec, amplitudes)

   print(qasm_by_basis["Z"])

The input must be a one-dimensional finite, non-zero vector with at most
``2 ** n_qubits`` elements. Short vectors are zero-padded and then normalized.
The adapter converts RiverONE's q0-first state axis to Qiskit little-endian
ordering.

``riverone_to_qasm2()`` returns exactly three strings under the keys ``X``,
``Y`` and ``Z``. The X circuit applies H before measurement, Y applies Sdg then
H, and Z measures directly. All three end with computational-basis measurement.
Remaining operations are lowered to ``cx``, ``h``, ``rz``, ``rx``, ``cz``,
``measure`` and ``barrier``; unsupported operations cause an error instead of
an unchecked QASM export.

Run locally
===========

.. code-block:: bash

   python examples/qml/riverone_qml.py \
     --checkpoint path/to/checkpoint.pt \
     --vqc-index 0 \
     --device simulator \
     --shots 1024

Use ``--amplitudes path/to/amplitudes.npy`` to provide real amplitudes. The
default deterministic vector is only a smoke-test input. The local example
prints one expectation value per qubit for each of X, Y and Z.

Run on TyxonQ hardware
======================

Set a token for the canonical ``tyxonq`` provider, then choose an available
device:

.. code-block:: bash

   export TYXONQ_API_KEY="your_api_key"

   python examples/qml/riverone_qml.py \
     --checkpoint path/to/checkpoint.pt \
     --vqc-index 0 \
     --amplitudes path/to/amplitudes.npy \
     --device homebrew_s2 \
     --shots 1024

The hardware example submits the X, Y and Z circuits as one batch and prints
the task ID. It does not automatically poll for results; use
``tq.api.get_task_details`` with the returned task handle. A hardware device ID
is an explicit live submission.

Layer semantics
===============

Each variational layer applies RX, RY and RZ to every qubit, then CNOT from
``q0 -> q1 -> ... -> q(n-1)`` and a final CNOT back to ``q0``. RiverONE
re-uploads the amplitude state every two layers. Because re-upload overwrites
the full quantum state, the adapter exports only the layers after the last
re-upload. Layers are zero-indexed.

Limitations
===========

- Not complete RiverONE inference and not a training tool.
- Amplitudes must be supplied by the caller for a meaningful run.
- State preparation grows as ``2 ** n_qubits``; an 8-qubit example does not
  extrapolate to large registers.
- The adapter generates logical QASM and does not handle pulse, IQ, physical
  qubit mapping or calibration.
- Hardware submission returns a task ID; result retrieval is a separate step.

See also :doc:`../hardware/tyxonq` and :doc:`../hardware/execution_workflow`.
