=================
Pulse Programming
=================

TyxonQ supports pulse-level control in two complementary modes:

* **Chain mode**: compile a gate circuit into pulse IR or TQASM, then execute it
  on a simulator or submit it to a pulse-capable target.
* **Direct numerical mode**: evolve a Hamiltonian with a waveform using
  ``tyxonq.libs.quantum_library.pulse_simulation``.

Vendor pulse dialects are separate. See :doc:`../../hardware/guodun` and
:doc:`../../hardware/spinqlab` for platform-specific boundaries.

.. toctree::
   :maxdepth: 1

   advanced_waveforms
   hybrid_mode
   defcal_library

Waveforms
=========

Waveforms live in the circuit IR and can be symbolic or inlined.

.. code-block:: python

   from tyxonq import waveforms

   drag = waveforms.Drag(amp=0.5, duration=100, sigma=20, beta=0.5)
   constant = waveforms.Constant(amp=0.5, duration=100)
   gaussian = waveforms.Gaussian(amp=0.5, duration=100, sigma=20)

Common waveform types include Gaussian, GaussianSquare, Drag, Constant, Sine,
Cosine, CosineDrag and Flattop. Parameters may be Python scalars or backend
tensors; use tensor parameters when you need autograd.

Compile gates to pulses
=======================

.. code-block:: python

   from tyxonq import Circuit
   from tyxonq.compiler.pulse_compiler import PulseCompiler

   circuit = Circuit(2)
   circuit.h(0).cx(0, 1).measure_z(0).measure_z(1)

   compiler = PulseCompiler()
   pulse_circuit = compiler.compile(
       circuit,
       device_params={
           "qubit_freq": [5.0e9, 5.1e9],
           "anharmonicity": [-330e6, -320e6],
       },
       output="pulse_ir",
       inline_pulses=False,
   )

``inline_pulses=False`` keeps waveform objects in
``metadata["pulse_library"]``. This preserves PyTorch autograd and is suitable
for local optimization. ``inline_pulses=True`` expands waveform definitions into
each operation, producing a self-contained form for JSON serialization, file
storage and cloud submission.

The native pipeline is:

.. code-block:: text

   GateToPulsePass -> PulseLoweringPass -> PulseSchedulingPass

Virtual-Z gates are frame updates with no physical pulse time. Adjacent RZ
operations on the same qubit are merged; physical pulses break the merge chain.
Do not manually pre-sum rotation angles.

TQASM 0.2
=========

TQASM 0.2 is the textual pulse format used for cloud-compatible submission. Its
core grammar defines calibration blocks, frames and waveform playback:

.. code-block:: text

   <pulse> ::= <defcal>
   <defcal> ::= "defcal" <id> <idlist> { <calgrammar> }
   <framedecl> ::= "frame" <id> = "newframe" (<idlist>);
   <waveformplay> ::= "play" (<id>, <waveform>);
   <waveform> ::= <id> (<explist>)

Example:

.. code-block:: text

   TQASM 0.2;
   QREG q[1];

   defcal hello_world a {
     frame drive_frame = newframe(a);
     play(drive_frame, cosine_drag(50, 0.2, 0.0, 0.0));
   }

   hello_world q[0];

Supported waveform functions include ``cosine_drag``, ``flattop``, ``gaussian``
and ``sin``. Generate TQASM from a pulse-compiled circuit:

.. code-block:: python

   tqasm_text = compiler.compile(
       circuit,
       device_params={"qubit_freq": [5.0e9, 5.1e9], "anharmonicity": [-330e6, -320e6]},
       output="tqasm",
       inline_pulses=True,
   )

Direct numerical evolution
===========================

Direct mode bypasses the compiler and evolves a state with a waveform and a
physical model:

.. code-block:: python

   import numpy as np
   from tyxonq import waveforms
   from tyxonq.libs.quantum_library import pulse_simulation

   psi0 = np.array([1.0, 0.0], dtype=complex)
   x_pulse = waveforms.Drag(amp=1.0, duration=160, sigma=40, beta=0.2)

   psi1 = pulse_simulation.evolve_pulse_hamiltonian(
       initial_state=psi0,
       pulse_waveform=x_pulse,
       qubit=0,
       qubit_freq=5.0e9,
       drive_freq=5.0e9,
       anharmonicity=-330e6,
       T1=80e-6,
       T2=120e-6,
   )

Serialization
=============

.. code-block:: python

   from tyxonq.compiler.pulse_compiler import save_pulse_circuit, load_pulse_circuit

   save_pulse_circuit(pulse_circuit, "pulse.json", format="json")
   restored = load_pulse_circuit("pulse.json", format="json")

Use ``format="json"`` only with inlined pulses. ``format="pickle"`` preserves
waveform objects but is binary and version-sensitive.

Two-qubit gates
===============

iSWAP and SWAP can run directly as native gates in the statevector simulator:

.. code-block:: python

   import tyxonq as tq

   circuit = tq.Circuit(2)
   circuit.h(0).iswap(0, 1).measure_z(0).measure_z(1)

When pulse compilation is requested, they are decomposed through a CX chain
into cross-resonance pulses. Gate execution is the default; pulse execution is
an explicit choice.

Boundaries
==========

- Pulse submission requires a pulse-capable provider and current calibration.
- A TQASM export is not proof that a hardware target accepts the waveform.
- Do not translate arbitrary waveforms into a vendor dialect by guessing
  parameters; use the platform adapter.
- Three-level leakage simulation is a local physical model, not a hardware
  guarantee.
