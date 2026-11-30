=============================
Pulse Programming Fundamentals
=============================

This tutorial shows the current chain and direct pulse modes. For the full
specification, see :doc:`../../user_guide/pulse/index`.

Chain mode
==========

.. code-block:: python

   import tyxonq as tq
   from tyxonq.compiler.pulse_compiler import PulseCompiler

   circuit = tq.Circuit(2)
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

``inline_pulses=False`` preserves waveform objects and autograd. Use
``inline_pulses=True`` when serializing or exporting TQASM.

Direct mode
===========

.. code-block:: python

   import numpy as np
   from tyxonq import waveforms
   from tyxonq.libs.quantum_library import pulse_simulation

   psi0 = np.array([1.0, 0.0], dtype=complex)
   pulse = waveforms.Drag(amp=0.5, duration=100, sigma=20, beta=0.2)

   psi1 = pulse_simulation.evolve_pulse_hamiltonian(
       initial_state=psi0,
       pulse_waveform=pulse,
       qubit=0,
       qubit_freq=5.0e9,
       drive_freq=5.0e9,
       anharmonicity=-330e6,
   )

Hardware submission
===================

A TQASM export is not proof of hardware readiness. Use a pulse-capable provider,
check current calibration and follow the provider page in
:doc:`../../hardware/index`.

.. code-block:: python

   tasm = compiler.compile(
       circuit,
       device_params={"qubit_freq": [5.0e9, 5.1e9], "anharmonicity": [-330e6, -320e6]},
       output="tqasm",
       inline_pulses=True,
   )

   results = (
       circuit.compile()
       .device(provider="tyxonq", device="homebrew_s2", shots=1024)
       .run(wait_async_result=True)
   )

Do not submit live jobs while testing API behavior.
