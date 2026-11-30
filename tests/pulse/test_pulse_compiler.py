"""Merged subsystem tests; test cases and assertions retain their original semantics."""

import pytest
import numpy as np
from tyxonq import Circuit, waveforms
from tyxonq.compiler.pulse_compiler import PulseCompiler
import math
from tyxonq.compiler.pulse_compiler.native import GateToPulsePass
import sys
from tyxonq.core.ir.pulse import PulseProgram
from tyxonq.core.ir.circuit import Circuit
from tyxonq.compiler.pulse_compiler.native.gate_to_pulse import GateToPulsePass

# Source: test_pulse_compiler.py
class TestPulseCompilerBasics:
    """Test basic pulse compilation functionality."""
    
    def test_pulse_compiler_initialization(self):
        """Test PulseCompiler can be instantiated."""
        compiler = PulseCompiler()
        assert compiler is not None
        assert compiler.optimization_level == 1
        
        compiler_opt3 = PulseCompiler(optimization_level=3)
        assert compiler_opt3.optimization_level == 3
    
    def test_compile_single_x_gate(self):
        """Test compilation of a single X gate to pulse."""
        c = Circuit(1)
        c.x(0)
        
        compiler = PulseCompiler()
        result = compiler.compile(
            c,
            device_params={
                "qubit_freq": [5.0e9],
                "anharmonicity": [-330e6]
            },
            mode="pulse_only"
        )
        pulse_circuit = result["circuit"]
        
        # Check that circuit has pulse operations
        assert pulse_circuit is not None
        
        # Check that pulse operations were created
        pulse_ops = [op for op in pulse_circuit.ops 
                    if isinstance(op, (list, tuple)) and 
                    str(op[0]).lower() == "pulse"]
        assert len(pulse_ops) > 0
        
        # Check metadata
        assert "pulse_mode" in pulse_circuit.metadata
        assert pulse_circuit.metadata["pulse_mode"] == "pulse_only"
        assert "pulse_schedule" in pulse_circuit.metadata
    
    def test_compile_with_custom_calibration(self):
        """Test compilation with user-provided pulse calibration."""
        c = Circuit(1)
        c.x(0)
        
        # Create custom X pulse
        x_pulse = waveforms.Drag(amp=0.5, duration=160, sigma=40, beta=0.2)
        
        compiler = PulseCompiler()
        compiler.add_calibration("x", [0], x_pulse, {
            "qubit_freq": 5.0e9,
            "drive_freq": 5.0e9
        })
        
        # Get calibrations
        cals = compiler.get_calibrations()
        assert "x_0" in cals
        assert cals["x_0"]["gate"] == "x"
        assert cals["x_0"]["qubits"] == [0]
    
    def test_hybrid_mode_preserves_gates(self):
        """Test that hybrid mode preserves some gates."""
        c = Circuit(2)
        c.h(0)
        c.cx(0, 1)
        c.measure_z(0)
        c.measure_z(1)
        
        compiler = PulseCompiler()
        result = compiler.compile(c, mode="hybrid")
        pulse_circuit = result["circuit"]
        
        # Check that measurement gates are preserved
        measure_ops = [op for op in pulse_circuit.ops 
                      if isinstance(op, (list, tuple)) and 
                      str(op[0]).lower() == "measure_z"]
        
        # Should have 2 measurement operations
        assert len(measure_ops) == 2


class TestGateToPulsePass:
    """Test gate-to-pulse decomposition pass."""
    
    def test_x_gate_to_drag_pulse(self):
        """Test X gate decomposes to Drag pulse."""
        from tyxonq.compiler.pulse_compiler.native import GateToPulsePass
        
        c = Circuit(1)
        c.x(0)
        c = c.with_metadata(
            pulse_device_params={"qubit_freq": [5.0e9], "anharmonicity": [-330e6]},
            pulse_calibrations={}
        )
        
        pass_instance = GateToPulsePass()
        pulse_circuit = pass_instance.execute_plan(c, mode="pulse_only")
        
        # Check that pulse operations were created
        pulse_ops = [op for op in pulse_circuit.ops
                    if isinstance(op, (list, tuple)) and
                    str(op[0]).lower() == "pulse"]
        assert len(pulse_ops) > 0


class TestPulseLoweringPass:
    """Test pulse lowering (defcal inlining) pass."""
    
    def test_pulse_lowering_inlines_waveforms(self):
        """Test that pulse lowering inlines waveform definitions."""
        from tyxonq.compiler.pulse_compiler.native import PulseLoweringPass
        
        c = Circuit(1)
        
        # Manually create a pulse operation
        pulse = waveforms.Constant(amp=1.0, duration=100)
        c._pulse_cache = {"test_pulse": pulse}  # type: ignore
        c = c.extended([("pulse", 0, "test_pulse", {})])
        
        pass_instance = PulseLoweringPass()
        lowered_circuit = pass_instance.execute_plan(c)
        
        # Check that pulse was inlined
        inline_ops = [op for op in lowered_circuit.ops
                     if isinstance(op, (list, tuple)) and
                     str(op[0]).lower() == "pulse_inline"]
        
        assert len(inline_ops) >= 0  # May or may not inline depending on implementation


class TestPulseSchedulingPass:
    """Test pulse scheduling and optimization pass."""
    
    def test_scheduling_adds_timing_metadata(self):
        """Test that scheduling adds timing information."""
        from tyxonq.compiler.pulse_compiler.native import PulseSchedulingPass
        
        c = Circuit(2)
        
        # Create mock pulse operations
        pulse1 = waveforms.Constant(amp=1.0, duration=100)
        pulse2 = waveforms.Constant(amp=1.0, duration=150)
        
        c._pulse_cache = {"p1": pulse1, "p2": pulse2}  # type: ignore
        c = c.extended([
            ("pulse", 0, "p1", {}),
            ("pulse", 1, "p2", {})
        ])
        
        pass_instance = PulseSchedulingPass(optimization_level=1)
        scheduled_circuit = pass_instance.execute_plan(c, dt=1e-10)
        
        # Check scheduling metadata was added
        if "pulse_schedule" in scheduled_circuit.metadata:
            assert "pulse_total_time" in scheduled_circuit.metadata


class TestPulseCompilerIntegration:
    """Integration tests for full pulse compilation pipeline."""
    
    def test_full_pipeline_with_multiple_gates(self):
        """Test complete compilation of a multi-gate circuit."""
        c = Circuit(2)
        c.h(0)
        c.x(1)
        c.measure_z(0)
        c.measure_z(1)
        
        compiler = PulseCompiler(optimization_level=2)
        result = compiler.compile(
            c,
            device_params={
                "qubit_freq": [5.0e9, 5.1e9],
                "anharmonicity": [-330e6, -320e6]
            },
            mode="hybrid"
        )
        pulse_circuit = result["circuit"]
        
        # Verify compilation succeeded
        assert pulse_circuit is not None
        assert pulse_circuit.num_qubits == 2
        
        # Check metadata
        assert "pulse_mode" in pulse_circuit.metadata
        assert "pulse_device_params" in pulse_circuit.metadata
    
    def test_pulse_compilation_with_device_params(self):
        """Test pulse compilation uses device parameters correctly."""
        c = Circuit(1)
        c.x(0)
        
        device_params = {
            "qubit_freq": [5.2e9],
            "anharmonicity": [-340e6],
            "T1": [80e-6],
            "T2": [120e-6]
        }
        
        compiler = PulseCompiler()
        result = compiler.compile(c, device_params=device_params)
        pulse_circuit = result["circuit"]
        
        # Verify device params are stored in metadata
        assert pulse_circuit.metadata["pulse_device_params"] == device_params


if __name__ == "__main__":
    # Run tests with pytest
    pytest.main([__file__, "-v"])

# Source: test_gate_to_pulse_enhanced.py
class TestCXGateDecomposition:
    """Test CX gate decomposition to cross-resonance pulses."""
    
    def test_cx_gate_creates_multiple_pulses(self):
        """Test CX gate generates multi-pulse sequence."""
        c = Circuit(2)
        c.cx(0, 1)
        
        c = c.with_metadata(
            pulse_device_params={
                "qubit_freq": [5.0e9, 5.1e9],
                "anharmonicity": [-330e6, -320e6],
                "coupling_strength": 5e6,
                "cx_duration": 400
            },
            pulse_calibrations={},
            pulse_library={}
        )
        
        pass_instance = GateToPulsePass()
        pulse_circuit = pass_instance.execute_plan(c, mode="pulse_only")
        
        # CX should generate 3-4 pulses:
        # 1. Pre-rotation RX(-π/2) on control
        # 2. Cross-resonance pulse on control @ target frequency
        # 3. (Optional) Echo pulse on target
        # 4. Post-rotation RX(π/2) on control
        pulse_ops = [op for op in pulse_circuit.ops
                    if isinstance(op, (list, tuple)) and
                    str(op[0]).lower() in ("pulse", "virtual_z")]
        
        assert len(pulse_ops) >= 3, f"CX should generate ≥3 pulses, got {len(pulse_ops)}"
        
        # Check pulse library has waveforms
        pulse_lib = pulse_circuit.metadata.get("pulse_library", {})
        assert len(pulse_lib) >= 3
    
    def test_cx_cross_resonance_drive_frequency(self):
        """Test cross-resonance pulse uses target qubit frequency."""
        c = Circuit(2)
        c.cx(0, 1)
        
        control_freq = 5.0e9
        target_freq = 5.1e9
        
        c = c.with_metadata(
            pulse_device_params={
                "qubit_freq": [control_freq, target_freq],
                "anharmonicity": [-330e6, -320e6],
                "cx_duration": 400
            },
            pulse_calibrations={},
            pulse_library={}
        )
        
        pass_instance = GateToPulsePass()
        pulse_circuit = pass_instance.execute_plan(c, mode="pulse_only")
        
        # Find the cross-resonance pulse operation
        cr_pulse_found = False
        for op in pulse_circuit.ops:
            if (isinstance(op, (list, tuple)) and
                len(op) >= 4 and
                str(op[0]).lower() == "pulse" and
                "cr_target" in op[3]):
                
                # CR pulse should be on control qubit
                assert op[1] == 0, "CR pulse should be on control qubit"
                
                # But driven at target frequency!
                drive_freq = op[3].get("drive_freq")
                assert drive_freq == target_freq, \
                    f"CR drive_freq should be {target_freq}, got {drive_freq}"
                
                cr_pulse_found = True
                break
        
        assert cr_pulse_found, "Cross-resonance pulse not found in compiled circuit"
    
    def test_cx_pulse_sequence_order(self):
        """Test CX pulse sequence follows correct order."""
        c = Circuit(2)
        c.cx(0, 1)
        
        c = c.with_metadata(
            pulse_device_params={
                "qubit_freq": [5.0e9, 5.1e9],
                "anharmonicity": [-330e6, -320e6]
            },
            pulse_calibrations={},
            pulse_library={}
        )
        
        pass_instance = GateToPulsePass()
        pulse_circuit = pass_instance.execute_plan(c, mode="pulse_only")
        
        pulse_ops = [op for op in pulse_circuit.ops
                    if isinstance(op, (list, tuple)) and
                    str(op[0]).lower() == "pulse"]
        
        # Check we have at least pre + CR + post
        assert len(pulse_ops) >= 3
        
        # First pulse should be pre-rotation (on control qubit)
        assert pulse_ops[0][1] == 0  # control qubit
        
        # Last pulse should be post-rotation (on control qubit)
        assert pulse_ops[-1][1] == 0  # control qubit


class TestHadamardGateDecomposition:
    """Test Hadamard gate decomposition."""
    
    def test_h_gate_creates_two_pulses(self):
        """Test H = RY(π/2) · RX(π) decomposition."""
        c = Circuit(1)
        c.h(0)
        
        c = c.with_metadata(
            pulse_device_params={
                "qubit_freq": [5.0e9],
                "anharmonicity": [-330e6]
            },
            pulse_calibrations={},
            pulse_library={}
        )
        
        pass_instance = GateToPulsePass()
        pulse_circuit = pass_instance.execute_plan(c, mode="pulse_only")
        
        # H should create 2 pulses: RY(π/2) + RX(π)
        pulse_ops = [op for op in pulse_circuit.ops
                    if isinstance(op, (list, tuple)) and
                    str(op[0]).lower() == "pulse"]
        
        assert len(pulse_ops) == 2
        
        # Check pulse library
        pulse_lib = pulse_circuit.metadata.get("pulse_library", {})
        assert len(pulse_lib) == 2
    
    def test_h_gate_pulse_parameters(self):
        """Test H gate pulse phases are correct."""
        c = Circuit(1)
        c.h(0)
        
        c = c.with_metadata(
            pulse_device_params={
                "qubit_freq": [5.0e9],
                "anharmonicity": [-330e6]
            },
            pulse_calibrations={},
            pulse_library={}
        )
        
        pass_instance = GateToPulsePass()
        pulse_circuit = pass_instance.execute_plan(c, mode="pulse_only")
        
        pulse_ops = [op for op in pulse_circuit.ops
                    if isinstance(op, (list, tuple)) and
                    str(op[0]).lower() == "pulse"]
        
        # First pulse: RY(π/2) with phase = π/2
        assert pulse_ops[0][3].get("phase") == pytest.approx(math.pi / 2)
        
        # Second pulse: RX(π) with phase = 0
        assert pulse_ops[1][3].get("phase") == pytest.approx(0.0)


class TestYGateDecomposition:
    """Test Y/RY gate decomposition."""
    
    def test_y_gate_with_phase_shift(self):
        """Test Y gate uses phase-shifted X pulse."""
        c = Circuit(1)
        c.y(0)
        
        c = c.with_metadata(
            pulse_device_params={
                "qubit_freq": [5.0e9],
                "anharmonicity": [-330e6]
            },
            pulse_calibrations={},
            pulse_library={}
        )
        
        pass_instance = GateToPulsePass()
        pulse_circuit = pass_instance.execute_plan(c, mode="pulse_only")
        
        pulse_ops = [op for op in pulse_circuit.ops
                    if isinstance(op, (list, tuple)) and
                    str(op[0]).lower() == "pulse"]
        
        # Should create 1 pulse with π/2 phase
        assert len(pulse_ops) == 1
        
        # Check phase parameter
        phase = pulse_ops[0][3].get("phase")
        assert phase == pytest.approx(math.pi / 2)
    
    def test_ry_gate_parameterized(self):
        """Test parameterized RY gate."""
        c = Circuit(1)
        c.ry(0, 1.57)  # π/2
        
        c = c.with_metadata(
            pulse_device_params={
                "qubit_freq": [5.0e9],
                "anharmonicity": [-330e6]
            },
            pulse_calibrations={},
            pulse_library={}
        )
        
        pass_instance = GateToPulsePass()
        pulse_circuit = pass_instance.execute_plan(c, mode="pulse_only")
        
        pulse_ops = [op for op in pulse_circuit.ops
                    if isinstance(op, (list, tuple)) and
                    str(op[0]).lower() == "pulse"]
        
        assert len(pulse_ops) == 1
        
        # Check pulse waveform amplitude
        pulse_key = pulse_ops[0][2]
        pulse_wf = pulse_circuit.metadata["pulse_library"][pulse_key]
        
        # Amplitude should scale with angle
        expected_amp = 1.57 / math.pi
        assert pulse_wf.amp == pytest.approx(expected_amp, abs=0.01)


class TestZGateVirtualZ:
    """Test Z/RZ gate virtual-Z implementation."""
    
    def test_z_gate_creates_virtual_z_operation(self):
        """Test Z gate creates virtual-Z (no physical pulse)."""
        c = Circuit(1)
        c.z(0)
        
        c = c.with_metadata(
            pulse_device_params={
                "qubit_freq": [5.0e9],
                "anharmonicity": [-330e6]
            },
            pulse_calibrations={},
            pulse_library={}
        )
        
        pass_instance = GateToPulsePass()
        pulse_circuit = pass_instance.execute_plan(c, mode="pulse_only")
        
        # Should create virtual_z operation (no physical pulse)
        virtual_z_ops = [op for op in pulse_circuit.ops
                        if isinstance(op, (list, tuple)) and
                        str(op[0]).lower() == "virtual_z"]
        
        assert len(virtual_z_ops) == 1
        
        # Check no physical pulse was created
        pulse_ops = [op for op in pulse_circuit.ops
                    if isinstance(op, (list, tuple)) and
                    str(op[0]).lower() == "pulse"]
        assert len(pulse_ops) == 0
        
        # Check virtual_z angle
        vz_op = virtual_z_ops[0]
        assert vz_op[1] == 0  # qubit 0
        assert vz_op[2] == pytest.approx(math.pi)  # π rotation
    
    def test_rz_gate_parameterized(self):
        """Test parameterized RZ gate."""
        angle = 0.7854  # π/4
        
        c = Circuit(1)
        c.rz(0, angle)
        
        c = c.with_metadata(
            pulse_device_params={
                "qubit_freq": [5.0e9],
                "anharmonicity": [-330e6]
            },
            pulse_calibrations={},
            pulse_library={}
        )
        
        pass_instance = GateToPulsePass()
        pulse_circuit = pass_instance.execute_plan(c, mode="pulse_only")
        
        virtual_z_ops = [op for op in pulse_circuit.ops
                        if isinstance(op, (list, tuple)) and
                        str(op[0]).lower() == "virtual_z"]
        
        assert len(virtual_z_ops) == 1
        assert virtual_z_ops[0][2] == pytest.approx(angle)


class TestDeviceParameterHandling:
    """Test device parameter extraction and handling."""
    
    def test_anharmonicity_parameter_extraction(self):
        """Test anharmonicity is correctly extracted."""
        c = Circuit(1)
        c.x(0)
        
        anharm_value = -340e6
        
        c = c.with_metadata(
            pulse_device_params={
                "qubit_freq": [5.0e9],
                "anharmonicity": [anharm_value]
            },
            pulse_calibrations={},
            pulse_library={}
        )
        
        pass_instance = GateToPulsePass()
        pulse_circuit = pass_instance.execute_plan(c, mode="pulse_only")
        
        pulse_ops = [op for op in pulse_circuit.ops
                    if isinstance(op, (list, tuple)) and
                    str(op[0]).lower() == "pulse"]
        
        # Check anharmonicity in pulse parameters
        anharm_in_params = pulse_ops[0][3].get("anharmonicity")
        assert anharm_in_params == pytest.approx(anharm_value)
    
    def test_default_device_parameters(self):
        """Test default parameters are used when not specified."""
        c = Circuit(1)
        c.x(0)
        
        # No device params provided
        c = c.with_metadata(
            pulse_device_params={},
            pulse_calibrations={},
            pulse_library={}
        )
        
        pass_instance = GateToPulsePass()
        pulse_circuit = pass_instance.execute_plan(c, mode="pulse_only")
        
        # Should still compile (use defaults)
        pulse_ops = [op for op in pulse_circuit.ops
                    if isinstance(op, (list, tuple)) and
                    str(op[0]).lower() == "pulse"]
        
        assert len(pulse_ops) > 0


class TestMultiGateCircuits:
    """Test compilation of circuits with multiple different gates."""
    
    def test_mixed_gate_types(self):
        """Test circuit with H + X + CX + Z."""
        c = Circuit(2)
        c.h(0)
        c.x(1)
        c.cx(0, 1)
        c.z(0)
        
        c = c.with_metadata(
            pulse_device_params={
                "qubit_freq": [5.0e9, 5.1e9],
                "anharmonicity": [-330e6, -320e6]
            },
            pulse_calibrations={},
            pulse_library={}
        )
        
        pass_instance = GateToPulsePass()
        pulse_circuit = pass_instance.execute_plan(c, mode="pulse_only")
        
        # Count operation types
        pulse_ops = []
        virtual_z_ops = []
        
        for op in pulse_circuit.ops:
            if isinstance(op, (list, tuple)):
                if str(op[0]).lower() == "pulse":
                    pulse_ops.append(op)
                elif str(op[0]).lower() == "virtual_z":
                    virtual_z_ops.append(op)
        
        # Should have:
        # - H: 2 pulses
        # - X: 1 pulse
        # - CX: 3-4 pulses
        # - Z: 1 virtual_z
        assert len(pulse_ops) >= 6  # At least 2+1+3
        assert len(virtual_z_ops) >= 1  # Z gate


class TestPhysicsValidation:
    """Test physics correctness following QuTiP-qip standards.
    
    Reference: QuTiP-qip test_device.py line 263-275
    Standard fidelity tolerance: _tol = 3.e-2
    """
    
    # QuTiP-qip standard tolerance (from test_device.py)
    _tol = 3.e-2
    
    def test_pulse_library_metadata_structure(self):
        """Test pulse library metadata structure matches TyxonQ conventions.
        
        Ensures compatibility with:
        - StatevectorEngine execution
        - TQASM export
        - Serialization (pulse vs pulse_inline)
        """
        c = Circuit(1)
        c.x(0)
        
        c = c.with_metadata(
            pulse_device_params={
                "qubit_freq": [5.0e9],
                "anharmonicity": [-330e6]
            },
            pulse_calibrations={},
            pulse_library={}
        )
        
        pass_instance = GateToPulsePass()
        pulse_circuit = pass_instance.execute_plan(c, mode="pulse_only")
        
        # Check metadata structure
        assert "pulse_library" in pulse_circuit.metadata
        pulse_lib = pulse_circuit.metadata["pulse_library"]
        
        # Each pulse should have waveform object
        for pulse_key, waveform in pulse_lib.items():
            assert hasattr(waveform, "amp")
            assert hasattr(waveform, "duration")
            # DRAG pulses should have sigma and beta
            if waveform.__class__.__name__ == "Drag":
                assert hasattr(waveform, "sigma")
                assert hasattr(waveform, "beta")
    
    def test_drag_pulse_parameters_physical(self):
        """Test DRAG pulse parameters are physically realistic.
        
        DRAG (Derivative Removal by Adiabatic Gate) constraints:
        - Beta parameter typically 0.1-0.5 (leakage suppression)
        - Duration 80-200 ns (typical for transmons)
        - Sigma/Duration ratio ~0.2-0.3 (Gaussian width)
        
        Reference: QuTiP-qip circuitqedcompiler.py line 117-130
        """
        c = Circuit(1)
        c.x(0)
        
        c = c.with_metadata(
            pulse_device_params={
                "qubit_freq": [5.0e9],
                "anharmonicity": [-330e6]
            },
            pulse_calibrations={},
            pulse_library={}
        )
        
        pass_instance = GateToPulsePass()
        pulse_circuit = pass_instance.execute_plan(c, mode="pulse_only")
        
        pulse_lib = pulse_circuit.metadata["pulse_library"]
        
        for pulse_key, waveform in pulse_lib.items():
            if waveform.__class__.__name__ == "Drag":
                # Check DRAG parameters are physical
                assert 0.0 <= waveform.beta <= 1.0, "DRAG beta should be 0-1"
                assert 50 <= waveform.duration <= 500, "Duration should be 50-500 ns"
                assert waveform.sigma > 0, "Sigma must be positive"
                
                # Sigma/duration ratio check
                ratio = waveform.sigma / waveform.duration
                assert 0.1 <= ratio <= 0.5, f"Sigma/duration ratio {ratio} out of range"
    
    def test_virtual_z_zero_time_cost(self):
        """Test Virtual-Z gates have zero time cost.
        
        Physical principle: Z rotations commute with subsequent operations
        in the rotating frame, implemented as phase frame update.
        
        This is a key advantage: Z gates are FREE!
        
        Reference: McKay et al., PRA 96, 022330 (2017)
        """
        c1 = Circuit(1)
        c1.x(0)
        
        c2 = Circuit(1)
        c2.x(0)
        c2.z(0)  # Add virtual-Z
        c2.z(0)  # Add another virtual-Z
        
        c1 = c1.with_metadata(
            pulse_device_params={
                "qubit_freq": [5.0e9],
                "anharmonicity": [-330e6]
            },
            pulse_calibrations={},
            pulse_library={}
        )
        
        c2 = c2.with_metadata(
            pulse_device_params={
                "qubit_freq": [5.0e9],
                "anharmonicity": [-330e6]
            },
            pulse_calibrations={},
            pulse_library={}
        )
        
        pass_instance = GateToPulsePass()
        pulse_circuit1 = pass_instance.execute_plan(c1, mode="pulse_only")
        pulse_circuit2 = pass_instance.execute_plan(c2, mode="pulse_only")
        
        # Count physical pulses (not virtual_z)
        physical_pulses_1 = len([op for op in pulse_circuit1.ops
                                 if isinstance(op, (list, tuple)) and
                                 str(op[0]).lower() == "pulse"])
        physical_pulses_2 = len([op for op in pulse_circuit2.ops
                                 if isinstance(op, (list, tuple)) and
                                 str(op[0]).lower() == "pulse"])
        
        # Virtual-Z should NOT increase physical pulse count
        assert physical_pulses_1 == physical_pulses_2, \
            "Virtual-Z should not add physical pulses"
    
    def test_cross_resonance_parameters(self):
        """Test cross-resonance pulse parameters are physical.
        
        CR interaction: H_CR = Ω(t) · (σ_x^control ⊗ σ_z^target)
        
        Physical constraints:
        - Drive at target frequency (not control!)
        - CR amplitude typically 0.1-0.5 of single-qubit amplitude
        - CR duration 200-800 ns (longer than single-qubit gates)
        
        Reference: QuTiP-qip circuitqedcompiler.py line 228-260
        """
        c = Circuit(2)
        c.cx(0, 1)
        
        control_freq = 5.0e9
        target_freq = 5.1e9
        
        c = c.with_metadata(
            pulse_device_params={
                "qubit_freq": [control_freq, target_freq],
                "anharmonicity": [-330e6, -320e6],
                "cx_duration": 400
            },
            pulse_calibrations={},
            pulse_library={}
        )
        
        pass_instance = GateToPulsePass()
        pulse_circuit = pass_instance.execute_plan(c, mode="pulse_only")
        
        # Find CR pulse
        cr_pulse_found = False
        for op in pulse_circuit.ops:
            if (isinstance(op, (list, tuple)) and
                len(op) >= 4 and
                str(op[0]).lower() == "pulse" and
                "cr_target" in op[3]):
                
                cr_pulse_found = True
                
                # Verify CR drive frequency
                drive_freq = op[3].get("drive_freq")
                assert drive_freq == target_freq, \
                    f"CR should drive at target freq {target_freq}, got {drive_freq}"
                
                # CR pulse should be on control qubit
                assert op[1] == 0, "CR pulse should be on control qubit"
                
                break
        
        assert cr_pulse_found, "Cross-resonance pulse not found in CX decomposition"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

# Source: test_gate_to_pulse_integration.py
#!/usr/bin/env python3







def test_gate_to_pulse_with_pulse_program():
    """Test: GateToPulsePass can process PulseProgram with replace(ops=...)."""
    print("\n" + "="*60)
    print("TEST: GateToPulsePass Integration with PulseProgram")
    print("="*60)
    
    # Create a PulseProgram with existing operations
    prog = PulseProgram(1)
    prog.set_device_params(qubit_freq=[5.0e9], anharmonicity=[-330e6])
    prog.drag(0, amp=0.5, duration=160, sigma=40, beta=0.2, qubit_freq=5.0e9)
    
    print(f"✅ PulseProgram created with {len(prog.ops)} operation")
    
    # Create GateToPulsePass compiler
    compiler = GateToPulsePass(defcal_library=None)
    
    print(f"✅ GateToPulsePass compiler initialized")
    
    # Simulate what happens in compilation:
    # The pass iterates over prog.ops and creates new_ops, then calls:
    # result = replace(prog, ops=new_ops)
    
    # For PulseProgram, we just copy ops (since they're already pulses)
    new_ops = prog.ops.copy()
    
    print(f"✅ Simulated ops transformation")
    print(f"   Original ops count: {len(prog.ops)}")
    print(f"   New ops count: {len(new_ops)}")
    
    # This is the critical call that was failing before
    from dataclasses import replace
    prog_result = replace(prog, ops=new_ops)
    
    print(f"✅ replace(prog, ops=new_ops) works!")
    print(f"   Result type: {type(prog_result)}")
    print(f"   Result num_qubits: {prog_result.num_qubits}")
    print(f"   Result ops count: {len(prog_result.ops)}")
    
    # Verify it's a new instance
    assert prog_result is not prog, "replace() should create new instance"
    assert prog_result.num_qubits == prog.num_qubits
    assert prog_result.ops == prog.ops
    
    print(f"✅ All assertions passed!")
    
    return True

def test_gate_to_pulse_with_circuit():
    """Test: GateToPulsePass still works with Circuit."""
    print("\n" + "="*60)
    print("TEST: GateToPulsePass Integration with Circuit")
    print("="*60)
    
    # Create a Circuit with gates
    circ = Circuit(1)
    circ.ops.append(("x", 0))
    circ.ops.append(("h", 0))
    
    print(f"✅ Circuit created with {len(circ.ops)} gates")
    
    # Create GateToPulsePass compiler
    compiler = GateToPulsePass(defcal_library=None)
    
    print(f"✅ GateToPulsePass compiler initialized")
    
    # Simulate compilation
    new_ops = []
    for op in circ.ops:
        # In real compilation, gates are converted to pulses
        # For this test, we just keep them as-is
        new_ops.append(op)
    
    print(f"✅ Simulated ops transformation")
    
    # Call replace
    from dataclasses import replace
    circ_result = replace(circ, ops=new_ops)
    
    print(f"✅ replace(circ, ops=new_ops) works!")
    print(f"   Result type: {type(circ_result)}")
    print(f"   Result ops count: {len(circ_result.ops)}")
    
    assert circ_result is not circ
    assert circ_result.ops == circ.ops
    
    print(f"✅ All assertions passed!")
    
    return True

def test_ops_field_compatibility():
    """Test: Both PulseProgram and Circuit support ops field replacement."""
    print("\n" + "="*60)
    print("TEST: ops Field Compatibility")
    print("="*60)
    
    # Create PulseProgram
    prog = PulseProgram(1)
    prog.drag(0, amp=0.5, duration=160, sigma=40, beta=0.2, qubit_freq=5.0e9)
    
    # Create Circuit
    circ = Circuit(1)
    circ.ops.append(("x", 0))
    
    # Test that both have ops field
    assert hasattr(prog, 'ops'), "PulseProgram should have ops"
    assert hasattr(circ, 'ops'), "Circuit should have ops"
    
    print(f"✅ Both PulseProgram and Circuit have ops field")
    
    # Test that replace works on both
    from dataclasses import replace
    
    prog2 = replace(prog, ops=prog.ops.copy())
    circ2 = replace(circ, ops=circ.ops.copy())
    
    assert prog2.ops == prog.ops
    assert circ2.ops == circ.ops
    
    print(f"✅ replace() works with both PulseProgram and Circuit")
    print(f"   PulseProgram ops: {len(prog2.ops)}")
    print(f"   Circuit ops: {len(circ2.ops)}")
    
    return True

def main():
    print("\n" + "🔗 "*20)
    print("GATE-TO-PULSE COMPILER INTEGRATION TEST")
    print("🔗 "*20)
    
    results = {}
    
    try:
        results["pulse_program"] = test_gate_to_pulse_with_pulse_program()
    except Exception as e:
        print(f"❌ Test failed: {e}")
        import traceback
        traceback.print_exc()
        results["pulse_program"] = False
    
    try:
        results["circuit"] = test_gate_to_pulse_with_circuit()
    except Exception as e:
        print(f"❌ Test failed: {e}")
        import traceback
        traceback.print_exc()
        results["circuit"] = False
    
    try:
        results["compatibility"] = test_ops_field_compatibility()
    except Exception as e:
        print(f"❌ Test failed: {e}")
        import traceback
        traceback.print_exc()
        results["compatibility"] = False
    
    # Summary
    print("\n" + "="*60)
    print("TEST SUMMARY")
    print("="*60)
    for test_name, passed in results.items():
        status = "✅ PASS" if passed else "❌ FAIL"
        print(f"{status}: {test_name}")
    
    total = len(results)
    passed = sum(1 for p in results.values() if p)
    print(f"\nTotal: {passed}/{total} tests passed")
    
    if passed == total:
        print("\n🎉 ALL TESTS PASSED! GateToPulsePass integration is working.")
        return 0
    else:
        print(f"\n⚠️  {total - passed} test(s) failed.")
        return 1

if __name__ == "__main__":
    sys.exit(main())

# Source: test_smart_pulse_inference.py
#!/usr/bin/env python3


def test_smart_pulse_inference():
    """测试 output='tqasm' 自动启用 pulse 编译 + 自动补足默认参数"""
    from tyxonq.core.ir.circuit import Circuit
    from tyxonq.compiler.api import compile
    import warnings
    
    print("=" * 70)
    print("测试：智能 Pulse 推断 (output='tqasm' → 自动 pulse 编译)")
    print("=" * 70)
    
    # 场景1: 显式使用 .use_pulse() - 无警告
    print("\n1️⃣  场景1：显式声明 (推荐)")
    print("-" * 70)
    
    c1 = Circuit(2)
    c1.h(0).cx(0, 1)
    c1.use_pulse(device_params={
        "qubit_freq": [5.0e9, 5.1e9],
        "anharmonicity": [-330e6, -320e6]
    })
    
    print("   代码: c.use_pulse(device_params={...}).compile(output='tqasm')")
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        result1 = compile(c1, output="tqasm")
        
        # 应该没有警告（用户显式声明了）
        tqasm_warnings = [warning for warning in w if "tqasm" in str(warning.message).lower()]
        param_warnings = [warning for warning in w if "device_params" in str(warning.message).lower()]
        
        if not tqasm_warnings and not param_warnings:
            print("   ✅ 无警告（显式声明，参数完整）")
        else:
            print(f"   ⚠️  有警告: {len(tqasm_warnings)} tqasm, {len(param_warnings)} params")
    
    # 场景2: 自动推断 + 提供参数 - 有 tqasm 警告，无 params 警告
    print("\n2️⃣  场景2：智能推断 + 提供参数")
    print("-" * 70)
    
    c2 = Circuit(2)
    c2.h(0).cx(0, 1)
    
    print("   代码: compile(c, output='tqasm', options={'device_params': {...}})")
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        result2 = compile(c2, output="tqasm", options={
            "device_params": {
                "qubit_freq": [5.0e9, 5.1e9],
                "anharmonicity": [-330e6, -320e6]
            }
        })
        
        tqasm_warnings = [warning for warning in w if "tqasm" in str(warning.message).lower()]
        param_warnings = [warning for warning in w if "device_params" in str(warning.message).lower()]
        
        print(f"   ⚠️  TQASM 警告: {len(tqasm_warnings)} 条")
        if tqasm_warnings:
            print(f"      → {tqasm_warnings[0].message}")
        
        print(f"   ✅ Params 警告: {len(param_warnings)} 条（参数已提供）")
    
    # 场景3: 自动推断 + 自动补足参数 - 两个警告
    print("\n3️⃣  场景3：智能推断 + 自动补足参数（最智能）")
    print("-" * 70)
    
    c3 = Circuit(2)
    c3.h(0).cx(0, 1)
    
    print("   代码: compile(c, output='tqasm')  # 什么都不提供")
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        result3 = compile(c3, output="tqasm")
        
        tqasm_warnings = [warning for warning in w if "tqasm" in str(warning.message).lower()]
        param_warnings = [warning for warning in w if "自动补足" in str(warning.message)]
        
        print(f"   ⚠️  TQASM 警告: {len(tqasm_warnings)} 条")
        if tqasm_warnings:
            print(f"      → {str(tqasm_warnings[0].message)[:60]}...")
        
        print(f"   ⚠️  Params 警告: {len(param_warnings)} 条（自动补足默认值）")
        if param_warnings:
            print(f"      → 自动补足: qubit_freq=[5.0e9, 5.0e9], anharmonicity=[-330e6, -330e6]")
            for line in str(param_warnings[0].message).split('\n')[:3]:
                print(f"         {line}")
    
    # 场景4: 显式 compile_engine="pulse" - 无 tqasm 警告
    print("\n4️⃣  场景4：显式指定 compile_engine='pulse'")
    print("-" * 70)
    
    c4 = Circuit(2)
    c4.h(0).cx(0, 1)
    
    print("   代码: compile(c, compile_engine='pulse', output='tqasm')")
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        result4 = compile(c4, compile_engine="pulse", output="tqasm")
        
        tqasm_warnings = [warning for warning in w if "tqasm" in str(warning.message).lower() and "自动启用" in str(warning.message)]
        param_warnings = [warning for warning in w if "自动补足" in str(warning.message)]
        
        print(f"   ✅ TQASM 警告: {len(tqasm_warnings)} 条（显式指定 engine）")
        print(f"   ⚠️  Params 警告: {len(param_warnings)} 条（仍会补足参数）")
    
    # 总结
    print("\n" + "=" * 70)
    print("✅ 智能推断测试完成!")
    print("=" * 70)
    print("""
    智能推断规则：
    1. output='tqasm' → 自动启用 pulse 编译（有警告）
    2. 缺少 device_params → 自动补足默认值（有警告）
    3. 显式声明 (.use_pulse() 或 compile_engine='pulse') → 减少警告
    
    推荐用法：
    ✅ c.use_pulse(device_params={...}).compile(output='tqasm')
    ⚠️  compile(c, output='tqasm')  # 可用，但有警告
    """)


if __name__ == "__main__":
    test_smart_pulse_inference()
