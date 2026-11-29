"""Merged subsystem tests; test cases and assertions retain their original semantics."""

from __future__ import annotations

import pytest
import numpy as np
import tyxonq as tq
from tyxonq.libs.quantum_library.kernels.gates import gate_x, gate_y, gate_z
from tyxonq.libs.quantum_library.kernels.gates import gate_ry
from tyxonq.core.ir import Circuit, Hamiltonian
from tyxonq.visualization import circuit_to_dot
from tyxonq.config import PACKAGE_NAME, DEFAULT_COMPLEX_DTYPE_STR, DEFAULT_REAL_DTYPE_STR, SUPPORTED_BACKENDS, default_dtypes, normalize_backend_name
from tyxonq.core.types import Problem
from tyxonq.core.errors import TyxonQError, CompilationError, DeviceExecutionError
from tyxonq.core.ir import Circuit
from tyxonq.devices.simulators.statevector import StatevectorEngine
from tyxonq.devices.simulators.density_matrix import DensityMatrixEngine

# Source: test_circuit_expectation.py
def test_expectation_single_qubit_x():
    """Test expectation of X on |+⟩ state."""
    tq.set_backend("numpy")
    c = tq.Circuit(1)
    c.h(0)  # |+⟩ state
    
    exp_x = c.expectation((gate_x(), [0]))
    assert np.isclose(exp_x, 1.0, atol=1e-10), f"Expected 1.0, got {exp_x}"


def test_expectation_single_qubit_z():
    """Test expectation of Z on |0⟩ state."""
    tq.set_backend("numpy")
    c = tq.Circuit(1)  # |0⟩ state
    
    exp_z = c.expectation((gate_z(), [0]))
    assert np.isclose(exp_z, 1.0, atol=1e-10), f"Expected 1.0, got {exp_z}"


def test_expectation_two_qubit_zz_bell():
    """Test expectation of Z⊗Z on Bell state."""
    tq.set_backend("numpy")
    c = tq.Circuit(2)
    c.h(0).cx(0, 1)  # |Φ+⟩ = (|00⟩ + |11⟩)/√2
    
    exp_zz = c.expectation((gate_z(), [0]), (gate_z(), [1]))
    # For |Φ+⟩: ⟨Z_0 Z_1⟩ = 1 (both |00⟩ and |11⟩ have same parity)
    assert np.isclose(exp_zz, 1.0, atol=1e-10), f"Expected 1.0, got {exp_zz}"


def test_expectation_two_qubit_xx_bell():
    """Test expectation of X⊗X on Bell state."""
    tq.set_backend("numpy")
    c = tq.Circuit(2)
    c.h(0).cx(0, 1)  # |Φ+⟩
    
    exp_xx = c.expectation((gate_x(), [0]), (gate_x(), [1]))
    # For |Φ+⟩: ⟨X_0 X_1⟩ = 1
    assert np.isclose(exp_xx, 1.0, atol=1e-10), f"Expected 1.0, got {exp_xx}"


def test_expectation_tfi_energy():
    """Test TFI Hamiltonian energy calculation."""
    tq.set_backend("numpy")
    n = 3
    c = tq.Circuit(n)
    
    # Simple product state |+++⟩
    for i in range(n):
        c.h(i)
    
    # H = -Σ X_i + Σ Z_i Z_{i+1}
    # For |+++⟩: ⟨X_i⟩ = 1, ⟨Z_i Z_{i+1}⟩ = 0
    energy = 0.0
    for i in range(n):
        energy -= c.expectation((gate_x(), [i]))
    for i in range(n - 1):
        energy += c.expectation((gate_z(), [i]), (gate_z(), [i + 1]))
    
    expected = -3.0  # -1 * 3 qubits in X basis
    assert np.isclose(energy, expected, atol=1e-10), f"Expected {expected}, got {energy}"


def test_expectation_with_mps_simulator():
    """Test expectation works with MPS simulator backend."""
    tq.set_backend("numpy")
    n = 4
    
    # Configure MPS simulator via device()
    c = tq.Circuit(n)
    c.device(provider="simulator", device="matrix_product_state", max_bond=16)
    
    # Create simple state
    for i in range(n):
        c.h(i)
    
    # Test single-qubit expectation
    exp_x = c.expectation((gate_x(), [0]))
    assert np.isclose(exp_x, 1.0, atol=1e-10), f"Expected 1.0, got {exp_x}"
    
    # Test two-qubit expectation
    exp_zz = c.expectation((gate_z(), [0]), (gate_z(), [1]))
    assert np.isclose(exp_zz, 0.0, atol=1e-10), f"Expected 0.0, got {exp_zz}"  # Independent qubits in |+⟩


def test_state_auto_selects_mps_engine():
    """Test that state() automatically uses MPS engine when device is configured."""
    tq.set_backend("numpy")
    n = 3
    
    c = tq.Circuit(n)
    c.device(provider="simulator", device="matrix_product_state", max_bond=8)
    c.h(0).cx(0, 1).cx(1, 2)
    
    # state() should automatically use MPS engine
    psi = c.state()
    assert psi.shape == (2**n,)
    
    # Compare with explicit statevector
    c2 = tq.Circuit(n)
    c2.h(0).cx(0, 1).cx(1, 2)
    psi2 = c2.state(engine="statevector")
    
    np.testing.assert_allclose(psi, psi2, atol=1e-10)


def test_state_explicit_engine_override():
    """Test that explicit engine parameter overrides device config."""
    tq.set_backend("numpy")
    n = 2
    
    c = tq.Circuit(n)
    c.device(provider="simulator", device="matrix_product_state")  # MPS config
    c.h(0).cx(0, 1)
    
    # Explicitly request statevector
    psi_sv = c.state(engine="statevector")
    assert psi_sv.shape == (4,)
    
    # Explicitly request MPS
    psi_mps = c.state(engine="mps")
    assert psi_mps.shape == (4,)
    
    # Both should give same result
    np.testing.assert_allclose(psi_sv, psi_mps, atol=1e-10)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

# Source: test_circuit_unitary.py
def test_single_qubit_unitary():
    """Test single-qubit unitary application (√X gate)."""
    c = tq.Circuit(1)
    sqrt_x = np.array([[0.5+0.5j, 0.5-0.5j],
                       [0.5-0.5j, 0.5+0.5j]], dtype=np.complex128)
    c.unitary(0, matrix=sqrt_x)
    state = c.state()
    
    # √X|0⟩ should give (1+i)|0⟩/2 + (1-i)|1⟩/2
    expected = np.array([0.5+0.5j, 0.5-0.5j], dtype=np.complex128)
    assert np.allclose(state, expected), f"Expected {expected}, got {state}"


def test_two_qubit_unitary():
    """Test two-qubit unitary application (iSWAP gate)."""
    c = tq.Circuit(2)
    c.x(0)  # Prepare |10⟩ state
    
    # iSWAP gate
    iswap = np.array([[1, 0, 0, 0],
                      [0, 0, 1j, 0],
                      [0, 1j, 0, 0],
                      [0, 0, 0, 1]], dtype=np.complex128)
    c.unitary(0, 1, matrix=iswap)
    state = c.state()
    
    # iSWAP|10⟩ = i|01⟩
    expected_state = np.array([0, 1j, 0, 0], dtype=np.complex128)
    assert np.allclose(state, expected_state), f"Expected {expected_state}, got {state}"


def test_parameterized_unitary():
    """Test unitary with parameterized gates from kernels library."""
    c = tq.Circuit(1)
    theta = np.pi / 4
    c.unitary(0, matrix=gate_ry(theta))
    state = c.state()
    
    # RY(π/4)|0⟩ = cos(π/8)|0⟩ + sin(π/8)|1⟩
    expected = np.array([np.cos(theta/2), np.sin(theta/2)], dtype=np.complex128)
    assert np.allclose(state, expected), f"Expected {expected}, got {state}"
    
    # Check probabilities
    probs = np.abs(state)**2
    assert np.isclose(np.sum(probs), 1.0), "Probabilities should sum to 1"


def test_unitary_integration_with_standard_gates():
    """Test unitary integration in circuit with standard gates."""
    c = tq.Circuit(2)
    c.h(0)
    c.cx(0, 1)  # Create Bell state
    
    # Apply custom rotation on qubit 1
    custom_rot = np.array([[np.cos(0.1), -1j*np.sin(0.1)],
                           [-1j*np.sin(0.1), np.cos(0.1)]], dtype=np.complex128)
    c.unitary(1, matrix=custom_rot)
    state = c.state()
    
    # Check state is normalized
    assert np.isclose(np.linalg.norm(state), 1.0), "State should be normalized"
    assert state.shape == (4,), f"Expected shape (4,), got {state.shape}"


def test_chaining_multiple_unitaries():
    """Test chaining multiple unitary operations."""
    c = tq.Circuit(2)
    
    # Hadamard gates on both qubits
    h_gate = np.array([[1, 1], [1, -1]], dtype=np.complex128) / np.sqrt(2)
    c.unitary(0, matrix=h_gate)
    c.unitary(1, matrix=h_gate)
    
    # Apply iSWAP
    iswap = np.array([[1, 0, 0, 0],
                      [0, 0, 1j, 0],
                      [0, 1j, 0, 0],
                      [0, 0, 0, 1]], dtype=np.complex128)
    c.unitary(0, 1, matrix=iswap)
    
    state = c.state()
    
    # H⊗H|00⟩ = (|00⟩+|01⟩+|10⟩+|11⟩)/2
    # iSWAP(H⊗H|00⟩) = (|00⟩+i|10⟩+i|01⟩+|11⟩)/2
    expected = np.array([0.5, 0.5j, 0.5j, 0.5], dtype=np.complex128)
    assert np.allclose(state, expected), f"Expected {expected}, got {state}"


def test_unitary_matrix_validation():
    """Test unitary method validates input parameters."""
    c = tq.Circuit(2)
    
    # Test invalid matrix shape for 1-qubit
    with pytest.raises(ValueError, match="Matrix shape.*incompatible"):
        wrong_matrix = np.eye(4)  # 4x4 for 1 qubit
        c.unitary(0, matrix=wrong_matrix)
    
    # Test invalid matrix shape for 2-qubit
    with pytest.raises(ValueError, match="Matrix shape.*incompatible"):
        wrong_matrix = np.eye(2)  # 2x2 for 2 qubits
        c.unitary(0, 1, matrix=wrong_matrix)
    
    # Test invalid qubit index
    with pytest.raises(ValueError, match="Invalid qubit index"):
        c.unitary(5, matrix=np.eye(2))  # Qubit 5 doesn't exist


def test_unitary_preserves_normalization():
    """Test that unitary operations preserve state normalization."""
    c = tq.Circuit(3)
    
    # Apply series of random unitaries
    np.random.seed(42)
    for _ in range(5):
        # Random single-qubit unitary
        q = np.random.randint(0, 3)
        random_u = np.linalg.qr(np.random.randn(2, 2) + 1j*np.random.randn(2, 2))[0]
        c.unitary(q, matrix=random_u)
    
    state = c.state()
    norm = np.linalg.norm(state)
    assert np.isclose(norm, 1.0), f"State norm should be 1.0, got {norm}"


def test_unitary_chem_module_integration():
    """Test the unified apply_kqubit_unitary primitive (libs) that chem's statevector_ops delegates to."""
    from tyxonq.libs.quantum_library.kernels.statevector import apply_kqubit_unitary
    
    # 冗余的 chem 包装已移除，直接验证 libs 统一原语。
    n_qubits = 3
    state = np.zeros(2**n_qubits, dtype=np.complex128)
    state[0] = 1.0  # |000⟩
    
    # Apply Hadamard on qubit 0
    h_matrix = np.array([[1, 1], [1, -1]], dtype=np.complex128) / np.sqrt(2)
    state_out = apply_kqubit_unitary(state, h_matrix, [0], n_qubits)
    
    # In LSB-first ordering (axis 0 = qubit 0):
    # H on qubit 0: |000⟩ → (|000⟩ + |100⟩)/√2
    # Binary: |000⟩ = index 0, |100⟩ = index 4 (100 in binary = 4)
    expected = np.zeros(8, dtype=np.complex128)
    expected[0] = 1/np.sqrt(2)  # |000⟩
    expected[4] = 1/np.sqrt(2)  # |100⟩ (bit 2 set, LSB-first means index 4)
    
    assert np.allclose(state_out, expected), f"Expected {expected}, got {state_out}"


if __name__ == "__main__":
    # Allow running as script for quick testing
    pytest.main([__file__, "-v"])

# Source: test_core_ir.py
# 核心 IR 测试合并：Circuit / Hamiltonian 的构造、字段校验、编辑（compose/remap/
# inverse）、指令与序列化（to_json_str/from_json_str），以及可视化渲染（circuit_to_dot）。






def test_circuit_minimal_fields():
    c = Circuit(num_qubits=2, ops=[("rx", 0, 0.3), ("cx", 0, 1)])
    assert c.num_qubits == 2
    assert len(c.ops) == 2
    assert isinstance(c.metadata, dict)


def test_hamiltonian_terms_container():
    ham = Hamiltonian(terms=[("Z", 0, 1.0), ("ZZ", (0, 1), 0.5)])
    assert hasattr(ham, "terms")
    assert len(ham.terms) == 2


def test_circuit_validates_qubits_and_with_metadata():
    c = Circuit(num_qubits=2, ops=[("h", 0), ("cx", 0, 1)])
    c2 = c.with_metadata(tag="test")
    assert c2.metadata.get("tag") == "test"

    with pytest.raises(ValueError):
        Circuit(num_qubits=1, ops=[("h", 1)])


def test_gate_count_and_summary_and_extended_and_json():
    c = Circuit(num_qubits=2, ops=[("h", 0), ("cx", 0, 1)])
    assert c.gate_count() == 2
    assert c.gate_count(["h"]) == 1
    s = c.gate_summary()
    assert s["h"] == 1 and s["cx"] == 1

    c2 = c.extended([("rz", 1, 0.1)])
    assert c2.gate_count() == 3
    assert c.gate_count() == 2  # no mutation

    js = c2.to_json_str()
    c3 = Circuit.from_json_str(js)
    assert c3.num_qubits == 2
    assert [op[0] for op in c3.ops] == ["h", "cx", "rz"]


def test_compose_and_remap_and_inverse_and_measure_mapping():
    a = Circuit(num_qubits=2, ops=[("h", 0), ("cx", 0, 1)])
    b = Circuit(num_qubits=2, ops=[("rz", 1, 0.5), ("measure_z", 1)])

    c = a.compose(b)  # same size
    assert [op[0] for op in c.ops] == ["h", "cx", "rz", "measure_z"]

    # remap b: logical 0->1, 1->0 onto a (2 qubits)
    c2 = a.compose(b, indices=[1, 0])
    assert ("rz", 0, 0.5) in c2.ops

    # remap explicit
    c3 = c2.remap_qubits({0: 1, 1: 0})
    assert ("rz", 1, 0.5) in c3.ops

    inv = a.inverse()
    assert [op[0] for op in inv.ops] == ["cx", "h"]  # inverse order

    # positional->logical mapping from measures
    circ_m = Circuit(num_qubits=3, ops=[("h", 0), ("measure_z", 2), ("measure_z", 0)])
    plm = circ_m.positional_logical_mapping()
    assert plm == {0: 2, 1: 0}


def test_instruction_add_and_mapping_and_json():
    c = Circuit(num_qubits=3, ops=[("h", 0)])
    c2 = c.add_measure(2).add_measure(0).add_barrier(0, 2).add_reset(1)
    plm = c2.positional_logical_mapping()
    assert plm == {0: 2, 1: 0}

    js = c2.to_json_str()
    c3 = Circuit.from_json_str(js)
    assert c3.instructions[:2] == [("measure", (2,)), ("measure", (0,))]


def test_circuit_to_dot_basic_single_and_two_qubit():
    c = Circuit(num_qubits=2, ops=[
        ("h", 0),
        ("cx", 0, 1),
        ("rz", 1, 0.5),
    ])
    dot = circuit_to_dot(c)
    assert dot.startswith("digraph \"")
    assert "q0" in dot and "q1" in dot
    assert "h" in dot and "cx" in dot and "rz" in dot

# Source: test_core_types.py
# 核心 types / config 测试合并：config 默认值与后端名归一化、core.types.Problem
# 结构，以及 core.errors 的异常继承层级。














def test_defaults_and_supported_backends():
    assert PACKAGE_NAME == "tyxonq"
    assert DEFAULT_COMPLEX_DTYPE_STR in {"complex64", "complex128"}
    assert DEFAULT_REAL_DTYPE_STR in {"float32", "float64"}
    assert "numpy" in SUPPORTED_BACKENDS
    c, r = default_dtypes()
    assert c == DEFAULT_COMPLEX_DTYPE_STR and r == DEFAULT_REAL_DTYPE_STR


def test_normalize_backend_names():
    assert normalize_backend_name("cpu") == "numpy"
    assert normalize_backend_name("torch") == "pytorch"


def test_core_types_problem_and_aliases():
    pb = Problem(kind="hamiltonian", payload={"terms": [("Z", 0, 1.0)]})
    assert pb.kind == "hamiltonian"
    assert normalize_backend_name("pytorch") == "pytorch"
    assert normalize_backend_name("cpu") == "numpy"  # alias for numpy
    assert normalize_backend_name("gpu") == "cupy"  # alias for cupy
    assert normalize_backend_name("numpy(cpu)") == "numpy"
    assert normalize_backend_name("cupy(gpu)") == "cupy"
    assert normalize_backend_name("torch") == "pytorch"


def test_core_errors_hierarchy():
    try:
        raise CompilationError("failed to build comiple_plan")
    except TyxonQError as e:
        assert "failed" in str(e)
    try:
        raise DeviceExecutionError("timeout")
    except TyxonQError as e:
        assert "timeout" in str(e)

# Source: test_measurement.py
# 测量相关测试：中途测量 + 投影 + reset 在 statevector / density_matrix 引擎上的后选择行为。
# （原 measurement 重写分组用例依赖已删除的死脚手架 core.measurements / rewrite.measurement，
#  已随重构移除。）







def test_statevector_mid_measure_and_reset():
    eng = StatevectorEngine()
    # Prepare |+0>, then project qubit 0 to |0>, then reset qubit 1 to |0|
    c = Circuit(num_qubits=2, ops=[("h", 0), ("project_z", 0, 0), ("reset", 1), ("measure_z", 0), ("measure_z", 1)])
    out = eng.run(c)
    # After projection and reset, state is |00>
    assert np.isclose(out["expectations"]["Z0"], 1.0)
    assert np.isclose(out["expectations"]["Z1"], 1.0)


def test_density_matrix_mid_measure_and_reset():
    eng = DensityMatrixEngine()
    # Validate Z before and after projection
    # Before projection, Z0 should be 0.0 for |+>
    c = Circuit(num_qubits=2, ops=[("h", 0), ("measure_z", 0)])
    out0 = eng.run(c)
    assert np.isclose(out0["expectations"]["Z0"], 0.0)

    c2 = Circuit(num_qubits=2, ops=[("h", 0), ("project_z", 0, 1), ("reset", 1), ("measure_z", 0), ("measure_z", 1)])
    out = eng.run(c2)
    # After projection to |1> on qubit 0 and reset qubit 1 to |0>
    assert np.isclose(out["expectations"].get("Z1", 0.0), 1.0)
    assert np.isclose(out["expectations"].get("Z0", 0.0), -1.0)

# Source: test_unitary_cache_copy.py
@pytest.mark.parametrize("operation", ["metadata", "extended"])
def test_copy_preserves_custom_unitary_state(operation):
    circuit = Circuit(2)
    circuit.h(0)
    matrix = np.diag([1.0, 1.0j, -1.0, -1.0j])
    circuit.unitary(0, 1, matrix=matrix)
    copied = (
        circuit.with_metadata(label="copy")
        if operation == "metadata"
        else circuit.extended([])
    )
    np.testing.assert_allclose(copied.state(), circuit.state(), atol=1e-12)
    assert copied._unitary_cache is not circuit._unitary_cache
