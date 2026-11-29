"""Merged subsystem tests; test cases and assertions retain their original semantics."""

from __future__ import annotations

import warnings
import numpy as np
import pytest
from tyxonq.numerics import get_backend
from tyxonq.libs.quantum_library.kernels.gates import gate_h, gate_rx, gate_ry, gate_phase, gate_cx_rank4, gate_cx_4x4, gate_cz_4x4, gate_rxx, gate_ryy, gate_rzz, build_controlled_unitary
from tyxonq.libs.quantum_library.kernels.statevector import init_statevector, apply_1q_statevector, apply_2q_statevector, expect_z_statevector
from tyxonq.libs.quantum_library.kernels.matrix_product_state import MPSState, init_product_state, apply_1q, apply_2q, to_statevector, bond_dims
from tyxonq.libs.quantum_library.kernels.density_matrix import apply_kraus_density
from tyxonq.devices.simulators.noise.channels import depolarizing, amplitude_damping, phase_damping, pauli_channel
from tyxonq.core.ir import Circuit
from tyxonq.devices.simulators.statevector import StatevectorEngine
from tyxonq.devices.simulators.density_matrix import DensityMatrixEngine
from tyxonq.devices.simulators.matrix_product_state import MatrixProductStateEngine
from tyxonq.devices.simulators.statevector.engine import StatevectorEngine

# Source: test_devices_simulators.py
# devices.simulators 底层 kernel 测试合并：statevector 门应用与 Bell 态期望、
# 两量子位旋转/受控构造、compressed MPS 构建与 bond 维度、以及噪声通道
# （depolarizing/amplitude_damping/phase_damping/pauli）作用于密度矩阵的 Kraus 应用。












































def _dm0():
    rho = np.zeros((2, 2), dtype=np.complex128)
    rho[0, 0] = 1.0
    return rho


def test_bell_state_construction_and_expectations():
    n = 2
    backend = get_backend("numpy")
    psi = init_statevector(n)
    psi = apply_1q_statevector(backend, psi, gate_h(), 0, n)
    psi = apply_2q_statevector(backend, psi, gate_cx_rank4(), 0, 1, n)
    # Bell state |Phi+> should have Z expectation 0 on each qubit
    ez0 = expect_z_statevector(psi, 0, n)
    ez1 = expect_z_statevector(psi, 1, n)
    assert abs(ez0) < 1e-12
    assert abs(ez1) < 1e-12
    # State norm ~ 1
    norm = float(np.vdot(psi, psi).real)
    assert abs(norm - 1.0) < 1e-12


def test_ry_phase_and_cz_on_bell_like():
    backend = get_backend(None)
    n = 2
    psi = init_statevector(n)
    # Prepare |+0>
    psi = apply_1q_statevector(backend, psi, gate_h(), 0, n)
    # Rotate Y on qubit 1 by pi/2 to |+i> style
    psi = apply_1q_statevector(backend, psi, gate_ry(np.pi/2), 1, n)
    # Controlled-Z
    psi = apply_2q_statevector(backend, psi, gate_cz_4x4(), 0, 1, n)
    # Phase on target
    psi = apply_1q_statevector(backend, psi, gate_phase(np.pi/2), 1, n)

    # Just sanity: norm and shape
    assert psi.shape == (4,)
    assert np.isclose(np.vdot(psi, psi).real, 1.0)


def test_two_qubit_rotations_and_multi_control():
    n = 2
    backend = get_backend(None)
    psi = init_statevector(n)
    # Apply exp(-i pi/2 Z.Z) = i*Z.Z up to global phase
    psi = apply_2q_statevector(backend, psi, gate_rzz(np.pi), 0, 1, n)
    # Global phase ignored: still normalized
    assert np.isclose(np.vdot(psi, psi).real, 1.0)

    # Build a controlled-X with 1 control (i.e., CNOT) via generic builder and compare
    CX_generic = build_controlled_unitary(gate_x := np.array([[0,1],[1,0]], dtype=np.complex128), 1)
    psi2 = init_statevector(n)
    psi2 = apply_2q_statevector(backend, psi2, CX_generic, 0, 1, n)
    psi3 = init_statevector(n)
    psi3 = apply_2q_statevector(backend, psi3, gate_cx_4x4(), 0, 1, n)
    assert np.allclose(psi2, psi3)


def test_mps_builds_bell_state_and_matches_full_state():
    n = 2
    mps = init_product_state(n)
    apply_1q(mps, gate_h(), 0)
    apply_2q(mps, gate_cx_rank4(), 0, 1)
    psi = to_statevector(mps)
    # Expected Bell |Phi+> = (|00> + |11>)/sqrt(2)
    expected = (1.0 / np.sqrt(2.0)) * np.array([1, 0, 0, 1], dtype=np.complex128)
    # Global phase insensitive check
    phase = psi[0] / expected[0]
    np.testing.assert_allclose(psi, phase * expected, rtol=0, atol=1e-10)


def test_mps_non_nearest_neighbor_via_swaps_and_bond_dims():
    n = 3
    mps = init_product_state(n)
    apply_1q(mps, gate_h(), 0)
    # Apply CX between qubits 0 and 2 (requires routing)
    apply_2q(mps, gate_cx_rank4(), 0, 2)
    psi = to_statevector(mps)
    # Expected state (|000> + |011>)/sqrt(2) after H on 0 and CX(0->2) then CX(0->1)
    # Here we only applied CX(0->2) so expected entanglement between 0 and 2
    # Norm check only
    norm = float(np.vdot(psi, psi).real)
    assert abs(norm - 1.0) < 1e-10
    dims = bond_dims(mps)
    assert all(Dl >= 1 and Dr >= 1 for Dl, Dr in dims)


def test_depolarizing_channel_preserves_trace():
    rho = _dm0()
    K = depolarizing(0.2)
    out = apply_kraus_density(rho, K, qubit=0, num_qubits=1)
    tr = np.trace(out)
    assert abs(tr - 1.0) < 1e-12


def test_amplitude_damping_relaxes_excited_pop():
    rho = np.zeros((2, 2), dtype=np.complex128)
    rho[1, 1] = 1.0
    K = amplitude_damping(0.5)
    out = apply_kraus_density(rho, K, qubit=0, num_qubits=1)
    # population should move towards |0>
    assert out[0, 0].real > 0.0


def test_phase_damping_kills_coherences():
    rho = np.array([[0.5, 0.5], [0.5, 0.5]], dtype=np.complex128)
    K = phase_damping(1.0)
    out = apply_kraus_density(rho, K, qubit=0, num_qubits=1)
    assert abs(out[0, 1]) < 1e-12 and abs(out[1, 0]) < 1e-12


def test_pauli_channel_probabilities_valid():
    K = pauli_channel(0.1, 0.2, 0.3)
    # sqrt weights should be non-negative and combine with identity weight
    assert len(K) == 4


def test_zero_shots_hardware_coercion_warns(monkeypatch):
    from tyxonq.devices import base as device_base

    calls = []

    class Driver:
        def run(self, device, token, **kwargs):
            calls.append(kwargs)
            return object()

    monkeypatch.setattr(device_base, "resolve_driver", lambda *args: Driver())
    with pytest.warns(UserWarning, match="shots=1"):
        device_base.run(
            provider="lqcloud", device="mock", source="qasm", shots=0, token="x"
        )
    assert calls[-1]["shots"] == 1

    for provider in ("simulator", "local"):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            device_base.run(
                provider=provider, device="statevector", source="qasm",
                shots=0, token="x",
            )
        assert not caught
        assert calls[-1]["shots"] == 0

# Source: test_simulators_e2e.py
# 模拟器端到端测试：Statevector / DensityMatrix / MatrixProductState 三种引擎直接
# engine.run 驱动的期望值物理断言、MPS 的 max_bond 截断选项、采样档 counts，以及各引擎
# 的最小 smoke 校验。（原经 schedule/device_job_plan 的骨架链已随重构删除。）











def _smoke(engine_cls):
    dev = engine_cls()
    circ = Circuit(num_qubits=1, ops=[("measure_z", 0)])
    # 解析档（shots=0）直接返回期望值；替代原 schedule/device_job_plan 骨架链
    out = dev.run(circ, shots=0)
    assert "expectations" in out and "metadata" in out


def test_density_matrix_engine_end_to_end_expectation():
    eng = DensityMatrixEngine()
    circ = Circuit(num_qubits=1, ops=[("h", 0), ("rz", 0, 0.0), ("measure_z", 0)])
    out = eng.run(circ, shots=0)
    # exact Z expectation after H is 0.0; allow small tol
    assert abs(out["expectations"].get("Z0", 0.0)) <= 1e-12


def test_compressed_state_engine_end_to_end_minimal():
    eng = MatrixProductStateEngine()
    circ = Circuit(num_qubits=2, ops=[("h", 0), ("cx", 0, 1), ("measure_z", 1)])
    out = eng.run(circ, shots=0)
    # Bell state's Z on qubit 1 expectation is 0
    assert abs(out["expectations"].get("Z1", 0.0)) <= 1e-12


def test_compressed_state_engine_max_bond_option_smoke():
    eng = MatrixProductStateEngine(max_bond=1)
    circ = Circuit(num_qubits=3, ops=[("h", 0), ("cx", 0, 1), ("cx", 1, 2), ("measure_z", 2)])
    out = eng.run(circ, shots=0)
    assert "expectations" in out and "metadata" in out


def test_mps_engine_backend_overrides_global_backend():
    torch = pytest.importorskip("torch")
    from tyxonq.libs.quantum_library.kernels.matrix_product_state import to_statevector
    from tyxonq.numerics import get_backend, use_backend

    circ = Circuit(num_qubits=3, ops=[("h", 0), ("cx", 0, 1), ("rx", 1, 0.2), ("cx", 1, 2)])
    with use_backend(get_backend("numpy")):
        reference_engine = MatrixProductStateEngine(backend_name="numpy")
        torch_engine = MatrixProductStateEngine(backend_name="pytorch")
        reference = to_statevector(reference_engine.state(circ), backend=reference_engine.backend)
        actual_mps = torch_engine.state(circ)
        actual = torch_engine.backend.to_numpy(to_statevector(actual_mps, backend=torch_engine.backend))

    assert all(torch.is_tensor(tensor) for tensor in actual_mps.tensors)
    np.testing.assert_allclose(actual, reference, atol=1e-12, rtol=0)


def test_mps_svd_failure_is_not_silently_moved_to_numpy(monkeypatch):
    pytest.importorskip("torch")
    from tyxonq.numerics import get_backend

    backend = get_backend("pytorch")

    def fail_svd(*args, **kwargs):
        raise RuntimeError("SVD failure sentinel")

    monkeypatch.setattr(backend, "svd", fail_svd)
    eng = MatrixProductStateEngine(backend=backend)
    circ = Circuit(num_qubits=2, ops=[("h", 0), ("cx", 0, 1)])
    with pytest.raises(RuntimeError, match="SVD failure sentinel"):
        eng.state(circ)


def test_statevector_simulator_minimal_end_to_end():
    sim = StatevectorEngine()
    circ = Circuit(num_qubits=2, ops=[("h", 0), ("cx", 0, 1), ("measure_z", 1)])
    out = sim.run(circ, shots=0)
    # Bell state |00>+|11| / sqrt(2) => Z on qubit 1 has expectation 0.0
    assert out["expectations"].get("Z1", 0.0) == 0.0


def test_statevector_sampling_counts_sum_to_shots():
    # 采样档（shots>0）返回 counts（result），总数应等于 shots；保留原骨架链的 shot 覆盖
    sim = StatevectorEngine()
    circ = Circuit(num_qubits=2, ops=[("h", 0), ("cx", 0, 1), ("measure_z", 0), ("measure_z", 1)])
    out = sim.run(circ, shots=64)
    assert sum(out["result"].values()) == 64


def test_statevector_engine_smoke():
    _smoke(StatevectorEngine)


def test_density_matrix_engine_smoke():
    _smoke(DensityMatrixEngine)


def test_matrix_product_state_engine_smoke():
    _smoke(MatrixProductStateEngine)

# Source: test_statevector_engine_probs.py
def test_wavefunction_engine_state_prob_amp_sampling():
    eng = StatevectorEngine()
    # |+> on qubit 0, |0> on qubit 1
    c = Circuit(num_qubits=2, ops=[("h", 0)])

    s = eng.state(c)
    assert s.shape == (4,)
    p = eng.probability(c)
    # probabilities: 00 and 10 each 0.5 in big-endian indexing -> states 0 and 2
    assert np.isclose(np.sum(p), 1.0)
    assert np.isclose(p[0] + p[2], 1.0)

    a00 = eng.amplitude(c, "00")
    a10 = eng.amplitude(c, "10")
    a01 = eng.amplitude(c, "01")
    assert np.isclose(abs(a00) ** 2 + abs(a10) ** 2 + abs(a01) ** 2 + abs(eng.amplitude(c, "11")) ** 2, 1.0)
    assert np.isclose(abs(a01), 0.0)

    bits, prob = eng.perfect_sampling(c)
    assert bits in ("00", "10")
    assert 0.0 <= prob <= 1.0


def test_state_cry_not_silently_dropped():
    """回归：state() 分发曾缺 "cry" 分支，cry 被静默跳过（run() 正常），
    导致 UCC 门级单激发块在 shots=0 解析档退化为恒等算符。
    最小判据：|01> 上 cry(ctrl=1, tgt=0, pi/2) 应得 (|01>+|11>)/sqrt(2)。"""
    eng = StatevectorEngine()
    c = Circuit(num_qubits=2, ops=[("x", 1), ("cry", 1, 0, np.pi / 2)])
    s = np.asarray(eng.state(c)).reshape(-1)
    np.testing.assert_allclose(s, [0, 1 / np.sqrt(2), 0, 1 / np.sqrt(2)], atol=1e-12)


def test_state_dispatch_matches_dense_kron_simulation():
    """state() 分发循环 vs 独立的 numpy kron 稠密模拟逐门对照。

    背景：state() 与 run() 各自维护一套 op 分发，两者不同步时未知 op
    会被静默跳过（cry 曾因此丢失）。本测试用与引擎内部完全无关的
    kron 嵌入独立复算末态，拦截任何“分发缺分支”类回归。
    只用小端相邻比特对 (q, q+1)，kron 嵌入无需置换。
    """
    eng = StatevectorEngine()
    n = 3
    ops = [
        ("x", 2), ("h", 0),
        ("cry", 0, 1, 0.7), ("cx", 1, 2), ("ry", 2, 1.1),
        ("cz", 0, 1), ("cry", 1, 2, -0.9), ("rz", 0, 0.3), ("rx", 1, -0.4),
    ]

    # 独立矩阵定义（control 为高位，与库约定一致但实现无关）
    I2 = np.eye(2, dtype=complex)
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    H = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)

    def rot(pauli, theta):
        return np.cos(theta / 2) * I2 - 1j * np.sin(theta / 2) * pauli

    Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    Z = np.array([[1, 0], [0, -1]], dtype=complex)
    CX = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=complex)
    CZ = np.diag([1, 1, 1, -1]).astype(complex)

    def cry4(theta):
        c, s = np.cos(theta / 2), np.sin(theta / 2)
        return np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, c, -s], [0, 0, s, c]], dtype=complex)

    def embed(mat, q, k):
        """k 比特门嵌入 n 比特全空间（big-endian，wire0 为最高位）。"""
        left = np.eye(2 ** q, dtype=complex)
        right = np.eye(2 ** (n - q - k), dtype=complex)
        return np.kron(left, np.kron(mat, right))

    psi = np.zeros(2 ** n, dtype=complex)
    psi[0] = 1.0
    for op in ops:
        name = op[0]
        if name == "x":
            psi = embed(X, op[1], 1) @ psi
        elif name == "h":
            psi = embed(H, op[1], 1) @ psi
        elif name == "ry":
            psi = embed(rot(Y, op[2]), op[1], 1) @ psi
        elif name == "rz":
            psi = embed(rot(Z, op[2]), op[1], 1) @ psi
        elif name == "rx":
            psi = embed(rot(X, op[2]), op[1], 1) @ psi
        elif name == "cx":
            psi = embed(CX, op[1], 2) @ psi
        elif name == "cz":
            psi = embed(CZ, op[1], 2) @ psi
        elif name == "cry":
            psi = embed(cry4(op[3]), op[1], 2) @ psi
        else:
            raise AssertionError(f"test bug: unhandled op {name}")

    c = Circuit(num_qubits=n, ops=ops)
    s = np.asarray(eng.state(c)).reshape(-1)
    np.testing.assert_allclose(s, psi, atol=1e-12)
