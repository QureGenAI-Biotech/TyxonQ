"""Merged subsystem tests; test cases and assertions retain their original semantics."""

from __future__ import annotations

import numpy as np
from tyxonq.postprocessing.noise_analysis import apply_bitflip_counts, apply_depolarizing_counts
from tyxonq.postprocessing.readout import ReadoutMit
from tyxonq.postprocessing.metrics import normalized_count, kl_divergence, expectation
from tyxonq.postprocessing.io import counts_to_csv, csv_to_counts
from tyxonq.libs.quantum_library.kernels.quantum_info import taylorlnm, truncated_free_energy, reduced_wavefunction
from tyxonq.postprocessing.error_mitigation import apply_zne, apply_dd, apply_rc
from tyxonq.postprocessing.classical_shadows import random_pauli_basis, estimate_z_from_counts, random_pauli_bases, bitstrings_to_bits, estimate_expectation_pauli_product

# Source: test_postprocessing_adapters.py
# postprocessing 适配器测试合并：counts 层面的噪声注入（bitflip/depolarizing）与
# 读出误差缓解（ReadoutMit 的 inverse/square 两种反演方法）。








def test_apply_bitflip_counts_simple():
    counts = {"0": 80, "1": 20}
    out = apply_bitflip_counts(counts, p=0.1)
    # Expect probability mass move between 0 and 1
    assert abs(sum(out.values()) - sum(counts.values())) < 1e-9
    assert out["0"] > out["1"]


def test_apply_depolarizing_counts_simple():
    counts = {"00": 50, "01": 0, "10": 0, "11": 50}
    out = apply_depolarizing_counts(counts, p=0.2)
    assert abs(sum(out.values()) - sum(counts.values())) < 1e-9
    # With depolarizing, probability mass spreads more uniformly
    assert out["01"] > 0 and out["10"] > 0


def test_readout_mit_basic_inverse_and_square():
    # Calibration: single qubit with small asymmetry
    mit = ReadoutMit()
    mit.set_single_qubit_cals({0: np.array([[0.95, 0.1], [0.05, 0.9]])})

    # True counts: |0> occurs 80 times, |1> occurs 20 times
    true_counts = {"0": 80, "1": 20}

    # Simulate measurement noise: p_meas = A @ p_true
    p_true = np.array([0.8, 0.2])
    A = mit.single_qubit_cals[0]
    p_meas = A @ p_true
    # Ensure p_meas is numpy array to avoid issues with Tensor.__round__
    p_meas = np.asarray(p_meas, dtype=float)
    meas_counts = {"0": int(np.round(p_meas[0] * 100)), "1": int(np.round(p_meas[1] * 100))}

    inv_counts = mit.apply_readout_mitigation(meas_counts, method="inverse")
    assert sum(inv_counts.values()) == 100
    # Expect roughly close to original split
    assert inv_counts.get("0", 0) > inv_counts.get("1", 0)

    sq_counts = mit.apply_readout_mitigation(meas_counts, method="square")
    assert sum(sq_counts.values()) == 100

# Source: test_postprocessing_metrics.py
# postprocessing 指标测试合并：counts 归一化/KL 散度/期望值与 CSV 往返（postprocessing.
# metrics + io），以及量子信息 kernel（quantum_info 的截断自由能与约化波函数投影）。













def test_metrics_and_io_roundtrip():
    counts = {"00": 60, "01": 20, "10": 15, "11": 5}
    norm = normalized_count(counts)
    assert abs(sum(norm.values()) - 1.0) < 1e-12
    kl = kl_divergence(counts, counts)
    assert abs(kl) < 1e-12
    expz0 = expectation(counts, z=[0])
    assert -1.0 <= expz0 <= 1.0

    csv = counts_to_csv(counts)
    rec = csv_to_counts(csv)
    assert rec == counts


def test_taylorlnm_small_matrix_and_truncated_free_energy():
    # rho diagonal pure |0>
    rho = np.array([[1.0, 0.0], [0.0, 0.0]], dtype=np.complex128)
    h = np.array([[-1.0, 0.0], [0.0, 1.0]], dtype=np.complex128)
    # truncated free energy should be close to energy term for small k
    F = truncated_free_energy(rho, h, beta=1.0, k=2)
    # Energy is -1.0, truncated entropy approx >= 0 so F <= -1.0 approximately
    assert F <= -0.999999 + 1e-6


def test_reduced_wavefunction_simple_projection():
    # |psi> = |00> + |11> normalized
    psi = (1.0 / np.sqrt(2.0)) * np.array([1, 0, 0, 1], dtype=np.complex128)
    # project qubit 1 (LSB) to 0, remaining ket should be |0>
    out = reduced_wavefunction(psi, cut=[1], measure=[0])
    # remaining qubit is MSB; amplitude should be [1, 0] up to norm
    out = out / np.linalg.norm(out)
    np.testing.assert_allclose(out, np.array([1.0, 0.0], dtype=np.complex128))

# Source: test_postprocessing_qem.py
def test_apply_zne_minimal_average():
    class Dummy:
        pass

    circ = Dummy()

    def exec_numeric(c):
        assert c is circ
        return 0.5

    val = apply_zne(circ, exec_numeric, factory=None, num_to_average=5)
    assert abs(val - 0.5) < 1e-12


def test_apply_dd_average_counts_and_numeric():
    class Dummy:
        pass

    circ = Dummy()

    def exec_counts(c):
        assert c is circ
        return {"0": 2, "1": 4}

    out_counts = apply_dd(circ, exec_counts, rule=None, num_trials=2, iscount=True)
    # average of identical dicts equals itself
    assert out_counts == {"0": 2.0, "1": 4.0}

    def exec_numeric(c):
        assert c is circ
        return 1.0

    out_num = apply_dd(circ, exec_numeric, rule=None, num_trials=3, iscount=False)
    assert abs(out_num - 1.0) < 1e-12


def test_apply_rc_average_and_circuit_list():
    class Dummy:
        pass

    circ = Dummy()

    def exec_numeric(c):
        assert c is circ
        return 2.0

    val, clist = apply_rc(circ, exec_numeric, num_to_average=4, iscount=False)
    assert abs(val - 2.0) < 1e-12
    assert len(clist) == 4

# Source: test_postprocessing_shadows.py
def test_random_pauli_basis_len_and_values():
    b = random_pauli_basis(4, seed=42)
    assert len(b) == 4
    for x in b:
        assert x in {"X", "Y", "Z"}


def test_estimate_z_from_counts_simple():
    counts = {"0": 75, "1": 25}
    z = estimate_z_from_counts(counts, 0)
    assert abs(z - 0.5) < 1e-12


def test_shadows_end_to_end_pauli_product_estimation():
    num_qubits = 2
    bases = [["Z", "Z"], ["Z", "Z"], ["Z", "Z"], ["Z", "Z"]]
    # outcomes for |Φ+> measured in Z: half 00, half 11
    outcomes = [[0, 0], [1, 1], [0, 0], [1, 1]]
    pauli = {0: "Z", 1: "Z"}
    est = estimate_expectation_pauli_product(num_qubits, pauli, bases, outcomes)
    # Expectation of Z⊗Z for |Φ+> is +1
    assert abs(est - 1.0) < 1e-12
