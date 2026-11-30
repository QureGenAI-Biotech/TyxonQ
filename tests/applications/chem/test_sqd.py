"""Merged subsystem tests; test cases and assertions retain their original semantics."""

from __future__ import annotations

import numpy as np
import pytest
from tyxonq.applications.chem.algorithms.lucj import LUCJ
from tyxonq.applications.chem.algorithms.sqd import bitstring_matrix_to_integers, recover_configurations, reverse_bitstring_halves, samples_to_arrays
from openfermion import get_sparse_operator
from scipy.linalg import expm
from tyxonq.applications.chem.algorithms.skqd import CircuitRecord, SKQDEnsemble, prepare_slater_reference, build_trotter_krylov_circuits, merge_skqd_samples, sample_statevector_ensemble, postprocess_skqd
from tyxonq.applications.chem.chem_libs.fermionic_operators import electronic_fermion_operator
from tyxonq.core.ir.circuit import Circuit
from tyxonq.applications.chem.algorithms.skqd import group_fermionic_hamiltonian, build_sqdrift_circuits, rotate_integrals, build_local_natural_orbitals, fit_gaussian_evolution, optimize_mode_order, correlations_from_rdms
from tyxonq.applications.chem.algorithms.skqd.gaussian import _network_and_gradient
from tyxonq.applications.chem.algorithms.sqd import expand_determinants, solve_determinant_subspace, solve_expanded_subspace
from pyscf import ao2mo, gto, mcscf, scf
from pyscf.fci import cistring, direct_spin1, direct_uhf, selected_ci, spin_op
from tyxonq.applications.chem.algorithms.sqd import SCIResult, SCIState, bitstring_matrix_to_integers, counts_to_arrays, enlarge_batch_from_single_excitations, postselect_by_hamming_right_and_left, recover_configurations, reverse_bitstring_halves, run_sqd_fermion, samples_to_arrays, solve_sci, spin_square_from_rdms, subsample
from tyxonq.applications.chem.algorithms.sqd.selected_ci_uhf import contract_2e_uhf, make_hdiag_uhf
from math import comb
from dataclasses import replace
from unittest.mock import patch
from pyscf import gto, scf
from pyscf.fci import cistring
from tyxonq.applications.chem.algorithms.ewf import EWF, SolverResult, fragment_wf_correlation_energy, intermediate_normalized_cisd
from tyxonq.applications.chem.algorithms.ewf.types import Cluster
from tyxonq.applications.chem.algorithms.sqd import SCIState, SCIResult, sci_result_to_solver_result, sci_state_to_cisd, solve_sci
from pyscf.fci import cistring, selected_ci
from tyxonq.applications.chem.algorithms.sqd.gpu.rdm_factorized import spin_rdms, spin_sum
from types import SimpleNamespace
from tyxonq.applications.chem.algorithms import sqd
from tyxonq.applications.chem.algorithms.sqd import pcm
from itertools import combinations
from pyscf import gto, scf, mcscf
from tyxonq.applications.chem.algorithms.sqd import as_pyscf_solver, lucj_sampler, reverse_bitstring_halves
from pyscf.fci import cistring, spin_op
from tyxonq.applications.chem.algorithms.sqd.gpu.spin_target import _spin_blocks, full_spin_residual

# Source: test_lucj_sqd_closed_shell.py
def test_lucj_raw_bitstring_is_converted_to_sqd_determinants():
    """CAS(4e,4o) 的 HF 样本应映射到 alpha/beta determinant 3。"""
    raw_hf = "11001100"
    sqd_hf = reverse_bitstring_halves(raw_hf)
    bitstrings, probabilities = samples_to_arrays({sqd_hf: 1})

    assert sqd_hf == "00110011"
    assert reverse_bitstring_halves(sqd_hf) == raw_hf
    np.testing.assert_allclose(probabilities, [1.0])
    np.testing.assert_array_equal(
        bitstring_matrix_to_integers(bitstrings[:, :4]),
        [3],
    )
    np.testing.assert_array_equal(
        bitstring_matrix_to_integers(bitstrings[:, 4:]),
        [3],
    )

    with pytest.raises(ValueError, match="even"):
        reverse_bitstring_halves("101")
    with pytest.raises(ValueError, match="only '0' and '1'"):
        reverse_bitstring_halves("10x0")


@pytest.mark.parametrize(
    ("bitstrings", "occupancies"),
    [
        (np.ones((1, 4), dtype=bool), (np.ones(2), np.ones(2))),
        (np.zeros((1, 4), dtype=bool), (np.zeros(2), np.zeros(2))),
    ],
)
def test_recovery_uses_uniform_fallback_for_zero_flip_weights(bitstrings, occupancies):
    """严格 0/1 占据下也必须把两个自旋半区修到目标粒子数。"""
    recovered, probabilities = recover_configurations(
        bitstrings,
        np.array([1.0]),
        avg_occupancies=occupancies,
        num_elec_a=1,
        num_elec_b=1,
        rand_seed=7,
    )

    np.testing.assert_array_equal(np.sum(recovered[:, :2], axis=1), [1])
    np.testing.assert_array_equal(np.sum(recovered[:, 2:], axis=1), [1])
    np.testing.assert_allclose(probabilities, [1.0])


def test_recovery_uses_only_eligible_flip_weights():
    """非候选 bit 有权重时，候选权重全零仍应使用均匀回退。"""
    recovered, probabilities = recover_configurations(
        np.array([[True, True, False, True, True, False]], dtype=bool),
        np.array([1.0]),
        avg_occupancies=(np.ones(3), np.ones(3)),
        num_elec_a=1,
        num_elec_b=1,
        rand_seed=7,
    )

    np.testing.assert_array_equal(np.sum(recovered[:, :3], axis=1), [1])
    np.testing.assert_array_equal(np.sum(recovered[:, 3:], axis=1), [1])
    np.testing.assert_allclose(probabilities, [1.0])


def test_lucj_metadata_includes_the_appended_final_rotation_shape():
    """线路实际包含 final rotation 时，metadata 必须报告对应参数 shape。"""
    params = {
        "orbital_rotations": np.eye(2, dtype=complex)[None, :, :],
        "diag_coulomb_mats": np.zeros((1, 2, 2, 2), dtype=float),
        "final_orbital_rotation": np.array(
            [[np.cos(0.2), -np.sin(0.2)], [np.sin(0.2), np.cos(0.2)]],
            dtype=complex,
        ),
    }

    circuit = LUCJ(2, 2, 1, "square").get_circuit(params)
    metadata = circuit.metadata["lucj"]

    assert metadata["has_final_orbital_rotation"] is True
    assert metadata["parameter_shapes"]["final_orbital_rotation"] == (2, 2)
    assert any(
        operation["block"] == "final_orbital_rotation"
        for operation in metadata["logical_ops"]
    )

# Source: test_skqd.py
def model(n=2):
    """两个相互耦合轨道，其中一个存在 onsite 相互作用。"""
    h = np.diag(np.linspace(-0.8, 0.6, n))
    for i in range(n - 1):
        h[i, i + 1] = h[i + 1, i] = -0.7
    g = np.zeros((n,) * 4)
    g[0, 0, 0, 0] = 1.9
    return h, g


def state(circuit):
    return np.asarray(circuit.state(engine="statevector", backend="numpy", form="numpy"))


def aligned_error(actual, expected):
    """消去允许的整体相位，保留所有相对相位误差。"""
    overlap = np.vdot(expected, actual)
    return np.linalg.norm(actual - expected * (overlap / abs(overlap)))


def test_reference_and_trotter_against_expm():
    h, g = model()
    initial = prepare_slater_reference(2, (1, 1))
    psi0 = state(initial)
    assert np.argmax(abs(psi0)) == int("1010", 2)
    hmat = get_sparse_operator(electronic_fermion_operator(h, g), n_qubits=4).toarray()
    dt = 0.3
    exact = expm(-1j * dt * hmat) @ psi0
    errors = []
    for substeps in (1, 2, 4):
        batch = build_trotter_krylov_circuits(h, g, 2, (1, 1), time_step=dt,
                                            krylov_indices=[0, 1], trotter_substeps=substeps)
        assert aligned_error(state(batch.circuits[0]), psi0) < 1e-12
        errors.append(aligned_error(state(batch.circuits[1]), exact))
    assert 3.8 < errors[0] / errors[1] < 4.2
    assert 3.8 < errors[1] / errors[2] < 4.2
    assert len(initial.ops) == 2


def test_mapping_before_merge():
    # old q0 和 q2 占据；不同线路拥有不同的模式和测量顺序。
    a = CircuitRecord("a", 0, 0, mode_permutation=(0, 1, 2, 3), measurement_map=(0, 1, 2, 3))
    b = CircuitRecord("b", 1, 1, mode_permutation=(2, 0, 3, 1), measurement_map=(3, None, 1, 0, 2))
    batch = SKQDEnsemble([Circuit(4), Circuit(4)], [a, b], 2, (1, 1), "test")
    assert merge_skqd_samples({"a": {"0101": 2}, "b": {"10001": 5}}, batch) == {"0101": 7}
    b.basis_id = "rotated"
    with pytest.raises(ValueError, match="different orbital bases"):
        merge_skqd_samples({"a": {"0101": 2}, "b": {"10001": 5}}, batch)


def test_sqd_closed_loop_energy_offset():
    h, g = model()
    ensemble = build_trotter_krylov_circuits(h, g, 2, (1, 1), time_step=0.3)
    samples = sample_statevector_ensemble(ensemble, shots=300, seed=12)
    result = postprocess_skqd(h, g, samples, ensemble, samples_per_batch=100,
                             max_iterations=2, energy_offset=1.23)
    from pyscf.fci import direct_spin1
    energy, _ = direct_spin1.kernel(h, g, 2, (1, 1))
    assert result.energy == pytest.approx(energy, abs=1e-10)
    assert result.total_energy == pytest.approx(energy + 1.23, abs=1e-10)
    r = result.sci_result
    recomputed = np.einsum("pq,qp", h, r.rdm1) + 0.5 * np.einsum("pqrs,pqrs", g, r.rdm2)
    assert recomputed == pytest.approx(result.energy, abs=1e-10)
    assert result.statistics["shots"] == 8 * 300


def random_integrals(n, seed=43):
    """独立生成实数 eightfold 积分，不仅覆盖 onsite 特例。"""
    from pyscf import ao2mo
    rng = np.random.default_rng(seed)
    h = rng.normal(size=(n, n))
    pair = n * (n + 1) // 2
    g = rng.normal(size=(pair, pair))
    return (h + h.T) / 2, ao2mo.restore(1, (g + g.T) / 2, n)


def sector_determinants(n, nelec):
    from pyscf.fci import cistring
    return tuple(sorted(int(a) + (int(b) << n)
                        for a in cistring.make_strings(range(n), nelec[0])
                        for b in cistring.make_strings(range(n), nelec[1])))


@pytest.mark.parametrize("n,nelec", [(2, (1, 1)), (3, (2, 1)), (4, (2, 2))])
def test_groups_and_strict_solver_against_pyscf(n, nelec):
    from openfermion import FermionOperator
    from pyscf.fci import direct_spin1, cistring
    h, g = random_integrals(n)
    groups = group_fermionic_hamiltonian(h, g)
    restored = sum((item.weight * item.operator for item in groups), FermionOperator())
    delta = get_sparse_operator(restored - electronic_fermion_operator(h, g), n_qubits=2 * n)
    assert not delta.nnz or np.max(abs(delta.data)) < 1e-10
    # 全固定电子数空间验证能量，与 PySCF 独立积分路径对照。
    dets = sector_determinants(n, nelec)
    result = solve_determinant_subspace(h, g, dets, n, nelec)
    exact, _ = direct_spin1.kernel(h, g, n, nelec)
    assert result.energy == pytest.approx(exact, abs=1e-9)
    assert result.residual_norm < 1e-8
    alpha = {int(x): i for i, x in enumerate(cistring.make_strings(range(n), nelec[0]))}
    beta = {int(x): i for i, x in enumerate(cistring.make_strings(range(n), nelec[1]))}
    ci = np.zeros((len(alpha), len(beta)))
    for determinant, coefficient in zip(result.determinants, result.amplitudes):
        ci[alpha[determinant & ((1 << n) - 1)], beta[determinant >> n]] = coefficient
    one, two = direct_spin1.make_rdm12s(ci, n, nelec)
    for actual, expected in zip(result.rdm1s + result.rdm2s, tuple(one) + tuple(two)):
        np.testing.assert_allclose(actual, expected, atol=1e-10)
    recomputed = np.einsum("pq,qp", h, result.rdm1) + 0.5 * np.einsum("pqrs,pqrs", g, result.rdm2)
    assert recomputed == pytest.approx(result.energy, abs=1e-9)
    corr = correlations_from_rdms(result.rdm1s, result.rdm2s)
    assert corr["density"].sum() == pytest.approx(sum(nelec) ** 2, abs=1e-10)
    assert corr["spin_dot"].sum() == pytest.approx(result.spin_square(), abs=1e-10)


def test_qdrift_native_sequence_and_number_conservation():
    h, g = random_integrals(3)
    kwargs = dict(time_step=0.08, krylov_indices=[1, 2], num_sampled_groups=5,
                  num_randomizations=2, seed=61)
    ensemble = build_sqdrift_circuits(h, g, 3, (2, 1), **kwargs)
    replay = build_sqdrift_circuits(h, g, 3, (2, 1), **kwargs)
    groups = group_fermionic_hamiltonian(h, g)
    initial = state(prepare_slater_reference(3, (2, 1)))
    allowed = [int(format(d, "06b")[::-1], 2) for d in sector_determinants(3, (2, 1))]
    for circuit, record, repeated in zip(ensemble.circuits, ensemble.records, replay.records):
        assert record.sampled_group_ids == repeated.sampled_group_ids
        expected = initial.copy()
        for group_id in record.sampled_group_ids:
            matrix = get_sparse_operator(groups[group_id].operator, n_qubits=6).toarray()
            expected = expm(-1j * record.diagnostics["delta"] * matrix) @ expected
        actual = state(circuit)
        assert aligned_error(actual, expected) < 1e-10
        assert np.sum(np.abs(actual[allowed]) ** 2) == pytest.approx(1, abs=1e-10)
    assert ensemble.records[0].sampled_group_ids != ensemble.records[1].sampled_group_ids


def test_qdrift_average_channel_converges():
    h, g = model()
    groups = group_fermionic_hamiltonian(h, g)
    weights = np.array([item.weight for item in groups])
    matrices = [get_sparse_operator(item.operator, n_qubits=4).toarray() for item in groups]
    hmat = sum(w * a for w, a in zip(weights, matrices))
    psi = state(prepare_slater_reference(2, (1, 1)))
    exact = expm(-0.1j * hmat) @ psi
    target = np.outer(exact, exact.conjugate())
    errors = []
    # 精确累加单步随机通道并迭代 M 次，避免 Monte Carlo 波动制造伪回归。
    for length in (2, 4, 8):
        rho = np.outer(psi, psi.conjugate())
        unitaries = [expm(-1j * 0.1 * weights.sum() / length * a) for a in matrices]
        for _ in range(length):
            rho = sum(w / weights.sum() * (u @ rho @ u.conj().T) for w, u in zip(weights, unitaries))
        errors.append(np.linalg.norm(rho - target))
    assert errors[2] < errors[1] < errors[0]


def test_fermionic_permutation_on_superposed_reference():
    h, g = random_integrals(3)
    rotation = expm(-0.27j * h)
    reference = prepare_slater_reference(3, (2, 1), orbital_rotation=rotation)
    kwargs = dict(time_step=0.1, krylov_indices=[1], num_sampled_groups=7,
                  num_randomizations=1, initial_state=reference)
    plain = build_sqdrift_circuits(h, g, 3, (2, 1), **kwargs)
    # 独立验证自定义 reference 的 unitary 缓存确实被复制，而非两条线路都遗漏旋转。
    expected = state(reference)
    groups = group_fermionic_hamiltonian(h, g)
    for group_id in plain.records[0].sampled_group_ids:
        matrix = get_sparse_operator(groups[group_id].operator, n_qubits=6).toarray()
        expected = expm(-1j * plain.records[0].diagnostics["delta"] * matrix) @ expected
    assert aligned_error(state(plain.circuits[0]), expected) < 1e-10
    permutation = (4, 1, 5, 0, 3, 2)
    mapped = build_sqdrift_circuits(h, g, 3, (2, 1), mode_permutation=permutation, **kwargs)
    old = abs(state(plain.circuits[0])) ** 2
    new = abs(state(mapped.circuits[0])) ** 2
    remapped = np.zeros_like(old)
    for i, probability in enumerate(new):
        text = format(i, "06b")
        logical = "".join(text[permutation[p]] for p in range(6))
        remapped[int(logical, 2)] = probability
    np.testing.assert_allclose(remapped, old, atol=1e-10)


def test_local_natural_orbitals_and_interaction_rotation():
    h, g = model(3)
    rho = np.array([[1.3, 0.1, 0.2], [0.1, 0.8, 0.15], [0.2, 0.15, 0.9]])
    c = build_local_natural_orbitals(rho, [[0, 1, 2]])
    np.testing.assert_allclose(c.T @ c, np.eye(3), atol=1e-12)
    transformed = c.T @ rho @ c
    np.testing.assert_allclose(transformed, np.diag(np.diag(transformed)), atol=1e-12)
    hr, gr = rotate_integrals(h, g, c)
    from pyscf.fci import direct_spin1
    assert direct_spin1.kernel(hr, gr, 3, (1, 1))[0] == pytest.approx(
        direct_spin1.kernel(h, g, 3, (1, 1))[0], abs=1e-10)
    with pytest.raises(ValueError, match="not density-density"):
        build_trotter_krylov_circuits(hr, gr, 3, (1, 1), time_step=0.1)
    ensemble = build_trotter_krylov_circuits(hr, gr, 3, (1, 1), time_step=0.1,
                                           interaction_rotation=c, krylov_indices=[1], trotter_substeps=4)
    matrix = get_sparse_operator(electronic_fermion_operator(hr, gr), n_qubits=6).toarray()
    original_matrix = get_sparse_operator(electronic_fermion_operator(h, g), n_qubits=6).toarray()
    np.testing.assert_allclose(np.linalg.eigvalsh(matrix), np.linalg.eigvalsh(original_matrix), atol=1e-10)
    exact = expm(-0.1j * matrix) @ state(prepare_slater_reference(3, (1, 1)))
    # 先对照相同 Trotter 乘积，分开检查线路实现误差与物理分裂误差。
    h_one = get_sparse_operator(electronic_fermion_operator(hr, np.zeros_like(gr)), n_qubits=6).toarray()
    half = expm(-0.0125j * (matrix - h_one))
    step = half @ expm(-0.025j * h_one) @ half
    trotter_exact = np.linalg.matrix_power(step, 4) @ state(prepare_slater_reference(3, (1, 1)))
    assert aligned_error(state(ensemble.circuits[0]), trotter_exact) < 1e-10
    finer = build_trotter_krylov_circuits(hr, gr, 3, (1, 1), time_step=0.1,
                                        interaction_rotation=c, krylov_indices=[1], trotter_substeps=8)
    error = aligned_error(state(ensemble.circuits[0]), exact)
    fine_error = aligned_error(state(finer.circuits[0]), exact)
    assert 3.9 < error / fine_error < 4.1
    assert fine_error < 1e-5
    # 用独立 FCI 的 RDM 检查变回原轨道后的物理关联，不能直接比较两个基底的对角线。
    from tyxonq.applications.chem.algorithms.skqd import rdms_to_original_basis
    _, original_ci = direct_spin1.kernel(h, g, 3, (1, 1))
    _, rotated_ci = direct_spin1.kernel(hr, gr, 3, (1, 1))
    one, two = direct_spin1.make_rdm12s(original_ci, 3, (1, 1))
    rotated_one, rotated_two = direct_spin1.make_rdm12s(rotated_ci, 3, (1, 1))
    restored_one, restored_two = rdms_to_original_basis(rotated_one, rotated_two, c)
    np.testing.assert_allclose(restored_one, one, atol=1e-9)
    np.testing.assert_allclose(restored_two, two, atol=1e-9)


def test_gaussian_analytic_gradient_and_fixed_depth_emission():
    from scipy.optimize._numdiff import approx_derivative
    h, g = model(3)
    target = expm(-0.2j * h)
    pairs = ((0, 1), (1, 2), (0, 1))
    parameters = np.random.default_rng(4).normal(size=3 + 2 * len(pairs))
    _, gradient, _ = _network_and_gradient(parameters, target, pairs)
    numeric = approx_derivative(lambda x: _network_and_gradient(x, target, pairs)[0], parameters).ravel()
    np.testing.assert_allclose(gradient, numeric, atol=1e-8)
    fit = fit_gaussian_evolution(target, depth=6)
    assert fit.error < 1e-9 and fit.error < fit.initial_error
    fitted = build_trotter_krylov_circuits(h, g, 3, (1, 1), time_step=0.2,
                                        krylov_indices=[1], gaussian_fit=fit)
    exact = build_trotter_krylov_circuits(h, g, 3, (1, 1), time_step=0.2, krylov_indices=[1])
    assert aligned_error(state(fitted.circuits[0]), state(exact.circuits[0])) < 1e-4


def test_layout_and_strict_excitation_rank():
    result = optimize_mode_order([(0, 5), (1, 4)], 6, time_limit=2)
    assert sorted(result.permutation) == list(range(6))
    assert result.objective < 3
    seed = 3 + (3 << 4)
    sizes = []
    spaces = []
    for rank in (1, 2, 3):
        expanded = expand_determinants([seed], 4, (2, 2), max_rank=rank)
        assert all((d ^ seed).bit_count() <= 2 * rank for d in expanded)
        sizes.append(len(expanded))
        spaces.append(set(expanded))
    assert sizes == [9, 27, 35]
    assert spaces[0] < spaces[1] < spaces[2]
    with pytest.raises(ValueError, match="no truncation"):
        expand_determinants([seed], 4, (2, 2), max_rank=3, max_determinants=10)
    h, g = random_integrals(4)
    energies = [solve_expanded_subspace(h, g, [seed], 4, (2, 2), max_rank=r).energy for r in (1, 2, 3)]
    assert energies[0] >= energies[1] >= energies[2]


def test_no_qiskit_runtime_and_invalid_hamiltonian(monkeypatch):
    import builtins
    original_import = builtins.__import__

    def guarded(name, *args, **kwargs):
        if name.split(".")[0] in {"qiskit", "ffsim", "qiskit_fermions"}:
            raise AssertionError(f"unexpected runtime dependency: {name}")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded)
    h, g = model()
    batch = build_sqdrift_circuits(h, g, 2, (1, 1), time_step=0.2, num_randomizations=2)
    samples = sample_statevector_ensemble(batch, shots=100)
    assert postprocess_skqd(h, g, samples, batch, max_iterations=1).statistics["shots"] == 800
    with pytest.raises(ValueError, match="real restricted"):
        build_sqdrift_circuits(h.astype(complex), g, 2, (1, 1), time_step=0.2)


def test_ensemble_roundtrip_keeps_custom_unitary_matrices(tmp_path):
    h, g = model()
    reference = prepare_slater_reference(2, (1, 1), orbital_rotation=expm(-0.2j * h))
    ensemble = build_trotter_krylov_circuits(h, g, 2, (1, 1), time_step=0.1,
                                           krylov_indices=[0, 1], initial_state=reference)
    path = tmp_path / "ensemble.json"
    ensemble.save(path)
    loaded = SKQDEnsemble.load(path)
    for before, after in zip(ensemble.circuits, loaded.circuits):
        np.testing.assert_allclose(state(before), state(after), atol=1e-12)
    assert sample_statevector_ensemble(ensemble, seed=5) == sample_statevector_ensemble(loaded, seed=5)


def test_f2q_integrated_and_filters_are_explicit(monkeypatch):
    h, g = model(3)
    options = dict(time_step=0.2, krylov_indices=[1], num_randomizations=1,
                   num_sampled_groups=6, seed=3)
    normal = build_sqdrift_circuits(h, g, 3, (2, 1), **options)
    optimized = build_sqdrift_circuits(h, g, 3, (2, 1), optimize_layout=True, **options)
    perm = optimized.records[0].mode_permutation
    old = np.abs(state(normal.circuits[0])) ** 2
    new = np.abs(state(optimized.circuits[0])) ** 2
    for i, probability in enumerate(new):
        bits = format(i, "06b")
        restored = int("".join(bits[perm[p]] for p in range(6)), 2)
        assert probability == pytest.approx(old[restored], abs=1e-10)
    # 无可行排列时保持原模式，不输出半成品排列。
    from types import SimpleNamespace
    from tyxonq.applications.chem.algorithms.skqd import layout
    monkeypatch.setattr(layout, "milp", lambda *a, **k: SimpleNamespace(x=None, success=False))
    fallback = optimize_mode_order([(0, 5)], 6)
    assert fallback.permutation == tuple(range(6))
    assert fallback.status == "identity_no_feasible_solution"
    filtered = build_sqdrift_circuits(h, g, 3, (1, 1), filter_diagonal=True,
                                      filter_trivial=True, **options)
    assert filtered.records[0].diagnostics["filter_diagonal"]
    assert filtered.records[0].diagnostics["filter_trivial"]


def test_native_compiler_preserves_gaussian_matrices(monkeypatch):
    import builtins
    from tyxonq.compiler.api import compile
    original_import = builtins.__import__

    def guarded(name, *args, **kwargs):
        if name.split(".")[0] in {"qiskit", "ffsim", "qiskit_fermions"}:
            raise AssertionError(f"unexpected native compiler dependency: {name}")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded)
    h, g = model()
    for builder in (build_trotter_krylov_circuits, build_sqdrift_circuits):
        circuit = builder(h, g, 2, (1, 1), time_step=0.2, krylov_indices=[1]).circuits[0]
        circuit = circuit.with_metadata(test="retain matrices")
        before = state(circuit)
        with pytest.warns(UserWarning, match="自动补 Z 测量"):
            compiled = compile(circuit, platform="tyxonq", output="ir")["compiled_source"]
        assert aligned_error(state(compiled), before) < 1e-10


def test_example_models_and_three_stage_workflow(tmp_path):
    import importlib.util
    from pathlib import Path
    import sys
    # CLI 所在目录只用于加载示例，核心算法无需把 examples 加入 Python 路径。
    directory = Path(__file__).resolve().parents[3] / "examples/chemistry/skqd"
    sys.path.insert(0, str(directory))
    try:
        spec = importlib.util.spec_from_file_location("skqd_example_workflow", directory / "workflow.py")
        workflow = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(workflow)
        config = workflow.read_json(directory / "impurity.json")
        config["evolution"]["krylov_indices"] = [0, 1, 2]
        config["sqd"]["max_iterations"] = 2
        path = tmp_path / "config.json"
        workflow.write_json(path, config)
        first, second = tmp_path / "first", tmp_path / "second"
        workflow.prepare(path, first)
        workflow.sample(first, shots=100)
        result = workflow.postprocess(first, exact=True)
        assert result["energy_error"] >= -1e-9
        assert result["rdm_energy_error"] < 1e-8
        workflow.rotate(first, second)
        assert not (second / "counts.json").exists()
        workflow.sample(second, shots=100)
        other = workflow.postprocess(second, exact=True)
        assert other["statistics"]["basis_id"] != result["statistics"]["basis_id"]
        assert other["exact_energy_active"] == pytest.approx(result["exact_energy_active"], abs=1e-9)
        # 不依赖历史论文模板，直接验证缺失输入会在构造线路前被拒绝。
        incomplete = workflow.read_json(directory / "impurity.json")
        incomplete["evolution"]["time_step"] = None
        incomplete_path = tmp_path / "incomplete.json"
        workflow.write_json(incomplete_path, incomplete)
        assert workflow.estimate(incomplete)["missing_inputs"] == ["evolution.time_step"]
        with pytest.raises(ValueError, match="complete these config fields"):
            workflow.prepare(incomplete_path, tmp_path / "missing")
        from models import near_fermi_reference, build_problem
        reference = near_fermi_reference(8, (4, 4))
        assert sum(op[0] == "unitary" for op in reference.ops) == 14
        four = workflow.read_json(directory / "four_impurity.json")
        problem, blocks = build_problem(four)
        assert len(blocks) == 4 and all(len(block) == 2 for block in blocks)
        assert len(set(p for block in blocks for p in block)) == 8
        assert np.count_nonzero(problem["eri"]) == 4
    finally:
        sys.path.remove(str(directory))


def test_notebook_reference_optional_qiskit_crosscheck():
    """第三方只用于此可选独立对照，原生构建/采样/求解测试会禁止其导入。"""
    pytest.importorskip("qiskit")
    from qiskit import QuantumCircuit
    from qiskit.circuit.library import XXPlusYYGate
    from qiskit.quantum_info import Statevector
    import importlib.util
    from pathlib import Path
    path = Path(__file__).resolve().parents[3] / "examples/chemistry/skqd/models.py"
    spec = importlib.util.spec_from_file_location("skqd_reference_models", path)
    models = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(models)
    original = QuantumCircuit(16)
    # 原 notebook 的门参数及排列逐项保留，专门检查矩阵大小端转换的符号。
    for p in range(4):
        original.x(p)
        original.x(8 + p)
    gate = XXPlusYYGate(np.pi / 2, -np.pi / 2)
    for layer in range(3):
        for p in range(3 - layer, 4 + layer, 2):
            original.append(gate, [p, p + 1])
            original.append(gate, [8 + p, 9 + p])
    original.append(gate, [p + 1, p + 2])
    original.append(gate, [9 + p, 10 + p])
    expected = np.asarray(Statevector(original)).reshape((2,) * 16).T.reshape(-1)
    assert aligned_error(state(models.near_fermi_reference(8, (4, 4))), expected) < 1e-12

# Source: test_sqd_core.py
def _h2_problem():
    mol = gto.M(
        atom="H 0 0 0; H 0 0 0.735",
        basis="sto-3g",
        unit="Angstrom",
        charge=0,
        spin=0,
        verbose=0,
    )
    hf = scf.RHF(mol)
    hf.kernel()
    norb = hf.mo_coeff.shape[1]
    nelec = (mol.nelectron // 2, mol.nelectron // 2)
    cas = mcscf.CASCI(hf, norb, nelec)
    one_body_tensor, nuclear_repulsion_energy = cas.get_h1cas(hf.mo_coeff)
    two_body_tensor = ao2mo.restore(1, cas.get_h2cas(hf.mo_coeff), norb)
    fci_electronic_energy, _ = direct_spin1.kernel(
        one_body_tensor, two_body_tensor, norb, nelec
    )
    return (
        one_body_tensor,
        two_body_tensor,
        norb,
        nelec,
        float(nuclear_repulsion_energy),
        float(fci_electronic_energy + nuclear_repulsion_energy),
        float(hf.e_tot),
    )


def _hf_counts(norb: int, nelec: tuple[int, int]) -> dict[str, int]:
    n_alpha, n_beta = nelec
    raw_hf = (
        "1" * n_alpha + "0" * (norb - n_alpha) + "1" * n_beta + "0" * (norb - n_beta)
    )
    return {reverse_bitstring_halves(raw_hf): 1}


def _random_uhf_problem(norb: int, seed: int = 12):
    """生成满足 UHF 积分置换对称性的实数小 Hamiltonian。"""
    rng = np.random.default_rng(seed)
    npair = norb * (norb + 1) // 2

    def symmetric_one_body():
        matrix = rng.normal(size=(norb, norb))
        return matrix + matrix.T

    def same_spin_eri():
        pair_matrix = rng.normal(size=(npair, npair))
        pair_matrix = pair_matrix + pair_matrix.T
        return ao2mo.restore(1, pair_matrix, norb)

    h1e = (symmetric_one_body(), symmetric_one_body())
    eri = (
        same_spin_eri(),
        ao2mo.restore(1, rng.normal(size=(npair, npair)), norb),
        same_spin_eri(),
    )
    return h1e, eri


def _assert_ci_strings_have_electron_count(
    strings: np.ndarray, electron_count: int
) -> None:
    """检查每个 selected-CI determinant 都保持指定电子数。"""
    assert all(int(string).bit_count() == electron_count for string in strings)


def test_reverse_bitstring_halves_round_trip_and_invalid_input():
    raw = "100011"
    sqd_order = reverse_bitstring_halves(raw)

    assert sqd_order == "001110"
    assert reverse_bitstring_halves(sqd_order) == raw

    with pytest.raises(ValueError, match="even"):
        reverse_bitstring_halves("101")
    with pytest.raises(ValueError, match="only '0' and '1'"):
        reverse_bitstring_halves("10x0")


def test_counts_and_samples_to_arrays_normalize_and_reorder():
    bitstrings, probabilities = counts_to_arrays({"1001": 3, "0110": 1})

    assert bitstrings.shape == (2, 4)
    np.testing.assert_allclose(probabilities, [0.75, 0.25])

    internal_bitstrings, internal_probabilities = samples_to_arrays({"1001": 2})

    # 用户输入是 [alpha | beta] = 10|01；SQD 内部应变成 [beta | alpha] = 01|10。
    np.testing.assert_array_equal(internal_bitstrings, [[False, True, True, False]])
    np.testing.assert_allclose(internal_probabilities, [1.0])


def test_postselect_recover_and_subsample_run():
    bitstrings = np.array(
        [
            [False, True, False, True],
            [False, True, True, False],
            [True, False, False, True],
            [True, True, False, False],
        ],
        dtype=bool,
    )
    probabilities = np.array([0.4, 0.2, 0.3, 0.1])

    selected, selected_probs = postselect_by_hamming_right_and_left(
        bitstrings,
        probabilities,
        hamming_right=1,
        hamming_left=1,
    )

    assert selected.shape == (3, 4)
    np.testing.assert_allclose(np.sum(selected_probs), 1.0)

    recovered, recovered_probs = recover_configurations(
        bitstrings,
        probabilities,
        avg_occupancies=(np.array([0.5, 0.5]), np.array([0.5, 0.5])),
        num_elec_a=1,
        num_elec_b=1,
        rand_seed=123,
    )
    assert recovered.shape[1] == 4
    np.testing.assert_allclose(np.sum(recovered_probs), 1.0)
    np.testing.assert_array_equal(
        np.sum(recovered[:, :2], axis=1), np.ones(recovered.shape[0])
    )
    np.testing.assert_array_equal(
        np.sum(recovered[:, 2:], axis=1), np.ones(recovered.shape[0])
    )

    batches = subsample(
        selected, selected_probs, samples_per_batch=2, num_batches=2, rand_seed=123
    )
    assert len(batches) == 2
    assert all(batch.shape == (2, 4) for batch in batches)


def test_recovery_handles_exact_hamming_zero_weights_and_excluded_orbitals():
    """严格 HF 初始占据和 dummy 轨道都不能让 recovery 产生 NaN。"""
    probabilities = np.array([1.0])

    # 电子数已正确时直接保留输入，即使轨道占据给出严格的 0/1。
    already_valid = np.array([[True, False, True, False]], dtype=bool)
    recovered, recovered_probs = recover_configurations(
        already_valid,
        probabilities,
        avg_occupancies=(np.array([1.0, 0.0]), np.array([1.0, 0.0])),
        num_elec_a=1,
        num_elec_b=1,
        rand_seed=1,
    )
    np.testing.assert_array_equal(recovered, already_valid)
    np.testing.assert_allclose(recovered_probs, probabilities)

    # 过满时，严格占据给所有 1->0 候选的权重都是零，需均匀回退。
    overfilled = np.array([[True, True, True, True]], dtype=bool)
    recovered, recovered_probs = recover_configurations(
        overfilled,
        probabilities,
        avg_occupancies=(np.ones(2), np.ones(2)),
        num_elec_a=1,
        num_elec_b=1,
        rand_seed=2,
    )
    np.testing.assert_array_equal(np.sum(recovered[:, :2], axis=1), [1])
    np.testing.assert_array_equal(np.sum(recovered[:, 2:], axis=1), [1])
    assert np.all(np.isfinite(recovered_probs))
    np.testing.assert_allclose(np.sum(recovered_probs), 1.0)

    # 欠满时，严格空占据给所有 0->1 候选的权重都是零，需均匀回退。
    underfilled = np.zeros((1, 4), dtype=bool)
    recovered, recovered_probs = recover_configurations(
        underfilled,
        probabilities,
        avg_occupancies=(np.zeros(2), np.zeros(2)),
        num_elec_a=1,
        num_elec_b=1,
        rand_seed=3,
    )
    np.testing.assert_array_equal(np.sum(recovered[:, :2], axis=1), [1])
    np.testing.assert_array_equal(np.sum(recovered[:, 2:], axis=1), [1])
    assert np.all(np.isfinite(recovered_probs))
    np.testing.assert_allclose(np.sum(recovered_probs), 1.0)

    # excluded 轨道即使原始 bitstring 中为 1，也必须清零且不可被重新填回。
    recovered, _ = recover_configurations(
        np.array([[True, False, True, False]], dtype=bool),
        probabilities,
        avg_occupancies=(np.zeros(2), np.zeros(2)),
        num_elec_a=1,
        num_elec_b=1,
        rand_seed=4,
        excluded_orbitals_a=[1],
        excluded_orbitals_b=[1],
    )
    assert not np.any(recovered[:, 0])
    assert not np.any(recovered[:, 2])
    np.testing.assert_array_equal(np.sum(recovered[:, :2], axis=1), [1])
    np.testing.assert_array_equal(np.sum(recovered[:, 2:], axis=1), [1])


def test_enlarge_batch_from_single_excitations_preserves_spin_halves():
    bitstrings = np.array([[False, True, False, True]], dtype=bool)

    expanded = enlarge_batch_from_single_excitations(bitstrings)

    assert expanded.shape[0] > bitstrings.shape[0]
    assert expanded.shape[1] == bitstrings.shape[1]
    np.testing.assert_array_equal(
        np.sum(expanded[:, :2], axis=1), np.ones(expanded.shape[0])
    )
    np.testing.assert_array_equal(
        np.sum(expanded[:, 2:], axis=1), np.ones(expanded.shape[0])
    )
    assert np.unique(expanded, axis=0).shape[0] == expanded.shape[0]


def test_run_sqd_fermion_h2_matches_direct_spin1_fci():
    one_body, two_body, norb, nelec, nuclear_repulsion, fci_total_energy, _ = (
        _h2_problem()
    )
    counts = {
        "0101": 40,
        "0110": 10,
        "1001": 10,
        "1010": 40,
    }

    result = run_sqd_fermion(
        one_body,
        two_body,
        counts,
        samples_per_batch=4,
        norb=norb,
        nelec=nelec,
        nuclear_repulsion_energy=nuclear_repulsion,
        max_iterations=3,
        symmetrize_spin=True,
        seed=7,
    )

    assert np.isfinite(result.energy)
    np.testing.assert_allclose(result.total_energy, fci_total_energy, atol=1e-8)


def test_run_sqd_fermion_can_average_batch_occupancies(monkeypatch):
    """PCM 模式应使用所有 batch 的平均占据数驱动下一轮恢复。"""
    from tyxonq.applications.chem.algorithms.sqd import fermion

    recovered_with: list[tuple[np.ndarray, np.ndarray]] = []
    original_recover = fermion.recover_configurations

    def capture_recovery(bitstrings, probabilities, avg_occupancies, *args, **kwargs):
        recovered_with.append(
            tuple(np.asarray(block, dtype=float).copy() for block in avg_occupancies)
        )
        return original_recover(
            bitstrings,
            probabilities,
            avg_occupancies,
            *args,
            **kwargs,
        )

    monkeypatch.setattr(fermion, "recover_configurations", capture_recovery)

    state_a = SCIState(
        amplitudes=np.ones((1, 1)),
        ci_strs_a=np.asarray([1]),
        ci_strs_b=np.asarray([1]),
        norb=2,
        nelec=(1, 1),
    )
    state_b = SCIState(
        amplitudes=np.ones((1, 1)),
        ci_strs_a=np.asarray([2]),
        ci_strs_b=np.asarray([2]),
        norb=2,
        nelec=(1, 1),
    )

    def two_batch_solver(*_args):
        return [
            SCIResult(-1.0, state_a, (np.asarray([1.0, 0.0]),) * 2),
            SCIResult(-0.9, state_b, (np.asarray([0.0, 1.0]),) * 2),
        ]

    run_sqd_fermion(
        np.zeros((2, 2)),
        np.zeros((2, 2, 2, 2)),
        {"0101": 1, "0110": 1, "1001": 1, "1010": 1},
        samples_per_batch=2,
        norb=2,
        nelec=(1, 1),
        num_batches=2,
        max_iterations=2,
        sci_solver=two_batch_solver,
        initial_occupancies=(np.asarray([0.8, 0.2]),) * 2,
        average_batch_occupancies=True,
        energy_tol=0.0,
        occupancies_tol=0.0,
        seed=7,
    )

    assert len(recovered_with) == 2
    np.testing.assert_allclose(recovered_with[1][0], [0.5, 0.5])
    np.testing.assert_allclose(recovered_with[1][1], [0.5, 0.5])


def test_run_sqd_fermion_spin_sq_selects_o2_singlet_and_triplet():
    """顶层 spin_sq 应在同一 M_S=0 空间中选择目标总自旋。"""

    mol = gto.M(
        atom="O 0 0 0; O 0 0 1.21",
        basis="sto-3g",
        spin=2,
        verbose=0,
    )
    mean_field = scf.ROHF(mol).run()
    assert mean_field.converged
    casci = mcscf.CASCI(mean_field, 2, (1, 1))
    h1e, _ = casci.get_h1eff(mean_field.mo_coeff)
    active = mean_field.mo_coeff[:, casci.ncore : casci.ncore + 2]
    eri = ao2mo.restore(1, ao2mo.full(mol, active, compact=False), 2)
    strings = np.asarray(cistring.make_strings(range(2), 1))
    counts = {"0101": 1, "0110": 1, "1001": 1, "1010": 1}
    common = {
        "samples_per_batch": 4,
        "norb": 2,
        "nelec": (1, 1),
        "num_batches": 1,
        "max_iterations": 1,
        "include_configurations": (strings.tolist(), strings.tolist()),
        "seed": 7,
    }

    singlet = run_sqd_fermion(h1e, eri, counts, spin_sq=0.0, **common)
    triplet = run_sqd_fermion(h1e, eri, counts, spin_sq=2.0, **common)

    assert singlet.sci_state.spin_square() == pytest.approx(0.0, abs=1e-10)
    assert triplet.sci_state.spin_square() == pytest.approx(2.0, abs=1e-10)
    assert singlet.energy > triplet.energy + 1e-4

    def custom_solver(*_args):
        raise AssertionError("冲突参数应在调用自定义求解器前被拒绝。")

    with pytest.raises(ValueError, match="custom sci_solver"):
        run_sqd_fermion(
            h1e,
            eri,
            counts,
            spin_sq=0.0,
            sci_solver=custom_solver,
            **common,
        )
    with pytest.raises(ValueError, match="finite non-negative"):
        run_sqd_fermion(h1e, eri, counts, spin_sq=-1.0, **common)


def test_run_sqd_fermion_h2_hf_only_counts_match_rhf_energy():
    one_body, two_body, norb, nelec, nuclear_repulsion, _, hf_total_energy = (
        _h2_problem()
    )
    counts = _hf_counts(norb, nelec)
    sqd_kwargs = dict(
        samples_per_batch=1,
        norb=norb,
        nelec=nelec,
        nuclear_repulsion_energy=nuclear_repulsion,
        num_batches=1,
        max_iterations=1,
        symmetrize_spin=False,
        max_dim=1,
        seed=7,
    )

    result = run_sqd_fermion(
        one_body,
        two_body,
        counts,
        **sqd_kwargs,
    )
    explicit_default = run_sqd_fermion(
        one_body,
        two_body,
        counts,
        ext_sqd=False,
        **sqd_kwargs,
    )

    np.testing.assert_allclose(result.total_energy, hf_total_energy, atol=1e-10, rtol=0)
    np.testing.assert_allclose(
        explicit_default.total_energy, result.total_energy, atol=0, rtol=0
    )
    np.testing.assert_array_equal(
        explicit_default.sci_state.ci_strs_a, result.sci_state.ci_strs_a
    )
    np.testing.assert_array_equal(
        explicit_default.sci_state.ci_strs_b, result.sci_state.ci_strs_b
    )


def test_run_sqd_fermion_h2_ext_sqd_expands_hf_only_subspace():
    one_body, two_body, norb, nelec, nuclear_repulsion, _, _ = _h2_problem()
    counts = _hf_counts(norb, nelec)
    sqd_kwargs = dict(
        samples_per_batch=1,
        norb=norb,
        nelec=nelec,
        nuclear_repulsion_energy=nuclear_repulsion,
        num_batches=1,
        max_iterations=1,
        symmetrize_spin=False,
        max_dim=1,
        seed=7,
    )

    plain = run_sqd_fermion(one_body, two_body, counts, **sqd_kwargs)
    extended = run_sqd_fermion(one_body, two_body, counts, ext_sqd=True, **sqd_kwargs)
    n_alpha, n_beta = nelec

    assert isinstance(extended, SCIResult)
    assert isinstance(extended.sci_state, SCIState)
    assert np.isfinite(extended.energy)
    assert len(extended.sci_state.ci_strs_a) > len(plain.sci_state.ci_strs_a)
    assert len(extended.sci_state.ci_strs_b) > len(plain.sci_state.ci_strs_b)
    assert len(extended.sci_state.ci_strs_a) > sqd_kwargs["max_dim"]
    assert len(extended.sci_state.ci_strs_b) > sqd_kwargs["max_dim"]
    _assert_ci_strings_have_electron_count(plain.sci_state.ci_strs_a, n_alpha)
    _assert_ci_strings_have_electron_count(plain.sci_state.ci_strs_b, n_beta)
    _assert_ci_strings_have_electron_count(extended.sci_state.ci_strs_a, n_alpha)
    _assert_ci_strings_have_electron_count(extended.sci_state.ci_strs_b, n_beta)
    assert extended.sci_state.amplitudes.shape == (
        len(extended.sci_state.ci_strs_a),
        len(extended.sci_state.ci_strs_b),
    )
    assert extended.rdm1 is not None
    assert extended.rdm2 is not None
    assert extended.rdm1.shape == (norb, norb)
    assert extended.rdm2.shape == (norb, norb, norb, norb)


def test_unrestricted_selected_ci_hop_and_hdiag_match_projected_direct_uhf():
    norb = 4
    nelec = (2, 1)
    h1e, eri = _random_uhf_problem(norb, seed=31)
    rng = np.random.default_rng(32)
    all_strings_a = cistring.make_strings(range(norb), nelec[0])
    all_strings_b = cistring.make_strings(range(norb), nelec[1])
    strings_a = all_strings_a[[0, 2, 5]]
    strings_b = all_strings_b[[0, 3]]
    coefficients = rng.normal(size=(len(strings_a), len(strings_b)))

    sci_vector = selected_ci._as_SCIvector(coefficients, (strings_a, strings_b))
    absorbed_eri = direct_uhf.absorb_h1e(h1e, eri, norb, nelec, 0.5)
    contracted = contract_2e_uhf(absorbed_eri, sci_vector, norb, nelec)

    # 把 selected 系数嵌入完整 FCI 空间，直接计算后再投影回同一子空间。
    index_a = {int(string): i for i, string in enumerate(all_strings_a)}
    index_b = {int(string): i for i, string in enumerate(all_strings_b)}
    full_coefficients = np.zeros((len(all_strings_a), len(all_strings_b)))
    for i, string_a in enumerate(strings_a):
        for j, string_b in enumerate(strings_b):
            full_coefficients[index_a[int(string_a)], index_b[int(string_b)]] = (
                coefficients[i, j]
            )
    links_a = cistring.gen_linkstr_index(range(norb), nelec[0], tril=True)
    links_b = cistring.gen_linkstr_index(range(norb), nelec[1], tril=True)
    full_contracted = direct_uhf.contract_2e(
        absorbed_eri, full_coefficients, norb, nelec, (links_a, links_b)
    )
    projected = np.array(
        [
            [full_contracted[index_a[int(a)], index_b[int(b)]] for b in strings_b]
            for a in strings_a
        ]
    )
    np.testing.assert_allclose(contracted, projected, atol=1e-12, rtol=0)

    full_hdiag = direct_uhf.make_hdiag(h1e, eri, norb, nelec).reshape(
        len(all_strings_a), len(all_strings_b)
    )
    projected_hdiag = np.array(
        [
            full_hdiag[index_a[int(a)], index_b[int(b)]]
            for a in strings_a
            for b in strings_b
        ]
    )
    np.testing.assert_allclose(
        make_hdiag_uhf(h1e, eri, (strings_a, strings_b), norb, nelec),
        projected_hdiag,
        atol=1e-12,
        rtol=0,
    )


def test_solve_sci_unrestricted_matches_direct_uhf_energy_rdms_and_spin_square():
    norb = 3
    nelec = (2, 1)
    h1e, eri = _random_uhf_problem(norb, seed=41)
    strings = (
        cistring.make_strings(range(norb), nelec[0]),
        cistring.make_strings(range(norb), nelec[1]),
    )

    direct_energy, _ = direct_uhf.kernel(h1e, eri, norb, nelec, tol=1e-12)
    result = solve_sci(strings, h1e, eri, norb, nelec, tol=1e-12)

    np.testing.assert_allclose(result.energy, direct_energy, atol=1e-10, rtol=0)
    assert result.rdm1s is not None
    assert result.rdm2s is not None
    np.testing.assert_allclose(np.trace(result.rdm1s[0]), nelec[0], atol=1e-10)
    np.testing.assert_allclose(np.trace(result.rdm1s[1]), nelec[1], atol=1e-10)

    # 用两套正交轨道制造非平凡交叉重叠，和 PySCF general 公式直接比对。
    rng = np.random.default_rng(42)
    coeff_a, _ = np.linalg.qr(rng.normal(size=(norb, norb)))
    coeff_b, _ = np.linalg.qr(rng.normal(size=(norb, norb)))
    overlap_ab = coeff_a.T @ coeff_b
    reference_spin, _ = spin_op.spin_square_general(
        result.rdm1s[0],
        result.rdm1s[1],
        result.rdm2s[0],
        result.rdm2s[1],
        result.rdm2s[2],
        (coeff_a, coeff_b),
        np.eye(norb),
    )
    np.testing.assert_allclose(
        result.sci_state.spin_square(overlap_ab), reference_spin, atol=1e-10, rtol=0
    )
    np.testing.assert_allclose(
        result.spin_square(overlap_ab), reference_spin, atol=1e-10, rtol=0
    )
    np.testing.assert_allclose(
        spin_square_from_rdms(result.rdm1s, result.rdm2s, overlap_ab),
        reference_spin,
        atol=1e-10,
        rtol=0,
    )


@pytest.mark.parametrize("backend", [None, "cpu", "metal"])
@pytest.mark.parametrize("batch", [False, True])
def test_excluded_orbitals_checked_before_dispatch(backend, batch):
    """所有后端都应在建立求解器前拒绝占据排除轨道的字符串。"""
    from tyxonq.applications.chem.algorithms.sqd.fermion import solve_sci, solve_sci_batch

    strings = (np.array([2]), np.array([1, 2]))
    solve = solve_sci_batch if batch else solve_sci
    with pytest.raises(ValueError, match="Selected beta CI strings"):
        solve([strings] if batch else strings, np.eye(2), np.zeros((2,) * 4),
              2, (1, 1), backend=backend, excluded_orbitals=([], [0]))


def test_unrestricted_input_validation_and_excluded_orbitals():
    norb = 3
    nelec = (1, 1)
    h1e, eri = _random_uhf_problem(norb, seed=51)
    strings = (
        cistring.make_strings(range(norb), nelec[0]),
        cistring.make_strings(range(norb), nelec[1]),
    )

    with pytest.raises(ValueError, match="must both use"):
        solve_sci(strings, h1e, eri[0], norb, nelec)
    with pytest.raises(ValueError, match="spin_sq"):
        solve_sci(strings, h1e, eri, norb, nelec, spin_sq=0.0)

    # 内部顺序为 [beta | alpha]，每半区列顺序为 [orbital 2, 1, 0]。
    samples = []
    for beta_orbital in (0, 1):
        for alpha_orbital in (0, 1):
            beta = np.zeros(norb, dtype=bool)
            alpha = np.zeros(norb, dtype=bool)
            beta[norb - 1 - beta_orbital] = True
            alpha[norb - 1 - alpha_orbital] = True
            samples.append(np.concatenate((beta, alpha)))
    samples.append(np.array([True, False, False, True, False, False]))

    recovered, _ = recover_configurations(
        np.asarray(samples[-1:]),
        np.array([1.0]),
        avg_occupancies=(np.array([0.5, 0.5, 0.0]), np.array([0.5, 0.5, 0.0])),
        num_elec_a=1,
        num_elec_b=1,
        rand_seed=7,
        excluded_orbitals_a=[2],
        excluded_orbitals_b=[2],
    )
    assert not np.any(recovered[:, 0])
    assert not np.any(recovered[:, norb])

    result = run_sqd_fermion(
        h1e,
        eri,
        np.asarray(samples),
        samples_per_batch=4,
        norb=norb,
        nelec=nelec,
        sample_order="beta_alpha",
        excluded_orbitals=[2],
        max_iterations=1,
        seed=7,
    )
    assert all((int(string) & (1 << 2)) == 0 for string in result.sci_state.ci_strs_a)
    assert all((int(string) & (1 << 2)) == 0 for string in result.sci_state.ci_strs_b)

    physical = [0, 1]
    h1e_physical = tuple(block[np.ix_(physical, physical)] for block in h1e)
    eri_indices = np.ix_(physical, physical, physical, physical)
    eri_physical = tuple(block[eri_indices] for block in eri)
    direct_energy, _ = direct_uhf.kernel(
        h1e_physical, eri_physical, len(physical), nelec, tol=1e-12
    )
    np.testing.assert_allclose(result.energy, direct_energy, atol=1e-10, rtol=0)

    with pytest.raises(ValueError, match="symmetrization"):
        run_sqd_fermion(
            h1e,
            eri,
            np.asarray(samples),
            samples_per_batch=4,
            norb=norb,
            nelec=nelec,
            sample_order="beta_alpha",
            symmetrize_spin=True,
            max_iterations=1,
        )


def test_ext_sqd_amplitude_probability_boundaries_and_bit_order():
    """概率使用严格大于；不对称电子数揭示 alpha/beta 位序颠倒。"""
    from tyxonq.applications.chem.algorithms.sqd.fermion import _dominant_product_bitstrings

    state = SCIState(
        np.array([[0.5, 0.25], [0.25, np.sqrt(0.625)]]),
        np.array([3, 12]), np.array([1, 8]), 4, (2, 1),
    )
    result = SCIResult(-1.0, state, (np.zeros(4), np.zeros(4)))
    amplitude = _dominant_product_bitstrings(result, 0.5)
    probability = _dominant_product_bitstrings(result, 0.25, threshold_mode="probability")
    np.testing.assert_array_equal(bitstring_matrix_to_integers(amplitude[:, :4]), [8, 1])
    np.testing.assert_array_equal(bitstring_matrix_to_integers(amplitude[:, 4:]), [12, 3])
    np.testing.assert_array_equal(probability, amplitude[:1])
    fallback = _dominant_product_bitstrings(result, 1.0, threshold_mode="probability")
    np.testing.assert_array_equal(fallback, probability)


def test_ext_sqd_uses_global_best_and_keeps_original_space():
    """最后一轮较差时仍从历轮最优态扩展，并保留所有原 strings。"""
    recorded = []
    state = SCIState(np.array([[0.5, 0.25], [0.25, np.sqrt(0.625)]]), np.array([3, 12]), np.array([1, 8]), 4, (2, 1))

    def solver(batches, *_):
        recorded.append(batches)
        if len(recorded) == 2:
            other = SCIState(np.ones((1, 1)), np.array([5]), np.array([2]), 4, (2, 1))
            return [SCIResult(-1.0, other, (np.full(4, 0.5), np.full(4, 0.25)))]
        return [SCIResult(-2.0, state, (np.full(4, 0.5), np.full(4, 0.25)))]

    run_sqd_fermion(
        np.eye(4), np.zeros((4,) * 4), {"00110001": 1}, 1, 4, (2, 1),
        max_iterations=2, carryover_threshold=0.9, ext_sqd=True,
        ext_sqd_threshold=0.25, ext_sqd_threshold_mode="probability", sci_solver=solver, seed=1,
    )
    assert len(recorded) == 3
    alpha, beta = recorded[-1][0]
    assert set(state.ci_strs_a) <= set(alpha)
    assert set(state.ci_strs_b) <= set(beta)
    assert set(alpha) == {3, 5, 6, 9, 10, 12}
    assert set(beta) == {1, 2, 4, 8}


@pytest.mark.parametrize("extra", [{"ext_sqd_threshold": -1}, {"ext_sqd_threshold": np.nan}, {"ext_sqd_threshold_mode": "weight"}])
def test_ext_sqd_rejects_invalid_threshold_settings(extra):
    with pytest.raises(ValueError, match="ext_sqd_threshold"):
        run_sqd_fermion(np.eye(2), np.zeros((2,) * 4), {"0101": 1}, 1, 2, (1, 1), **extra)


def test_fixed_space_preserves_strided_labels_and_rejects_mismatched_guess():
    labels = np.array([1, 2, 4, 8], dtype=np.int64)[::2]
    h = np.diag([0., 5., -2., 1.])
    g = np.zeros((4,)*4)
    out = solve_sci((labels,labels), h, g, 4, (1,1))
    np.testing.assert_allclose(out.energy, -4., atol=1e-12)
    bad = selected_ci._as_SCIvector(np.ones((2,2)), (np.array([1,2]),labels))
    with pytest.raises(ValueError,match="labels must match"):
        solve_sci((labels,labels), h, g, 4, (1,1), ci0=bad)


def test_fixed_space_unsorted_labels_preserve_hopping_energy():
    """同一物理空间中两个自旋各有一个电子，最低的一体能量之和应为 −2。"""
    result = solve_sci(([2, 1], [1, 2]), np.array([[0., -1.], [-1., 0.]]),
                       np.zeros((2,) * 4), 2, (1, 1), tol=1e-12)
    assert result.energy == pytest.approx(-2.0, abs=1e-12)
    np.testing.assert_array_equal(result.sci_state.ci_strs_a, [1, 2])


@pytest.mark.parametrize("tagged", [False, True])
def test_fixed_space_ci0_follows_its_own_labels(tagged):
    """零 Hamiltonian 保留初猜，直接检验请求和 SCIvector 两组标签的置换。"""
    requested = ([4, 1, 2], [2, 1])
    labels = ([2, 4, 1], [1, 2]) if tagged else requested
    expected = np.arange(1., 7.).reshape(3, 2)
    expected /= np.linalg.norm(expected)
    initial = expected[np.ix_(np.searchsorted([1, 2, 4], labels[0]),
                              np.searchsorted([1, 2], labels[1]))]
    if tagged:
        initial = selected_ci._as_SCIvector(initial, labels)
    out = solve_sci(requested, np.zeros((3, 3)), np.zeros((3,) * 4), 3, (1, 1), ci0=initial)
    np.testing.assert_allclose(abs(out.sci_state.amplitudes), expected, atol=1e-12)
    np.testing.assert_array_equal(out.sci_state.ci_strs_b, [1, 2])


@pytest.mark.parametrize("labels,error", [([1, 1], "unique"), ([3], "norb/nelec"),
                                           ([4], "norb/nelec"), ([-1], "norb/nelec"),
                                           ([], "nonempty"), ([1.], "integer")])
def test_fixed_space_rejects_invalid_labels(labels, error):
    with pytest.raises(ValueError, match=error):
        solve_sci((labels, [1]), np.eye(2), np.zeros((2,) * 4), 2, (1, 1))

# Source: test_sqd_ewf_adapter.py
def _assert_spin_blocks_close(actual, expected, *, atol: float) -> None:
    """逐个比较 alpha/beta 或 aa/ab/bb 张量，避免不同形状被转成 object array。"""

    assert len(actual) == len(expected)
    for actual_block, expected_block in zip(actual, expected, strict=True):
        np.testing.assert_allclose(actual_block, expected_block, atol=atol, rtol=0)


@pytest.mark.parametrize(
    ("atom", "charge", "spin", "name"),
    [
        ("H 0 0 0; H 0 0 0.8; H 0.1 0 1.7", 0, 1, "H3"),
        ("O 0 0 0; H 0 0 0.96; H 0.9 0 -0.24", 1, 1, "H2O+"),
    ],
)
def test_sparse_sci_adapter_matches_dense_fci_conversion_and_fragment_energy(
    atom: str,
    charge: int,
    spin: int,
    name: str,
):
    """H3/H2O+ 的符号、spin block 与 EWF 分片能量应和 dense 旧路径一致。"""

    mol = gto.M(atom=atom, basis="sto-3g", charge=charge, spin=spin, verbose=0)
    mf = scf.UHF(mol).run()
    emb = EWF(
        mf,
        solver="FCI",
        bath_options={"bathtype": "full"},
        solver_options={"conv_tol": 1e-14},
    )
    with emb.iao_fragmentation() as fragmentation:
        fragment_definition = fragmentation.add_atomic_fragment(
            list(range(mol.natm)), name=name
        )
    emb.kernel()
    fragment = emb.result.fragments[0]
    cluster = fragment.cluster

    full_strings = tuple(
        cistring.make_strings(range(cluster.norb), electron_count)
        for electron_count in cluster.nelec
    )
    sci_result = solve_sci(
        full_strings,
        cluster.h_eff,
        cluster.eri,
        cluster.norb,
        cluster.nelec,
        tol=1e-14,
        max_cycle=200,
    )
    sparse_result = sci_result_to_solver_result(sci_result, cluster)

    # 这里只在小体系测试中构造 dense 矩阵，作为现有 FCI 转换的数值基准。
    dense_result = SolverResult(
        method="FCI",
        converged=True,
        energy=sci_result.energy,
        rdm1=tuple(np.asarray(value) for value in sci_result.rdm1s),
        rdm2=tuple(np.asarray(value) for value in sci_result.rdm2s),
        ci=np.asarray(sci_result.sci_state.amplitudes),
    )
    _, dense_c1, dense_c2 = intermediate_normalized_cisd(dense_result, cluster)
    _, sparse_c1, sparse_c2 = intermediate_normalized_cisd(sparse_result, cluster)
    _assert_spin_blocks_close(sparse_c1, dense_c1, atol=1e-13)
    _assert_spin_blocks_close(sparse_c2, dense_c2, atol=1e-13)

    dense_energy = fragment_wf_correlation_energy(
        mf,
        cluster,
        dense_result,
        fragment_definition.c_proj,
    )
    sparse_energy = fragment_wf_correlation_energy(
        mf,
        cluster,
        sparse_result,
        fragment_definition.c_proj,
    )
    direct_energy = fragment_wf_correlation_energy(
        mf,
        cluster,
        fragment.solver,
        fragment_definition.c_proj,
    )
    np.testing.assert_allclose(sparse_energy, dense_energy, atol=1e-12, rtol=0)
    np.testing.assert_allclose(sparse_energy, direct_energy, atol=1e-10, rtol=0)


def _synthetic_uhf_cluster(
    norb: int,
    nelec: tuple[int, int],
    physical_norb: tuple[int, int] | None = None,
) -> Cluster:
    """只构造振幅提取所需的轨道形状，不分配四指标积分。"""

    physical_norb = physical_norb or (norb, norb)
    empty_rows = 0
    c_occ = tuple(np.empty((empty_rows, count)) for count in nelec)
    c_vir = tuple(
        np.empty((empty_rows, total - count))
        for total, count in zip(physical_norb, nelec, strict=True)
    )
    empty_pair = (np.empty((empty_rows, 0)), np.empty((empty_rows, 0)))
    return Cluster(
        c_active_occ=c_occ,
        c_active_vir=c_vir,
        c_frozen_occ=empty_pair,
        c_frozen_vir=empty_pair,
        fock=(np.empty((0, 0)), np.empty((0, 0))),
        h_eff=(np.empty((0, 0)), np.empty((0, 0))),
        eri=(np.empty(0), np.empty(0), np.empty(0)),
    )


def test_sparse_sci_adapter_handles_dummy_virtuals_and_rejects_dummy_occupation():
    """短 spin channel 的末尾 dummy virtual 必须保留为零，并禁止被占据。"""

    cluster = _synthetic_uhf_cluster(4, (2, 1), physical_norb=(4, 3))
    reference_a = (1 << 2) - 1
    reference_b = 1
    state = SCIState(
        amplitudes=np.ones((1, 1)),
        ci_strs_a=np.asarray([reference_a]),
        ci_strs_b=np.asarray([reference_b]),
        norb=4,
        nelec=(2, 1),
    )
    _, c1, c2 = sci_state_to_cisd(state, cluster)
    assert cluster.dummy_orbitals == ((), (3,))
    np.testing.assert_array_equal(c1[1][:, -1], 0.0)
    np.testing.assert_array_equal(c2[1][:, :, :, -1], 0.0)
    np.testing.assert_array_equal(c2[2][:, :, -1, :], 0.0)
    np.testing.assert_array_equal(c2[2][:, :, :, -1], 0.0)

    invalid_state = SCIState(
        amplitudes=np.ones((1, 1)),
        ci_strs_a=np.asarray([reference_a]),
        ci_strs_b=np.asarray([1 << 3]),
        norb=4,
        nelec=(2, 1),
    )
    with pytest.raises(ValueError, match="occupies a dummy orbital"):
        sci_state_to_cisd(invalid_state, cluster)


def test_sparse_sci_adapter_requires_nonzero_reference_amplitude():
    """参考组态缺失或其系数过小时必须硬失败，不能静默改变归一化参考。"""

    cluster = _synthetic_uhf_cluster(4, (2, 1))
    reference_a = (1 << 2) - 1
    reference_b = 1
    missing_reference = SCIState(
        amplitudes=np.ones((1, 1)),
        ci_strs_a=np.asarray([reference_a ^ 1 ^ (1 << 2)]),
        ci_strs_b=np.asarray([reference_b]),
        norb=4,
        nelec=(2, 1),
    )
    with pytest.raises(ValueError, match="does not contain the EWF reference"):
        sci_state_to_cisd(missing_reference, cluster)

    zero_reference = SCIState(
        amplitudes=np.asarray([[0.0], [1.0]]),
        ci_strs_a=np.asarray([reference_a, reference_a ^ 1 ^ (1 << 2)]),
        ci_strs_b=np.asarray([reference_b]),
        norb=4,
        nelec=(2, 1),
    )
    with pytest.raises(ValueError, match="reference amplitude is too small"):
        sci_state_to_cisd(zero_reference, cluster)


def test_sparse_sci_adapter_never_constructs_the_full_ci_shape():
    """大组合维数下只分配 C1/C2；完整 alpha×beta FCI shape 被守卫禁止。"""

    # 48 个空间轨道正好对应本任务最大 96 qubit 线路。
    norb = 48
    nelec = (24, 20)
    cluster = _synthetic_uhf_cluster(norb, nelec)
    state = SCIState(
        amplitudes=np.ones((1, 1)),
        ci_strs_a=np.asarray([(1 << nelec[0]) - 1]),
        ci_strs_b=np.asarray([(1 << nelec[1]) - 1]),
        norb=norb,
        nelec=nelec,
    )
    full_ci_shape = (comb(norb, nelec[0]), comb(norb, nelec[1]))
    real_zeros = np.zeros

    def guarded_zeros(shape, *args, **kwargs):
        normalized_shape = (shape,) if isinstance(shape, int) else tuple(shape)
        if normalized_shape == full_ci_shape:
            raise AssertionError("完整 FCI 矩阵不应在稀疏适配器中分配。")
        return real_zeros(shape, *args, **kwargs)

    with (
        patch(
            "tyxonq.applications.chem.algorithms.sqd.ewf.np.zeros",
            side_effect=guarded_zeros,
        ),
        patch(
            "pyscf.fci.cistring.num_strings",
            side_effect=AssertionError("稀疏适配器不应计算完整 FCI shape。"),
        ),
    ):
        _, c1, c2 = sci_state_to_cisd(state, cluster)

    assert min(full_ci_shape) > 2_000_000_000
    assert c1[0].shape == (24, 24)
    assert c1[1].shape == (20, 28)
    assert c2[1].shape == (24, 20, 24, 28)


def test_rdm_only_adapter_needs_no_reference_and_preserves_convergence():
    """无 HF 行列式仍可传递密度；原 wf 入口继续拒绝，失败状态不被改写。"""
    cluster = _synthetic_uhf_cluster(4, (2, 1))
    state = SCIState(np.ones((1, 1)), np.array([6]), np.array([2]), 4, (2, 1))
    dm1s = state.rdm(1)
    dm2s = state.rdm(2)
    sci = SCIResult(
        energy=0.0, sci_state=state,
        orbital_occupancies=tuple(np.diag(x) for x in dm1s),
        rdm1s=dm1s, rdm2s=dm2s, converged=False,
    )
    adapted = sci_result_to_solver_result(sci, cluster, include_cisd=False)
    assert not adapted.converged
    assert adapted.reference_amplitude is None
    assert adapted.cisd_c1 is None and adapted.cisd_c2 is None
    _assert_spin_blocks_close(adapted.rdm1, dm1s, atol=0)
    with pytest.raises(ValueError, match="does not contain the EWF reference"):
        sci_result_to_solver_result(sci, cluster)
    with pytest.raises(TypeError, match="C1/C2"):
        intermediate_normalized_cisd(adapted, cluster)


def test_ewf_callback_full_space_rdm_only_and_lazy_wf():
    """同一闭壳层 FCI 基上，RDM-only 回调复现 DMET 能量且不调用 CISD。"""
    mol = gto.M(atom="Li 0 0 0; H 0 0 1.6", basis="sto-3g", verbose=0)
    mf = scf.RHF(mol).run()
    reference = EWF(mf, solver="FCI", bath_options={"bathtype": "full"})
    reference.kernel()
    calls = []

    def solve_fragment(fragment, cluster, reference_mf):
        calls.append(fragment.id)
        strings = tuple(cistring.make_strings(range(cluster.norb), n) for n in cluster.nelec)
        sci = solve_sci(strings, cluster.h_eff, cluster.eri, cluster.norb,
                        cluster.nelec, tol=1e-13, max_cycle=200)
        assert sci.converged
        return sci_result_to_solver_result(sci, cluster, include_cisd=False)

    emb = EWF(mf, bath_options={"bathtype": "full"},
              energy_functional="dmet", cluster_solver=solve_fragment)
    with patch("tyxonq.applications.chem.algorithms.ewf.driver.fragment_wf_correlation_energy",
               side_effect=AssertionError("RDM-only 不应计算 wf 能量")):
        emb.kernel()
    assert len(calls) == mol.natm
    assert emb.e_tot == pytest.approx(reference.get_dmet_energy(), abs=1e-9)
    assert all(x.e_corr_wf is None for x in emb.result.fragments)
    with pytest.raises(TypeError, match="C1/C2"):
        emb.get_wf_energy()

    # 原 FCI 路径在 dmet 后仍可按需计算 wf，保持公开 getter 的兼容。
    legacy = EWF(mf, solver="FCI", bath_options={"bathtype": "full"}, energy_functional="dmet")
    legacy.kernel()
    assert legacy.get_wf_energy() == pytest.approx(reference.e_tot, abs=1e-10)


def test_ewf_density_stops_before_assembly_on_failed_fragment():
    """未收敛片段不能进入密度优化流程。"""
    from tyxonq.applications.chem.algorithms.ewf.solver import solve_cluster

    mol = gto.M(atom="H 0 0 0; H 0 0 0.8", basis="sto-3g", verbose=0)
    mf = scf.RHF(mol).run()

    def failed(fragment, cluster, mf):
        return replace(solve_cluster(cluster, mf, method="FCI"), converged=False)

    emb = EWF(mf, cluster_solver=failed, energy_functional="density")
    with pytest.raises(RuntimeError, match="converged fragment"):
        emb.kernel()
    assert not emb.converged and emb.result is None

# Source: test_sqd_factorized_rdm.py
@pytest.mark.parametrize("algorithm", ["auto", "pyscf"])
@pytest.mark.parametrize("n,ne,cap", [(4,(1,1),2), (5,(3,2),6), (6,(2,4),9), (4,(4,4),1), (4,(2,0),3)])
def test_spin_blocks_match_pyscf(n, ne, cap, algorithm):
    rng = np.random.default_rng(1994)
    labels = tuple(np.sort(rng.permutation(cistring.make_strings(range(n),k))[:cap]) for k in ne)
    c = rng.normal(size=tuple(map(len,labels)))
    vec = selected_ci._as_SCIvector(c/np.linalg.norm(c), labels)
    report = {}
    spin = spin_rdms(vec, n, ne, report=report, algorithm=algorithm)
    assert report["algorithm"] == (
        "spin_links_fp64" if algorithm == "auto" and min(ne) > 0 else "pyscf_spin_blocks"
    )
    reference = selected_ci.make_rdm1s(vec,n,ne), selected_ci.make_rdm2s(vec,n,ne)
    for blocks, other in zip(spin, reference):
        for x, y in zip(blocks, other):
            np.testing.assert_allclose(x,y,rtol=0,atol=2e-14)
    d1, d2 = spin_sum(*spin)
    np.testing.assert_allclose(d1, selected_ci.make_rdm1(vec,n,ne), atol=2e-14)
    np.testing.assert_allclose(d2, selected_ci.make_rdm2(vec,n,ne), atol=2e-14)


def test_pyscf_golden_never_calls_factorized_contractions(monkeypatch):
    labels = (np.array([1]), np.array([1]))
    vec = selected_ci._as_SCIvector(np.ones((1, 1)), labels)

    def forbidden(*args, **kwargs):
        raise AssertionError("pure PySCF golden must not use production contractions")

    monkeypatch.setattr(
        "tyxonq.applications.chem.algorithms.sqd.gpu.rdm_factorized._one_spin", forbidden
    )
    monkeypatch.setattr(
        "tyxonq.applications.chem.algorithms.sqd.gpu.rdm_factorized._mixed", forbidden
    )
    report = {}
    spin_rdms(vec, 1, (1, 1), report=report, algorithm="pyscf")
    assert report["algorithm"] == "pyscf_spin_blocks"
    with pytest.raises(ValueError, match="RDM algorithm"):
        spin_rdms(vec, 1, (1, 1), algorithm="links")

# Source: test_sqd_pcm.py
class _DummyMol:
    """只提供 PCM 代数测试需要的 AO 接口。"""

    def nao_nr(self) -> int:
        return 1

    def intor_symmetric(self, name: str) -> np.ndarray:
        assert name == "int1e_ovlp"
        return np.eye(1)


class _TwoAOMol:
    """提供两个正交 AO，用于区分两个 SQD batch 的密度。"""

    def nao_nr(self) -> int:
        return 2

    def intor_symmetric(self, name: str) -> np.ndarray:
        assert name == "int1e_ovlp"
        return np.eye(2)


class _LinearPCM:
    """使用 V=0.1D 的确定性响应，便于检查外循环和续跑。"""

    method = ""
    eps = 0.0
    max_memory = 0

    def kernel(self, density: np.ndarray) -> tuple[float, np.ndarray]:
        potential = 0.1 * np.asarray(density)
        energy = 0.5 * float(np.einsum("ij,ji->", density, potential))
        return energy, potential


class _FixedSCIState:
    """固定闭壳层态，只实现 PCM driver 实际读取的接口。"""

    ci_strs_a = np.asarray([1], dtype=np.int64)
    ci_strs_b = np.asarray([1], dtype=np.int64)

    def spin_square(self) -> float:
        return 0.0


def _problem() -> pcm.PCMActiveSpaceProblem:
    return pcm.PCMActiveSpaceProblem(
        mol=_DummyMol(),  # type: ignore[arg-type]
        h1e_vacuum=np.asarray([[-1.0]]),
        eri_chemist=np.zeros((1, 1, 1, 1)),
        ecore_vacuum=0.0,
        active_mo_coeff=np.eye(1),
        inactive_core_mo_coeff=np.empty((1, 0)),
        nelec=(1, 1),
    )


def _two_ao_problem() -> pcm.PCMActiveSpaceProblem:
    """构造两个 batch 可产生不同 1-RDM 的最小活性空间问题。"""

    return pcm.PCMActiveSpaceProblem(
        mol=_TwoAOMol(),  # type: ignore[arg-type]
        h1e_vacuum=np.zeros((2, 2)),
        eri_chemist=np.zeros((2, 2, 2, 2)),
        ecore_vacuum=0.0,
        active_mo_coeff=np.eye(2),
        inactive_core_mo_coeff=np.empty((2, 0)),
        nelec=(1, 1),
    )


def _sqd_settings() -> pcm.PCMSQDSettings:
    return pcm.PCMSQDSettings(
        samples_per_batch=1,
        num_batches=1,
        max_iterations=1,
        max_dim=None,
        spin_sq=0.0,
    )


def _fake_run_sqd(
    one_body_tensor,
    _two_body_tensor,
    _samples,
    *,
    nuclear_repulsion_energy,
    **_kwargs,
):
    density = np.asarray([[2.0]])
    rdm1s = (np.asarray([[1.0]]), np.asarray([[1.0]]))
    return SimpleNamespace(
        energy=2.0 * float(np.asarray(one_body_tensor)[0, 0]),
        total_energy=(
            2.0 * float(np.asarray(one_body_tensor)[0, 0])
            + float(nuclear_repulsion_energy)
        ),
        sci_state=_FixedSCIState(),
        orbital_occupancies=(np.asarray([1.0]), np.asarray([1.0])),
        rdm1=density,
        rdm1s=rdm1s,
    )


def _scientific_trajectory(trajectory):
    timing_keys = {
        "pcm_input_seconds",
        "sqd_seconds",
        "pcm_output_seconds",
        "iteration_seconds",
    }
    return [
        {key: value for key, value in item.items() if key not in timing_keys}
        for item in trajectory
    ]


def test_pcm_public_api_and_method_aliases():
    assert sqd.PCMActiveSpaceProblem is pcm.PCMActiveSpaceProblem
    assert sqd.run_pcm_sqd_scrf is pcm.run_pcm_sqd_scrf
    assert pcm.canonical_pcm_method("CPCM") == "C-PCM"
    assert pcm.canonical_pcm_method("ief-pcm") == "IEF-PCM"

    with pytest.raises(ValueError, match="C-PCM/CPCM"):
        pcm.canonical_pcm_method("COSMO")


def test_pcm_density_projection_and_double_count_bookkeeping():
    problem = _problem()
    active_rdm1 = np.asarray([[2.0]])
    ao_rdm1 = pcm.build_ao_density(
        active_rdm1,
        problem.active_mo_coeff,
        problem.inactive_core_mo_coeff,
    )
    projected = pcm.project_ao_density_to_active(
        problem.mol,
        ao_rdm1,
        problem.active_mo_coeff,
        problem.inactive_core_mo_coeff,
    )
    bookkeeping = pcm.pcm_response_bookkeeping(
        problem,
        ao_rdm1,
        pcm_energy=0.2,
        vpcm_ao=np.asarray([[0.2]]),
    )

    np.testing.assert_allclose(projected, active_rdm1, atol=1.0e-14)
    assert bookkeeping["vpcm_full"] == pytest.approx(0.4)
    assert bookkeeping["double_count_correction"] == pytest.approx(-0.2)
    assert bookkeeping["dynamic_ecore"] == pytest.approx(-0.2)


def test_pcm_problem_and_settings_reject_invalid_inputs(monkeypatch):
    problem = _problem()
    invalid_problem = replace(problem, eri_chemist=np.zeros((1, 1, 1)))
    with pytest.raises(ValueError, match="eri_chemist shape"):
        invalid_problem.validate()

    monkeypatch.setattr(pcm, "run_sqd_fermion", _fake_run_sqd)
    samples = {"11": 1}
    with pytest.raises(ValueError, match="电子数迹"):
        pcm.run_pcm_sqd_scrf(
            problem,
            samples,
            np.asarray([[1.0]]),
            _sqd_settings(),
            pcm.PCMSCRFSettings(pcm_method="C-PCM", max_iterations=2),
            pcm_model=_LinearPCM(),
        )
    with pytest.raises(ValueError, match="mixing"):
        pcm.run_pcm_sqd_scrf(
            problem,
            samples,
            np.asarray([[2.0]]),
            _sqd_settings(),
            pcm.PCMSCRFSettings(pcm_method="C-PCM", max_iterations=2, mixing=0.0),
            pcm_model=_LinearPCM(),
        )


@pytest.mark.parametrize("method", ["C-PCM", "IEF-PCM"])
def test_pcm_checkpoint_resume_matches_uninterrupted_run(monkeypatch, method):
    monkeypatch.setattr(pcm, "run_sqd_fermion", _fake_run_sqd)
    problem = _problem()
    samples = {"11": 7}
    initial_rdm1 = np.asarray([[2.0]])
    occupancies = (np.asarray([1.0]), np.asarray([1.0]))
    full_settings = pcm.PCMSCRFSettings(pcm_method=method, max_iterations=3)

    full = pcm.run_pcm_sqd_scrf(
        problem,
        samples,
        initial_rdm1,
        _sqd_settings(),
        full_settings,
        initial_occupancies=occupancies,
        pcm_model=_LinearPCM(),
    )
    checkpoints: list[pcm.PCMSCRFCheckpoint] = []
    first_part = pcm.run_pcm_sqd_scrf(
        problem,
        samples,
        initial_rdm1,
        _sqd_settings(),
        replace(full_settings, max_iterations=1),
        initial_occupancies=occupancies,
        pcm_model=_LinearPCM(),
        iteration_callback=checkpoints.append,
    )
    resumed = pcm.run_pcm_sqd_scrf(
        problem,
        samples,
        None,
        _sqd_settings(),
        full_settings,
        pcm_model=_LinearPCM(),
        resume_from=first_part.checkpoint,
    )

    assert full.converged and resumed.converged
    assert len(checkpoints) == 1
    assert checkpoints[0].next_outer_iteration == 2
    assert samples == {"11": 7}
    assert resumed.total_energy == pytest.approx(full.total_energy, abs=1.0e-12)
    np.testing.assert_allclose(resumed.active_rdm1, full.active_rdm1, atol=1.0e-12)
    assert _scientific_trajectory(resumed.trajectory) == _scientific_trajectory(
        full.trajectory
    )

    with pytest.raises(ValueError, match="initial_active_rdm1 必须为 None"):
        pcm.run_pcm_sqd_scrf(
            problem,
            samples,
            initial_rdm1,
            _sqd_settings(),
            full_settings,
            pcm_model=_LinearPCM(),
            resume_from=first_part.checkpoint,
        )


def test_pcm_uses_batch_average_density_and_reports_lowest_batch(monkeypatch):
    """论文式外循环用 batch 平均密度更新反应场，但报告最低能 batch。"""

    density_first = np.diag([2.0, 0.0])
    density_second = np.diag([0.0, 2.0])
    results = [
        SimpleNamespace(
            energy=-1.0,
            total_energy=-0.8,
            sci_state=_FixedSCIState(),
            orbital_occupancies=(np.asarray([1.0, 0.0]), np.asarray([1.0, 0.0])),
            rdm1=density_first,
            rdm1s=(np.diag([1.0, 0.0]), np.diag([1.0, 0.0])),
        ),
        SimpleNamespace(
            energy=-0.9,
            total_energy=-0.7,
            sci_state=_FixedSCIState(),
            orbital_occupancies=(np.asarray([0.0, 1.0]), np.asarray([0.0, 1.0])),
            rdm1=density_second,
            rdm1s=(np.diag([0.0, 1.0]), np.diag([0.0, 1.0])),
        ),
    ]

    def fake_run_sqd(*_args, **kwargs):
        kwargs["callback"](results)
        return results[0]

    monkeypatch.setattr(pcm, "run_sqd_fermion", fake_run_sqd)
    callbacks: list[tuple[int, int, int]] = []
    result = pcm.run_pcm_sqd_scrf(
        _two_ao_problem(),
        {"1010": 2},
        np.eye(2),
        pcm.PCMSQDSettings(
            samples_per_batch=1,
            num_batches=2,
            max_iterations=1,
            max_dim=None,
            spin_sq=0.0,
        ),
        pcm.PCMSCRFSettings(pcm_method="C-PCM", max_iterations=1),
        pcm_model=_LinearPCM(),
        inner_iteration_callback=lambda outer, inner, batches: callbacks.append(
            (outer, inner, len(batches))
        ),
    )

    np.testing.assert_allclose(result.active_rdm1, np.eye(2), atol=1.0e-14)
    np.testing.assert_allclose(
        result.checkpoint.occupancies[0], np.asarray([0.5, 0.5]), atol=1.0e-14
    )
    assert result.sci_result is results[0]
    assert result.total_energy == pytest.approx(-1.0, abs=1.0e-14)
    assert result.trajectory[0]["batch_total_energies_hartree"] == pytest.approx(
        [-1.0, -0.9], abs=1.0e-14
    )
    assert callbacks == [(1, 1, 2)]

# Source: test_sqd_pyscf_solver.py
def _has_pyscf():
    try:
        import pyscf  # noqa: F401
        return True
    except Exception:
        return False


H2O_ATOM = "O 0 0 0; H 0 -0.757 0.587; H 0 0.757 0.587"
NCAS, NELECAS = 4, (2, 2)


def _all_cas_strings(ncas: int, n_elec: int) -> list[int]:
    """全 CAS 空间的行列式串（n 选 k 枚举）。"""
    return [sum(1 << o for o in occ) for occ in combinations(range(ncas), n_elec)]


def _build_mol():
    return gto.M(atom=H2O_ATOM, basis="sto-3g", verbose=0)


def _reference_gradients(mol):
    """stock CASCI 的能量与解析梯度。"""
    mf = scf.RHF(mol).run()
    mc = mcscf.CASCI(mf, NCAS, NELECAS)
    e_tot = mc.kernel()[0]
    _, de = mc.nuc_grad_method().as_scanner()(mol.atom_coords())
    return e_tot, np.asarray(de), mc


def _sqd_gradients(mol, ci_strs):
    """冻结子空间 SQD 的能量与解析梯度。"""
    mf = scf.RHF(mol).run()
    mc = mcscf.CASCI(mf, NCAS, NELECAS)
    mc.fcisolver = as_pyscf_solver(ci_strs=ci_strs)
    e_tot = mc.kernel()[0]
    _, de = mc.nuc_grad_method().as_scanner()(mol.atom_coords())
    return e_tot, np.asarray(de), mc


@pytest.mark.skipif(not _has_pyscf(), reason="PySCF not installed; skipping SQD solver tests.")
def test_sqd_full_cas_matches_stock_casci():
    """用例 1：冻结 = 全 CAS 时，SQD 与 stock CASCI 精确相等（无 ansatz 误差）。

    实测基准（§4.4 A）：dE = 1.563e-13、max|dGrad| = 1.892e-08。
    """
    mol = _build_mol()
    e_ref, de_ref, _ = _reference_gradients(mol)

    all_strs = _all_cas_strings(NCAS, 2)
    e_sqd, de_sqd, _ = _sqd_gradients(mol, (all_strs, all_strs))

    assert abs(e_sqd - e_ref) < 1e-9
    assert np.abs(de_sqd - de_ref).max() < 1e-6


@pytest.mark.skipif(not _has_pyscf(), reason="PySCF not installed; skipping SQD solver tests.")
def test_sqd_truncated_subspace_gradient_matches_finite_difference():
    """用例 2：冻结截断子空间内，解析梯度应与有限差分一致（Hellmann-Feynman）。

    实测基准（§4.4 B）：两个方向差 2.820e-07 / 5.767e-07。
    """
    mol = _build_mol()
    _, _, mc_ref = _reference_gradients(mol)

    # 全 CAS 的 CI 矩阵是 (nstr_a, nstr_b)；单重态下取对角幅值最大的 3 个串。
    all_strs = _all_cas_strings(NCAS, 2)
    ci_matrix = np.asarray(mc_ref.ci)
    diag_amps = np.abs(np.diagonal(ci_matrix))
    keep = np.argsort(diag_amps)[::-1][:3]
    trunc_strs = sorted(all_strs[i] for i in keep)
    assert len(trunc_strs) == 3

    coords = mol.atom_coords()
    scan_ref = _sqd_scanner_factory(trunc_strs)

    def energy_at(dz_atom: int, dz_axis: int, h_bohr: float) -> float:
        c = coords.copy()
        c[dz_atom, dz_axis] += h_bohr
        e, _ = scan_ref(c)
        return float(e)

    h = 1.89e-3  # ≈ 1e-3 Angstrom
    e0, de0 = scan_ref(coords)
    for atom_idx, axis in ((1, 2), (2, 1)):
        fd = (energy_at(atom_idx, axis, h) - energy_at(atom_idx, axis, -h)) / (2 * h)
        assert abs(de0[atom_idx, axis] - fd) < 1e-5


def _sqd_scanner_factory(trunc_strs):
    """构造冻结截断子空间的 scanner（独立于 interfaces 层，直接验证求解器）。"""
    from tyxonq.applications.chem.interfaces import qc_scanner

    return qc_scanner(
        H2O_ATOM,
        basis="sto-3g",
        active_space=(sum(NELECAS), NCAS),
        solver_kwargs={"ci_strs": (trunc_strs, trunc_strs)},
    )


@pytest.mark.skipif(not _has_pyscf(), reason="PySCF not installed; skipping SQD solver tests.")
def test_sqd_truncated_subspace_is_variational_upper_bound():
    """用例 3：截断子空间能量必须高于全 CAS（变分上界，符号正确）。

    实测基准（§4.4 B）：+3.037e-03 Hartree。
    """
    mol = _build_mol()
    _, _, mc_ref = _reference_gradients(mol)
    e_full = float(mc_ref.e_tot)

    all_strs = _all_cas_strings(NCAS, 2)
    diag_amps = np.abs(np.diagonal(np.asarray(mc_ref.ci)))
    keep = np.argsort(diag_amps)[::-1][:3]
    trunc_strs = sorted(all_strs[i] for i in keep)

    e_trunc, _, _ = _sqd_gradients(mol, (trunc_strs, trunc_strs))
    assert e_trunc > e_full
    assert e_trunc - e_full < 0.1  # 截断误差应在合理量级


@pytest.mark.skipif(not _has_pyscf(), reason="PySCF not installed; skipping SQD solver tests.")
def test_stochastic_subspace_rejected_by_scanner_guard():
    """用例 4：非冻结子空间模式必须被 qc_scanner 拒绝，除非显式放行。"""
    from tyxonq.applications.chem.interfaces import qc_scanner

    with pytest.raises(ValueError, match="non-smooth"):
        qc_scanner("H 0 0 0; H 0 0 1", active_space=(2, 2), subspace="refresh")

    # 显式放行时不应抛错（仅验证构造通过，不做随机采样）
    scan = qc_scanner(
        "H 0 0 0; H 0 0 1",
        active_space=(2, 2),
        subspace="adaptive",
        allow_discontinuous=True,
    )
    assert scan.subspace == "adaptive"


@pytest.mark.skipif(not _has_pyscf(), reason="PySCF not installed; skipping SQD solver tests.")
def test_lucj_sampler_bitstring_order_freezes_correct_hf_determinants():
    """用例 5：lucj_sampler 采样路径必须冻结到正确的低轨道 HF 行列式。

    回归防护（SQD_KNOWN_ISSUES.md）：TyxonQ/LUCJ raw order 位串 [alpha0..|beta0..]
    与 PySCF selected-CI 的 LSB 约定相反。修复前 lucj_sampler 直接返回 raw counts，
    经 bitstring_matrix_to_integers（MSB 优先）把 HF 串 0b0011=3 读成 0b1100=12，
    冻结到错误子空间，能量比全 CAS 高 ~3.02 Ha。修复后每个自旋半区先经
    reverse_bitstring_halves 反转（与 examples/chemistry/h2o_sqd.py 一致）。本用例直连
    lucj_sampler→run_sqd_fermion 采样分支（用例 1-4 只走显式 ci_strs 冻结路径）。

    实测基准（noise_p=0, shots=2048, seed=7，确定性）：
      冻结串 alpha=beta=[3]；SQD 能量 - 全 CAS = +7.44e-03 Ha。
    """
    mol = _build_mol()
    mf = scf.RHF(mol).run()
    e_full = float(mcscf.CASCI(mf, NCAS, NELECAS).kernel()[0])

    sampler = lucj_sampler(mf, n_layers=1, shots=2048, noise_p=0.0, seed=7)

    # 采样器直接输出必须是 SQD/PySCF order（反转后的 HF 串），而非 raw order。
    counts = sampler(None, None, NCAS, NELECAS)
    top_bitstring = max(counts, key=counts.get)
    assert top_bitstring == reverse_bitstring_halves("11001100") == "00110011"

    solver = as_pyscf_solver(
        subspace="frozen",
        sampler=sampler,
        sampler_kwargs={"samples_per_batch": 8, "num_batches": 4, "max_iterations": 5, "seed": 7},
    )
    mc = mcscf.CASCI(mf, NCAS, NELECAS)
    mc.fcisolver = solver
    e_sqd = float(mc.kernel()[0])

    # 冻结子空间必须含正确的 HF 行列式 3（0b0011），而非位序读反的 12（0b1100）。
    strs_a, strs_b = solver.frozen_strings
    assert 3 in {int(s) for s in strs_a}
    assert 3 in {int(s) for s in strs_b}
    assert 12 not in {int(s) for s in strs_a}

    # 能量接近全 CAS（+7.4e-03，变分上界）；位序读反会高出 ~1.4-3.0 Ha。
    assert 0.0 < e_sqd - e_full < 0.05

# Source: test_sqd_target_spin.py
def test_full_spin_residual_includes_amplitudes_outside_sampled_space():
    """嵌入完整 FCI 后用独立 PySCF 算符复核带符号的自旋翻转。"""
    n, electrons = 5, (3, 2)
    full = tuple(cistring.make_strings(range(n), e) for e in electrons)
    labels = (full[0][::2], full[1][1::3])
    coefficients = np.random.default_rng(47).normal(size=tuple(map(len, labels)))
    coefficients /= np.linalg.norm(coefficients)
    ix = np.ix_(*(np.searchsorted(f, s) for f, s in zip(full, labels)))
    embedded = np.zeros(tuple(map(len, full)))
    embedded[ix] = coefficients
    target = 0.75
    residual = spin_op.contract_ss(embedded, n, electrons) - target * embedded
    actual = full_spin_residual(coefficients.ravel(), _spin_blocks(labels), 0.25, target)
    assert actual == pytest.approx(np.linalg.norm(residual), abs=1e-12)
    assert actual > np.linalg.norm(residual[ix]) + 0.01


@pytest.mark.parametrize("n,strategy", [(2, "dense_target_subspace"), (9, "multistart_spin_filter")])
def test_target_triplet_matches_exact_lowest_energy(n, strategy):
    """非相互作用三重态至少在两个轨道上占据，默认初猜不能返回双占单重态。"""
    mx = pytest.importorskip("mlx.core")
    if not mx.metal.is_available():
        pytest.skip("Metal GPU unavailable")
    from tyxonq.applications.chem.algorithms.sqd.gpu.api import solve_sci_gpu

    labels = tuple(cistring.make_strings(range(n), 1) for _ in range(2))
    h = np.diag(0.2 * np.arange(n))
    result, report = solve_sci_gpu(labels, h, np.zeros((n,) * 4), n, (1, 1),
                                   backend="metal", spin_sq=2., spin_shift=10.)
    assert report["resolved_backend"] == "metal"
    assert report["target_search_strategy"] == strategy
    assert report["target_spin_verified"]
    assert report["target_spin_residual"] <= 1e-4
    assert result.energy == pytest.approx(0.2, abs=1e-5)
    assert result.spin_square() == pytest.approx(2.0, abs=1e-5)


def test_metal_rejects_space_without_pure_triplet():
    """只有 a0 b1，缺少 a1 b0，不能用它表示纯三重态。"""
    mx = pytest.importorskip("mlx.core")
    if not mx.metal.is_available():
        pytest.skip("Metal GPU unavailable")
    from tyxonq.applications.chem.algorithms.sqd.gpu.api import solve_sci_gpu

    with pytest.raises(RuntimeError, match="no state with the requested target spin"):
        solve_sci_gpu((np.array([1]), np.array([2])), np.diag([0., .2]),
                      np.zeros((2,) * 4), 2, (1, 1), backend="metal", spin_sq=2.)


def test_correct_spin_mean_can_hide_mixed_total_spins():
    """单重态与五重态混合的期望可恰等于三重态，但物理残差不为零。"""
    n, electrons = 4, (2, 2)
    labels = tuple(cistring.make_strings(range(n), e) for e in electrons)
    size = len(labels[0]) * len(labels[1])
    s2 = np.column_stack([spin_op.contract_ss(c.reshape(6, 6), n, electrons).ravel()
                          for c in np.eye(size)])
    _, eigenvectors = np.linalg.eigh(s2)
    mixed = np.sqrt(2/3) * eigenvectors[:, 0] + np.sqrt(1/3) * eigenvectors[:, -1]
    assert mixed @ s2 @ mixed == pytest.approx(2.0)
    assert full_spin_residual(mixed, _spin_blocks(labels), 0., 2.) == pytest.approx(np.sqrt(8.))


def test_degenerate_target_roots_are_identified_by_their_joint_subspace():
    """两个最低三重态简并时，检验对简并子空间的总重叠。"""
    mx = pytest.importorskip("mlx.core")
    if not mx.metal.is_available():
        pytest.skip("Metal GPU unavailable")
    from tyxonq.applications.chem.algorithms.sqd.gpu.api import solve_sci_gpu

    n, electrons = 3, (1, 1)
    labels = tuple(cistring.make_strings(range(n), 1) for _ in range(2))
    result, _ = solve_sci_gpu(labels, np.diag([0., .2, .2]), np.zeros((n,) * 4),
                              n, electrons, backend="metal", spin_sq=2.)
    v = result.sci_state.amplitudes
    overlap = sum((v[0, p] - v[p, 0])**2 / 2 for p in (1, 2))
    assert result.energy == pytest.approx(.2)
    assert overlap == pytest.approx(1., abs=1e-6)


@pytest.mark.parametrize("electrons", [(1, 1), (2, 0)])
def test_metal_hamiltonian_scalar_shift_covariance(electrons):
    """固定 N 下 h→h+kI 只令能量移动 Nk，系数、密度和原 Hamiltonian 残差应保持。"""
    mx = pytest.importorskip("mlx.core")
    if not mx.metal.is_available():
        pytest.skip("Metal GPU unavailable")
    from tyxonq.applications.chem.algorithms.sqd.gpu.api import solve_sci_gpu

    n = 3
    labels = tuple(cistring.make_strings(range(n), e) for e in electrons)
    h = np.array([[-1.02, .08, .03], [.08, -.32, -.06], [.03, -.06, .2]])
    eri = np.zeros((n,) * 4)
    kwargs = dict(backend="metal", tolerance=1e-6, operator_residual_tolerance=4e-6)
    base, ref = solve_sci_gpu(labels, h, eri, n, electrons, **kwargs)
    shift = 1.0e4
    translated, measured = solve_sci_gpu(labels, h + shift*np.eye(n), eri, n, electrons, **kwargs)
    delta = sum(electrons) * shift
    assert translated.energy - base.energy == pytest.approx(delta, abs=1e-7)
    assert measured["physical_rayleigh_energy_hartree"] - ref["physical_rayleigh_energy_hartree"] == pytest.approx(delta, abs=2e-6)
    assert measured["hamiltonian_energy_offset_hartree"] - ref["hamiltonian_energy_offset_hartree"] == pytest.approx(delta)
    assert measured["pyscf_operator_residual_norm"] <= 4e-6
    np.testing.assert_allclose(translated.rdm1, base.rdm1, atol=2e-6, rtol=0)
    np.testing.assert_allclose(translated.rdm2, base.rdm2, atol=2e-6, rtol=0)


@pytest.mark.parametrize("high", [False, True])
def test_unconstrained_root_obeys_determinant_variational_bound(high):
    """两个互不耦合的行列式都是精确根；双占高能轨道必须触发定向重试。"""
    mx = pytest.importorskip("mlx.core")
    if not mx.metal.is_available():
        pytest.skip("Metal GPU unavailable")
    from tyxonq.applications.chem.algorithms.sqd.fermion import SCIState
    from tyxonq.applications.chem.algorithms.sqd.gpu.api import solve_sci_gpu

    labels = np.array([1, 2]), np.array([1, 2])
    v = np.zeros((2, 2))
    v[int(high), int(high)] = 1.
    initial = SCIState(v, *labels, 2, (1,1))
    # 同时检查报告使用原始物理能量，判断在平移后数值尺度内进行。
    result, report = solve_sci_gpu(labels, np.diag([10., 11.]), np.zeros((2,)*4),
                                   2, (1,1), backend="metal", initial_state=initial)
    assert result.energy == pytest.approx(20., abs=1e-7)
    assert report["determinant_upper_bound_hartree"] == pytest.approx(20.)
    assert report["first_candidate_rayleigh_hartree"] == pytest.approx(22. if high else 20.)
    assert report["determinant_bound_labels"] == [1, 1]
    assert report["initial_guess_kind"] == "projected_explicit"
    assert report["determinant_bound_retries"] == int(high)
    assert report["retry_davidson_h_matvecs"] == int(high)
    assert report["retry_davidson_iterations"] == int(high)
    assert (report["retry_seconds"] > 0) == high
    if high:
        assert report["initial_guess_dominant_labels"] == [2, 2]
        assert report["initial_guess_dominant_weight"] == pytest.approx(1.)


def test_unconstrained_root_rejects_second_bound_violation(monkeypatch):
    mx = pytest.importorskip("mlx.core")
    if not mx.metal.is_available():
        pytest.skip("Metal GPU unavailable")
    from tyxonq.applications.chem.algorithms.sqd.fermion import SCIState
    from tyxonq.applications.chem.algorithms.sqd.gpu.api import solve_sci_gpu
    from tyxonq.numerics.sbd import metal

    davidson = metal.davidson_lowest
    def always_high(hc, diagonal, **kwargs):
        kwargs["initial_vector"] = mx.array([0., 0., 0., 1.])
        return davidson(hc, diagonal, **kwargs)

    monkeypatch.setattr(metal, "davidson_lowest", always_high)
    labels = np.array([1,2]), np.array([1,2])
    initial = SCIState(np.array([[0., 0.], [0., 1.]]), *labels, 2, (1,1))
    with pytest.raises(RuntimeError, match="variational upper bound.*retries=1"):
        solve_sci_gpu(labels, np.diag([0., 1.]), np.zeros((2,)*4), 2, (1,1),
                      backend="metal", initial_state=initial)
