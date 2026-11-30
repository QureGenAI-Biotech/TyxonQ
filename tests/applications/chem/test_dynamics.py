"""Merged subsystem tests; test cases and assertions retain their original semantics."""

from __future__ import annotations

import numpy as np
import tyxonq as tq
from tyxonq.applications.chem.dynamics.models import sbm
from tyxonq.applications.chem.dynamics.evolution import DynamicsNumericRuntime
from renormalizer import Op
import pytest
from tyxonq.applications.chem.dynamics import DynamicsNumericRuntime
from tyxonq.applications.chem.dynamics.observables import bitstring_to_state, build_pauli_matrix, pauli_expectation, site_populations, state_to_bitstring
from tyxonq.applications.chem.dynamics.exact import correlation_exact, evolve_exact, expectation_trajectory
from tyxonq.applications.chem.dynamics.circuits import build_trotter_circuit, measure_pauli_expectation, trotter_expectation_trajectory, trotter_ops
from tyxonq.applications.chem.dynamics.spectroscopy import apply_window, correlation_to_spectrum, error_metrics
from tyxonq.applications.chem.dynamics.exciton_dynamics import ballistic_velocity, diffusion_length, diffusivity_from_msd, mean_squared_displacement, mobility_from_diffusivity, population_trajectory, rabi_frequency_two_site
from tyxonq.applications.chem.dynamics.models.exciton import frenkel_chain, two_site_dimer
from tyxonq.applications.chem.dynamics.observables import build_pauli_matrix
import runpy
from tyxonq.applications.chem.dynamics.circuits import measure_pauli_expectation
from tyxonq.applications.chem.dynamics.floquet import autocorrelator_from_payload, autocorrelator_items, build_floquet_dtc_circuit, nearest_neighbor_edges, neel_bitstring, sample_dtc_disorder
from tyxonq.core.ir.circuit import Circuit
import importlib.util
from tyxonq.applications.chem.dynamics.models.pes import tully_model
from tyxonq.applications.chem.dynamics.ehrenfest import run_ehrenfest
from tyxonq.applications.chem.dynamics.surface_hopping import run_fssh
from tyxonq.applications.chem.dynamics.exact import correlation_exact, kicked_evolution
from tyxonq.applications.chem.dynamics.observables import pauli_expectation
from tyxonq.applications.chem.dynamics.spectroscopy import correlation_to_spectrum
from tyxonq.applications.chem.dynamics.models.spin_lattice import heisenberg_chain
from tyxonq.applications.chem.dynamics.observables import build_pauli_matrix, pauli_expectation
from tyxonq.applications.chem.dynamics.sqw import SQW_RESULT_SCHEMA, compute_spin_correlations, compute_sqw

# Source: test_dynamics_numeric_equiv_smoke.py
def test_dynamics_numeric_sbm_small_smoke():
    # tiny spin-boson model
    nmode = 1
    omega_list = [0.5]
    nlevels = [2]
    g_list = [0.1]
    epsilon = 0.2
    delta = 0.3

    # avoid Op.product(np.product) path by building simple non-multiplied terms
    ham_terms = [
        Op("sigma_z", "spin", epsilon),
        Op(r"b^\dagger b", "v0", omega_list[0]),
    ]
    basis = sbm.get_basis(omega_list, nlevels)

    runtime = DynamicsNumericRuntime(
        ham_terms,
        basis,
        boson_encoding="gray",
        init_condition={"spin": 0},
        n_layers=1,
        eps=1e-6,
    )

    # shapes
    assert runtime.h.shape[0] == len(runtime.state_list[0])
    assert runtime.params.shape == (runtime.n_params,)

    # single Euler step should produce finite params/state
    theta0 = runtime.params.copy()
    new_params = runtime.step_vqd(0.05)
    assert np.all(np.isfinite(new_params))
    assert np.all(np.isfinite(runtime.state_list[-1]))

    # energy expectation should be real
    state = runtime.state_list[-1]
    e = state.conj().T @ (runtime.h @ state)
    assert abs(e.imag) < 1e-8

# Source: test_qd_exact_circuits.py
# ------------------------------------------------------------------ #
# observables（QD-RB3：LSB 约定 + 矩阵正确性）
# ------------------------------------------------------------------ #
def test_build_pauli_matrix_lsb_order():
    """X0（qubit 0）= kron(I, X)（q0 为最右因子/LSB）。"""
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    I = np.eye(2, dtype=complex)
    mat = build_pauli_matrix([(1.0, [("X", 0)])], 2)
    assert np.allclose(mat, np.kron(I, X))
    mat1 = build_pauli_matrix([(1.0, [("X", 1)])], 2)
    assert np.allclose(mat1, np.kron(X, I))


def test_bitstring_roundtrip_lsb():
    """位串右端 = qubit 0（"10" → q0=0,q1=1）。"""
    psi = bitstring_to_state("10", 2)
    assert abs(psi[0b10]) == 1.0
    assert state_to_bitstring(psi, 2) == "10"


def test_site_populations_and_expectation():
    psi = (bitstring_to_state("10", 2) + bitstring_to_state("01", 2)) / np.sqrt(2)
    pops = site_populations(psi, 2)
    assert np.allclose(pops, 0.5)  # 每个 site 各 0.5
    val = pauli_expectation(psi, [(1.0, [("Z", 0)])], 2)
    assert abs(val) < 1e-12  # 均衡叠加 → ⟨Z0⟩=0


# ------------------------------------------------------------------ #
# exact（谱投影演化 vs expm；能量守恒）
# ------------------------------------------------------------------ #
def test_evolve_exact_matches_expm():
    from scipy.linalg import expm

    ham = [(0.5, [("Z", 0), ("Z", 1)]), (0.3, [("X", 0)]), (0.2, [("Y", 1)])]
    psi0 = bitstring_to_state("01", 2)
    times = [0.0, 0.3, 0.7, 1.1]
    states = evolve_exact(ham, psi0, times, 2)
    H = build_pauli_matrix(ham, 2)
    for i, t in enumerate(times):
        ref = expm(-1j * t * H) @ psi0
        assert np.allclose(states[i], ref, atol=1e-12)


def test_energy_conservation_and_correlation_at_origin():
    ham = [(0.4, [("X", 0), ("X", 1)]), (0.6, [("Z", 0)])]
    psi0 = bitstring_to_state("10", 2)
    times = np.linspace(0.0, 2.0, 41)
    traj = expectation_trajectory(ham, ham, psi0, times, 2)
    assert np.allclose(traj, traj[0], atol=1e-10), "H 期望应守恒（能量）"
    A = [(1.0, [("X", 0)])]
    C = correlation_exact(A, A, ham, psi0, times, 2)
    assert abs(C[0].imag) < 1e-12  # C(0)=⟨A²⟩ 实数


# ------------------------------------------------------------------ #
# circuits（QD-RB2/RB3：Trotter vs 数值交叉）
# ------------------------------------------------------------------ #
def test_trotter_vs_exact_single_qubit():
    """H=0.7 Z0，|+> 初态：⟨X(t)⟩=cos(1.4 t)；线路档对齐数值（采样噪声内）。"""
    from tyxonq.core.ir.circuit import Circuit

    ham = [(0.7, [("Z", 0)])]
    x_obs = [(1.0, [("X", 0)])]
    psi0 = np.zeros(4, dtype=complex)
    psi0[0] = psi0[1] = 1 / np.sqrt(2)
    times = [0.0, 0.5, 1.0, 1.5, 2.0]
    num = expectation_trajectory(ham, x_obs, psi0, times, 2)
    assert np.allclose(num, np.cos(1.4 * np.asarray(times)), atol=1e-9)
    dt = 0.05
    circ_sim = []
    for t in times:
        circ = Circuit(2)
        circ.ops.append(("h", 0))
        for _ in range(int(round(t / dt))):
            circ.ops.extend(trotter_ops(ham, dt))
        circ_sim.append(measure_pauli_expectation(circ, x_obs, 2, shots=65536))
    # 容差 = 采样噪声（σ≈1/√65536≈0.004；含 3σ 余量）
    assert np.allclose(circ_sim, num, atol=2e-2)


def test_trotter_vs_exact_two_qubit_coupled():
    """H=0.5 Z0Z1+0.3 X0+0.2 X1：整段 Trotter 线路 vs expm 轨迹（含初态制备）。"""
    ham = [(0.5, [("Z", 0), ("Z", 1)]), (0.3, [("X", 0)]), (0.2, [("X", 1)])]
    obs = [(1.0, [("Z", 0), ("Z", 1)])]
    psi0 = bitstring_to_state("01", 2)  # q0=1
    times = [0.0, 0.4, 0.8, 1.2]
    num = expectation_trajectory(ham, obs, psi0, times, 2)
    traj = trotter_expectation_trajectory(
        ham, obs, times, 2, dt=0.01, init_bitstring="01", shots=16384
    )
    # 容差 = 采样噪声（σ≈1/√16384≈0.008）+ 一阶 Trotter 离散误差
    assert np.allclose(traj, num, atol=2e-2)


def test_first_order_trotter_error_scales_with_dt():
    """一阶 Trotter 细化应降低误差；shots=0 排除采样涨落干扰。"""
    ham = [(0.5, [("Z", 0), ("Z", 1)]), (0.3, [("X", 0)]), (0.2, [("X", 1)])]
    obs = [(1.0, [("Z", 0), ("Z", 1)])]
    psi0 = bitstring_to_state("01", 2)
    times = np.array([0.0, 0.4, 0.8, 1.2])
    reference = expectation_trajectory(ham, obs, psi0, times, 2)
    errors = []
    for dt in (0.2, 0.1, 0.05):
        actual = trotter_expectation_trajectory(
            ham, obs, times, 2, dt=dt, init_bitstring="01", shots=0
        )
        errors.append(float(np.max(np.abs(actual - reference))))
    assert errors[0] > errors[1] > errors[2]
    assert errors[0] / errors[1] == pytest.approx(4.0, rel=0.05)
    assert errors[1] / errors[2] == pytest.approx(4.0, rel=0.05)


def test_bitorder_gate_z0_flips_on_x_at_q0():
    """QD-RB3 门：x@q0 → ⟨Z0⟩=-1、⟨Z1⟩=+1（counts 聚合与数值约定一致）。"""
    from tyxonq.core.ir.circuit import Circuit

    circ = Circuit(2)
    circ.ops.append(("x", 0))
    z0 = measure_pauli_expectation(circ, [(1.0, [("Z", 0)])], 2, shots=4096)
    z1 = measure_pauli_expectation(circ, [(1.0, [("Z", 1)])], 2, shots=4096)
    assert z0 == pytest.approx(-1.0, abs=1e-9)
    assert z1 == pytest.approx(1.0, abs=1e-9)


def test_build_trotter_circuit_init_bitstring_validation():
    ham = [(0.5, [("Z", 0)])]
    with pytest.raises(ValueError):
        build_trotter_circuit(ham, 2, 0.1, 3, init_bitstring="010")  # 长度不符
    with pytest.raises(ValueError):
        build_trotter_circuit(ham, 2, 0.1, 3, init_bitstring="0a")  # 非二进制
    circ = build_trotter_circuit(ham, 2, 0.1, 0, init_bitstring="10")
    assert any(op[0] == "x" for op in circ.ops)


# ------------------------------------------------------------------ #
# spectroscopy（谱峰位 vs 已知频率）
# ------------------------------------------------------------------ #
def test_correlation_to_spectrum_peak_position():
    """二能级能隙 0.7：⟨X0(t)⟩~cos(0.7t) 的关联谱峰位 ≈ 0.7。"""
    ham = [(0.35, [("Z", 0)])]
    A = [(1.0, [("X", 0)])]
    psi0 = np.zeros(4, dtype=complex)
    psi0[0] = psi0[1] = 1 / np.sqrt(2)
    times = np.linspace(0.0, 60.0, 1201)
    C = correlation_exact(A, A, ham, psi0, times, 2).real
    freqs, spec = correlation_to_spectrum(C, times, window="hann", n_frequency=4001)
    peak = float(freqs[int(np.argmax(spec))])
    # 容差 = 频率网格分辨率 + Hann 主瓣宽（2/T≈0.033）
    assert abs(peak - 0.7) < 0.05, f"谱峰 {peak} 应在能隙 0.7 附近"


def test_apply_window_variants():
    times = np.linspace(0.0, 1.0, 101)
    corr = np.cos(4.0 * times)
    for w in ("none", "hann", "gaussian"):
        out = apply_window(corr, times, window=w)
        assert out.shape == corr.shape
    with pytest.raises(ValueError):
        apply_window(corr, times, window="bogus")


def test_error_metrics_keys():
    m = error_metrics(np.zeros(3), np.ones(3))
    assert set(m) == {"max_abs", "rmse", "relative_l2"}
    assert m["max_abs"] == 1.0


# ------------------------------------------------------------------ #
# pulse_dynamics（数值档链 + 编排层守卫）
# ------------------------------------------------------------------ #
def test_pulse_dynamics_numeric_and_guards():
    """数值档走 prog.state；非 PulseProgram/非法 provider 被拒绝。"""
    from tyxonq.applications.chem.dynamics import evolve_with_pulses
    from tyxonq.core.ir.pulse import PulseProgram

    prog = PulseProgram(1)
    prog.gaussian(0, amp=0.3, duration=100, sigma=25.0)
    out = evolve_with_pulses(prog)  # 数值档默认
    assert out["schema"] == "tyxonq.qd.pulse.v1"
    assert out["mode"] == "numeric"
    assert np.asarray(out["state"]).size >= 2
    with pytest.raises(TypeError):
        evolve_with_pulses("not-a-program")
    with pytest.raises(ValueError):
        evolve_with_pulses(prog, provider="bogus-vendor")


def test_dynamics_lazy_exports():
    """PEP 562 惰性导出生效 + 未知属性 AttributeError。"""
    import tyxonq.applications.chem.dynamics as dyn

    for name in ("evolve_exact", "correlation_to_spectrum", "evolve_with_pulses",
                 "site_populations", "build_trotter_circuit"):
        assert callable(getattr(dyn, name))
    with pytest.raises(AttributeError):
        getattr(dyn, "no_such_symbol")

# Source: test_qd_exciton.py
def test_dimer_rabi_analytic_zero_detuning():
    """零失谐二聚体：P_0(t)=cos^2(Jt)，机器精度对照解析。"""
    J = 0.5
    model = two_site_dimer(hopping=J, detuning=0.0)
    times = np.linspace(0.0, 3.0, 61)
    out = population_trajectory(model, times, site0=0)
    pops = out["populations"]
    expected = np.cos(J * times) ** 2
    assert np.allclose(pops[:, 0], expected, atol=1e-10)
    assert np.allclose(pops.sum(axis=1), 1.0, atol=1e-12)
    assert rabi_frequency_two_site(J, 0.0) == pytest.approx(2 * J)


def test_dimer_rabi_with_detuning():
    """失谐二聚体：振荡频率 2sqrt(J^2+(delta/2)^2)，振幅 <1。"""
    J, delta = 0.5, 0.3
    model = two_site_dimer(hopping=J, detuning=delta)
    times = np.linspace(0.0, 6.0, 121)
    out = population_trajectory(model, times, site0=0)
    pops = out["populations"]
    k = rabi_frequency_two_site(J, delta)
    amp = J ** 2 / (J ** 2 + (delta / 2.0) ** 2)
    expected = 1.0 - amp * np.sin(k * times / 2.0) ** 2
    assert np.allclose(pops[:, 0], expected, atol=1e-10)
    assert pops[:, 1].max() < 0.999


def test_frenkel_chain_eigenvalues_analytic():
    """开边界纯净链：ED 本征值 = 2J cos(k pi/(n+1))（单激子子空间）。"""
    n, J = 5, 0.7
    model = frenkel_chain(n, hopping=J, epsilon=0.0)
    H = build_pauli_matrix(model.pauli_items(), n)
    single_exciton = np.zeros((n, n))
    for a in range(n):
        for b in range(n):
            idx_a, idx_b = 1 << a, 1 << b
            single_exciton[a, b] = H[idx_a, idx_b].real
    evals = np.sort(np.linalg.eigvalsh(single_exciton))
    expected = np.sort([2 * J * np.cos(k * np.pi / (n + 1)) for k in range(1, n + 1)])
    assert np.allclose(evals, expected, atol=1e-12)


def test_frenkel_chain_identity_offset():
    """identity 偏移：整体能移 epsilon 不改变布居动力学。"""
    m1 = frenkel_chain(4, hopping=0.5, epsilon=0.0)
    m2 = frenkel_chain(4, hopping=0.5, epsilon=3.0)
    times = np.linspace(0, 2.0, 21)
    p1 = population_trajectory(m1, times)["populations"]
    p2 = population_trajectory(m2, times)["populations"]
    assert np.allclose(p1, p2, atol=1e-10)


def test_population_numeric_vs_circuits():
    """n=4 纯净链：线路档（Trotter）布居与数值精确档一致。

    容差 = 采样噪声 + 一阶 Trotter 误差（独立细步长 dt_trotter=0.02
    抑制 Trotter 误差后，残差以采样噪声为主）。
    """
    model = frenkel_chain(4, hopping=0.5, epsilon=0.0)
    times = np.linspace(0.0, 2.0, 21)
    num = population_trajectory(model, times)
    circ = population_trajectory(
        model, times, provider="simulator", shots=32768, dt_trotter=0.02
    )
    assert np.allclose(circ["populations"], num["populations"], atol=2e-2)


def test_msd_ballistic_and_diffusion_length():
    """MSD(0)=0；纯净链短时 ballistic；L_D=sqrt(MSD(tau)) 手算对照。"""
    model = frenkel_chain(5, hopping=0.5)
    times = np.linspace(0.0, 2.0, 41)
    out = population_trajectory(model, times)
    msd = mean_squared_displacement(out["populations"], out["site0"])
    assert abs(msd[0]) < 1e-12
    assert np.all(msd[1:] >= 0)
    v = ballistic_velocity(out["populations"], times, out["site0"])
    assert 0 < v < 10.0
    tau = 1.0
    ld = diffusion_length(out["populations"], times, tau, out["site0"])
    assert ld["L_D"] == pytest.approx(np.sqrt(float(np.interp(tau, times, msd))))
    assert not ld["extrapolated"]
    ld_ex = diffusion_length(out["populations"], times, 99.0, out["site0"])
    assert ld_ex["extrapolated"]


def test_mobility_einstein_conversion():
    """mu = D/(k_B T)（原子单位）。"""
    D, T = 2.0, 300.0
    mu = mobility_from_diffusivity(D, T)
    kB = 3.166811563e-6
    assert mu == pytest.approx(D / (kB * T))
    with pytest.raises(ValueError):
        mobility_from_diffusivity(D, 0.0)


def test_diffusivity_requires_enough_points():
    model = frenkel_chain(3, hopping=0.5)
    times = np.linspace(0, 1.0, 5)
    out = population_trajectory(model, times)
    with pytest.raises(ValueError):
        diffusivity_from_msd(out["populations"], times[:2])


def test_disorder_seed_reproducible():
    """无序种子可复现。"""
    m1 = frenkel_chain(4, hopping=0.5, disorder_sigma=0.2, seed=42)
    m2 = frenkel_chain(4, hopping=0.5, disorder_sigma=0.2, seed=42)
    assert np.allclose(m1.site_energies, m2.site_energies)
    m3 = frenkel_chain(4, hopping=0.5, disorder_sigma=0.2, seed=7)
    assert not np.allclose(m1.site_energies, m3.site_energies)

# Source: test_qd_floquet.py
def _exact_autocorrelator(circuit, initial):
    return measure_pauli_expectation(
        circuit, autocorrelator_items(initial), n_qubits=circuit.num_qubits, shots=0,
    )


def test_floquet_initial_neel_and_zero_cycle():
    initial = neel_bitstring(6)
    assert initial == "101010"
    circuit = build_floquet_dtc_circuit(6, 0, 0.94, np.zeros(6), np.zeros(5))
    assert _exact_autocorrelator(circuit, initial) == pytest.approx(1.0, abs=1e-12)
    items = autocorrelator_items(initial)
    assert [coeff for coeff, _ in items] == pytest.approx(np.array([1, -1, 1, -1, 1, -1]) / 6)


def test_single_qubit_floquet_matches_exact_kick_solution():
    for cycle in range(5):
        circuit = build_floquet_dtc_circuit(1, cycle, 1.0, [0.0], [])
        assert _exact_autocorrelator(circuit, "0") == pytest.approx((-1) ** cycle, abs=1e-12)
        circuit = build_floquet_dtc_circuit(1, cycle, 0.5, [0.0], [])
        expected = np.cos(cycle * 0.5 * np.pi)
        assert _exact_autocorrelator(circuit, "0") == pytest.approx(expected, abs=1e-12)


def test_diagonal_floquet_preserves_computational_neel_state():
    h = np.array([0.3, -0.8, 1.1])
    phi = np.array([-2.0, -1.3])
    initial = neel_bitstring(3)
    for cycle in (0, 1, 4):
        circuit = build_floquet_dtc_circuit(3, cycle, 0.0, h, phi)
        assert _exact_autocorrelator(circuit, initial) == pytest.approx(1.0, abs=1e-12)


def test_disorder_is_seed_reproducible_and_ranges_match_paper():
    h1, phi1, edges = sample_dtc_disorder(5, 123)
    h2, phi2, _ = sample_dtc_disorder(5, 123)
    h3, _, _ = sample_dtc_disorder(5, 124)
    np.testing.assert_array_equal(h1, h2)
    np.testing.assert_array_equal(phi1, phi2)
    assert not np.array_equal(h1, h3)
    assert edges == nearest_neighbor_edges(5)
    assert np.all((h1 >= -np.pi) & (h1 <= np.pi))
    assert np.all((phi1 >= -1.5 * np.pi) & (phi1 <= -0.5 * np.pi))


def test_counts_autocorrelator_uses_common_bit_order_postprocessing():
    initial = neel_bitstring(4)
    measured_initial = initial[::-1]
    assert autocorrelator_from_payload({"result": {measured_initial: 100}}, initial) == pytest.approx(1.0)
    flipped = "".join("1" if ch == "0" else "0" for ch in measured_initial)
    assert autocorrelator_from_payload({"result": {flipped: 100}}, initial) == pytest.approx(-1.0)


def test_q10_manifest_costs_and_mock_qz03_pilot(tmp_path, monkeypatch):
    q10 = runpy.run_path("examples/quantum_dynamics/qd/q10_qz03_floquet_dtc.py", run_name="q10_test")
    manifest = q10["create_manifest"](tmp_path, shots=20)
    cost = manifest["config"]["cost_estimate"]
    assert cost["pilot_circuits"] == 8
    assert cost["pilot_shots"] == 160
    assert cost["batch_circuits"] == 264
    assert cost["batch_shots"] == 5280
    assert len(manifest["config"]["physical_qubits"]) == 20

    small = q10["small_scale_report"](tmp_path)
    assert small["initial_autocorrelator_max_error"] < 1e-12
    assert len(small["curves"]) == 10

    submissions = []
    initial = neel_bitstring(20)

    def fake_run(self, **kwargs):
        submissions.append((self, kwargs))
        return {
            "result": {initial[::-1]: 20},
            "result_meta": {"job_id": f"mock-{len(submissions)}"},
            "uni_status": "completed",
        }

    monkeypatch.setattr(Circuit, "run", fake_run)
    with pytest.raises(PermissionError, match="明确"):
        q10["collect_hardware"](
            mode="pilot", device="QZ03", confirmed=False,
            data_dir=tmp_path, shots=20,
        )
    assert not submissions

    records = q10["collect_hardware"](
        mode="pilot", device="QZ03", confirmed=True,
        data_dir=tmp_path, shots=20,
    )
    assert len(records) == 8
    assert len(submissions) == 8
    for _, kwargs in submissions:
        assert kwargs["provider"] == "lqcloud"
        assert kwargs["device"] == "QZ03"
        assert kwargs["physical_qubits"] == manifest["config"]["physical_qubits"]
        assert kwargs["wait_async_result"] is True
    assert all(item["error_mitigation"] == "none" for item in records)
    assert all(sum(item["counts"].values()) == 20 for item in records)

    resumed = q10["collect_hardware"](
        mode="pilot", device="QZ03", confirmed=True,
        data_dir=tmp_path, shots=20,
    )
    assert len(resumed) == 8
    assert len(submissions) == 8

    with pytest.raises(PermissionError, match="人工审核"):
        q10["collect_hardware"](
            mode="batch", device="QZ03", confirmed=True,
            data_dir=tmp_path, shots=20, pilot_reviewed=False,
        )
    assert len(submissions) == 8


def test_q10_failed_pilot_cannot_open_batch(tmp_path, monkeypatch):
    q10 = runpy.run_path("examples/quantum_dynamics/qd/q10_qz03_floquet_dtc.py", run_name="q10_failed_test")
    q10["create_manifest"](tmp_path, shots=20)
    submissions = []

    def failed_run(self, **kwargs):
        submissions.append(kwargs)
        return {"result": {}, "result_meta": {"job_id": "failed"}, "uni_status": "failed"}

    monkeypatch.setattr(Circuit, "run", failed_run)
    with pytest.raises(RuntimeError, match="counts 无效"):
        q10["collect_hardware"](
            mode="pilot", device="QZ03", confirmed=True,
            data_dir=tmp_path, shots=20,
        )
    assert len(submissions) == 1
    with pytest.raises(PermissionError, match="完整有效 pilot"):
        q10["collect_hardware"](
            mode="batch", device="QZ03", confirmed=True,
            data_dir=tmp_path, shots=20, pilot_reviewed=True,
        )
    assert len(submissions) == 1

# Source: test_qd_nonadiabatic.py
def _has_ase() -> bool:
    return importlib.util.find_spec("ase") is not None


def test_tully_model_a_avoided_crossing():
    """Model A：x=0 为避免交叉点（NAC 峰、能隙 = 2C）。"""
    m = tully_model("A")
    evals, _ = m.adiabatic(0.0)
    gap = float(evals[1] - evals[0])
    assert gap == pytest.approx(2 * 0.005)
    assert m.nac(0.0) > m.nac(2.0) > 0


def test_tully_model_b_dual_crossing():
    m = tully_model("B")
    evals, _ = m.adiabatic(0.0)
    assert evals[0] < evals[1]
    evals_far, _ = m.adiabatic(10.0)
    assert abs(evals_far[0] - (-0.1)) < 0.01 or abs(evals_far[1] - 0.0) < 0.01


def test_tully_model_c_extended_coupling():
    m = tully_model("C")
    evals, _ = m.adiabatic(0.0)
    assert abs(evals[1] - evals[0]) > 0.01


def test_tully_gradient_matches_finite_difference():
    """解析梯度 vs 数值差分（Hellmann-Feynman）。"""
    for kind in ("A", "B", "C"):
        m = tully_model(kind)
        for x in (-1.5, 0.3, 2.0):
            grad = m.adiabatic_gradient(x)
            h = 1e-5
            e_p, _ = m.adiabatic(x + h)
            e_m, _ = m.adiabatic(x - h)
            fd = (e_p - e_m) / (2 * h)
            assert np.allclose(grad, fd, atol=1e-6), f"{kind} x={x}"


def test_ehrenfest_energy_conservation():
    """Ehrenfest 能量漂移 < 1e-5（velocity-Verlet + 矩阵指数传播）。"""
    pes = tully_model("A")
    res = run_ehrenfest(pes, x0=-5.0, v0=1.0, dt=0.01, n_steps=1000)
    drift = abs(res.energies[-1] - res.energies[0])
    assert drift < 1e-5, f"能量漂移 {drift}"
    assert np.allclose(res.adiabatic_populations.sum(axis=1), 1.0, atol=1e-10)
    assert np.allclose(res.diabatic_populations.sum(axis=1), 1.0, atol=1e-10)


def test_ehrenfest_adiabatic_limit():
    """慢速通过避免交叉：绝热极限下主要留在原绝热面。"""
    pes = tully_model("A")
    res = run_ehrenfest(pes, x0=-3.0, v0=0.05, dt=0.02, n_steps=2000)
    assert res.adiabatic_populations[-1, 0] > 0.5


def test_fssh_seed_reproducible():
    pes = tully_model("A")
    r1 = run_fssh(pes, -5.0, 1.0, 0, 0.01, 500, seed=42)
    r2 = run_fssh(pes, -5.0, 1.0, 0, 0.01, 500, seed=42)
    assert np.allclose(r1.x, r2.x)
    assert len(r1.hops) == len(r2.hops)


def test_fssh_hop_statistics():
    """快速通过时有非绝热跳跃；跳跃记录完整。"""
    pes = tully_model("A")
    hops_total = 0
    for seed in range(20):
        r = run_fssh(pes, -5.0, 1.0, 0, 0.01, 1500, seed=seed)
        hops_total += len(r.hops)
        for h in r.hops:
            assert "frustrated" in h and "from" in h and "to" in h
    assert hops_total > 0


def test_fssh_frustrated_hop():
    """低动能时跳跃被阻（frustrated hop 反弹）。"""
    pes = tully_model("A")
    r = run_fssh(pes, -5.0, 0.001, 0, 0.01, 100, seed=0)
    successful = [h for h in r.hops if not h["frustrated"]]
    assert len(successful) == 0


@pytest.mark.skipif(not _has_ase(), reason="ASE 未安装")
def test_ase_calculator_energy_forces_and_units():
    """ASE 返回 eV 与 eV/Å，且力严格对应所选绝热面的负梯度。"""
    from ase import Atoms

    from tyxonq.applications.chem.interfaces.dynamics_md import (
        BOHR_TO_ANGSTROM,
        HARTREE_TO_EV,
        NonadiabaticASECalculator,
    )

    pes = tully_model("A")
    x_angstrom = 1.2
    x_bohr = x_angstrom / BOHR_TO_ANGSTROM
    for surface in (0, 1):
        atoms = Atoms("H", positions=[[x_angstrom, 0.0, 0.0]])
        atoms.calc = NonadiabaticASECalculator(pes, surface=surface)
        evals, _ = pes.adiabatic(x_bohr)
        gradient = pes.adiabatic_gradient(x_bohr)
        assert atoms.get_potential_energy() == pytest.approx(
            evals[surface] * HARTREE_TO_EV
        )
        expected_force = -gradient[surface] * HARTREE_TO_EV / BOHR_TO_ANGSTROM
        assert atoms.get_forces()[0, 0] == pytest.approx(expected_force)
        assert np.array_equal(atoms.get_forces()[0, 1:], np.zeros(2))


@pytest.mark.skipif(not _has_ase(), reason="ASE 未安装")
def test_ase_velocity_verlet_runs_and_conserves_energy():
    """标准 ASE MD 驱动器可消费薄壳，短时单面轨迹总能量守恒。"""
    from ase import Atoms
    from ase.md.verlet import VelocityVerlet

    from tyxonq.applications.chem.interfaces.dynamics_md import NonadiabaticASECalculator

    atoms = Atoms("H", positions=[[-2.0, 0.0, 0.0]])
    atoms.calc = NonadiabaticASECalculator(tully_model("A"), surface=0)
    dynamics = VelocityVerlet(atoms, timestep=0.01, logfile=None)
    initial_energy = atoms.get_potential_energy() + atoms.get_kinetic_energy()
    dynamics.run(20)
    final_energy = atoms.get_potential_energy() + atoms.get_kinetic_energy()
    assert np.isfinite(atoms.positions).all()
    assert not np.allclose(atoms.positions[0, 0], -2.0)
    assert abs(final_energy - initial_energy) < 1e-5

# Source: test_qd_spectroscopy.py
def test_correlation_route_matches_two_level_analytic():
    """H=ωZ/2、|0⟩：C_XX(t)=exp(iωt)，对称关联谱峰位于 ω。"""
    omega = 0.7
    ham = [(omega / 2, [("Z", 0)])]
    x_obs = [(1.0, [("X", 0)])]
    psi0 = np.array([1.0, 0.0], dtype=complex)
    times = np.linspace(0.0, 60.0, 1201)
    corr = correlation_exact(x_obs, x_obs, ham, psi0, times, 1)
    np.testing.assert_allclose(corr, np.exp(1j * omega * times), atol=1e-12)

    frequencies, spectrum = correlation_to_spectrum(
        corr.real, times, window="hann", n_frequency=4001
    )
    peak = frequencies[np.argmax(spectrum)]
    assert abs(peak - omega) < 0.04


def test_kicked_route_matches_two_level_retarded_response():
    """弱 X 踢动的响应/(2h)=sin(ωt)，且谱峰与直接关联路线一致。"""
    omega = 0.7
    ham = [(omega / 2, [("Z", 0)])]
    x_obs = [(1.0, [("X", 0)])]
    psi0 = np.array([1.0, 0.0], dtype=complex)
    times = np.linspace(0.0, 20.0, 401)
    h_kick = 1e-3
    states_plus, states_minus = kicked_evolution(
        ham, x_obs, h_kick, psi0, times, 1
    )
    response = np.array([
        (pauli_expectation(plus, x_obs, 1)
         - pauli_expectation(minus, x_obs, 1)) / 2
        for plus, minus in zip(states_plus, states_minus)
    ])
    np.testing.assert_allclose(
        response / (2 * h_kick), np.sin(omega * times), atol=2e-5
    )
    frequencies, spectrum = correlation_to_spectrum(
        response, times, window="hann", n_frequency=2001
    )
    peak = frequencies[np.argmax(spectrum)]
    assert abs(peak - omega) < 0.2


def test_kick_strength_has_second_order_central_difference_convergence():
    omega = 0.7
    ham = [(omega / 2, [("Z", 0)])]
    x_obs = [(1.0, [("X", 0)])]
    psi0 = np.array([1.0, 0.0], dtype=complex)
    times = np.linspace(0.0, 10.0, 201)
    errors = []
    for strength in (0.04, 0.02, 0.01):
        plus, minus = kicked_evolution(ham, x_obs, strength, psi0, times, 1)
        response = np.array([
            (pauli_expectation(p, x_obs, 1) - pauli_expectation(m, x_obs, 1)) / 2
            for p, m in zip(plus, minus)
        ])
        errors.append(float(np.max(np.abs(response - 2 * strength * np.sin(omega * times)))))
    assert errors[0] > errors[1] > errors[2]
    assert errors[0] / errors[1] == pytest.approx(8.0, rel=0.02)
    assert errors[1] / errors[2] == pytest.approx(8.0, rel=0.02)


def test_longer_physical_window_reduces_spectral_leakage():
    omega = 0.7
    ham = [(omega / 2, [("Z", 0)])]
    x_obs = [(1.0, [("X", 0)])]
    psi0 = np.array([1.0, 0.0], dtype=complex)
    leakage = []
    for duration in (10.0, 20.0, 40.0):
        times = np.linspace(0.0, duration, int(duration / 0.05) + 1)
        corr = correlation_exact(x_obs, x_obs, ham, psi0, times, 1).real
        frequencies, spectrum = correlation_to_spectrum(
            corr, times, window="hann", n_frequency=4001
        )
        sideband = (frequencies >= 1.0) & (frequencies <= 1.5)
        leakage.append(float(np.sum(spectrum[sideband]) / np.max(spectrum)))
    assert leakage[0] > leakage[1] > leakage[2]

# Source: test_qd_sqw.py
# ------------------------------------------------------------------ #
# 模型编码正确性
# ------------------------------------------------------------------ #
def test_heisenberg_chain_pauli_items():
    model = heisenberg_chain(3, j_xy=1.0, j_z=0.5, h=0.2, dmi=0.3)
    items = model.pauli_items()
    labels = {(tuple(sorted(ops)), round(float(c), 6)) for c, ops in items}
    assert (tuple(sorted([("X", 0), ("X", 1)])), 1.0) in labels
    assert (tuple(sorted([("Y", 0), ("Y", 1)])), 1.0) in labels
    assert (tuple(sorted([("Z", 0), ("Z", 1)])), 0.5) in labels
    # DMI 反对称：+D X_iY_j - D Y_iX_j
    assert (tuple(sorted([("X", 0), ("Y", 1)])), 0.3) in labels
    assert (tuple(sorted([("Y", 0), ("X", 1)])), -0.3) in labels
    # 纵场
    assert ((("Z", 0),), 0.2) in labels


def test_initial_bitstrings_and_pbc():
    """初态位串一律 little-endian（右端 = qubit 0）。"""
    m = heisenberg_chain(4, j_xy=1.0, j_z=0.0)
    assert m.initial_bitstring("fm") == "1111"
    assert m.initial_bitstring("afm") == "0101"  # q0=1,q1=0,q2=1,q3=0
    assert m.initial_bitstring("dw") == "0100"  # q2=1（中间翻转）
    m_pbc = heisenberg_chain(3, j_xy=1.0, j_z=0.0, pbc=True)
    assert any(i == 2 and j == 0 for _, i, j, _ in m_pbc.couplings)


def test_to_pulse_program_produces_waves():
    """演示级 DAQC 映射：波形 → lqcloud waves 可构造（方言层冒烟）。"""
    from tyxonq.platforms.lqcloud.lqwave_adapter import (
        is_waves_dict,
        program_to_waves,
    )

    model = heisenberg_chain(3, j_xy=0.5, j_z=0.0, h=0.3)
    prog = model.to_pulse_program(duration=80)
    waves = program_to_waves(prog)
    assert is_waves_dict(waves)
    assert "0.xy" in waves and "0.z" in waves


# ------------------------------------------------------------------ #
# M1：ED 基准（谱支撑集 ⊂ ED 激发能）
# ------------------------------------------------------------------ #
def _cluster_peaks(omega, spec, *, threshold=0.15, gap=0.3):
    """强峰聚合为簇（间隔 < gap 归并），返回簇质心列表。"""
    flat = spec / (spec.max() or 1.0)
    rows, _ = np.where(flat > threshold)
    peak_oms = np.unique(omega[rows])
    if len(peak_oms) == 0:
        return []
    clusters = [[peak_oms[0]]]
    for w in peak_oms[1:]:
        if w - clusters[-1][-1] < gap:
            clusters[-1].append(w)
        else:
            clusters.append([w])
    return [float(np.mean(c)) for c in clusters]


def test_sqw_peaks_on_ed_excitations_m1():
    """XX 链 n=4：S(q,ω) 强峰簇质心 ⊂ ED 激发能 ± 谱分辨率。"""
    model = heisenberg_chain(4, j_xy=0.5, j_z=0.0)
    times = np.linspace(0.0, 60.0, 601)
    out = compute_sqw(model, times, ops=("X",), n_momentum=16, n_frequency=600)
    assert out["schema"] == SQW_RESULT_SCHEMA
    H = build_pauli_matrix(model.pauli_items(), 4)
    evals = np.linalg.eigvalsh(H)
    diffs = np.unique(np.round(np.abs(np.subtract.outer(evals, evals)), 6))
    diffs = diffs[diffs > 1e-6]
    centers = _cluster_peaks(out["omega"], out["Sqw"])
    assert len(centers) >= 2, "应至少出现两个可分辨峰簇"
    # 谱分辨率 = max(ω 步长 0.0524, Hann 主瓣 π/T≈0.0524)；对齐容差 0.15
    for c in centers:
        assert min(abs(c - d) for d in diffs) < 0.15, \
            f"峰簇质心 {c:.4f} 未落在 ED 激发能上"


# ------------------------------------------------------------------ #
# M2 预演：数值 vs 线路（simulator）一致性
# ------------------------------------------------------------------ #
def test_sqw_numeric_vs_circuits_m2():
    """M2 离线门：踢动线性响应数值档与 simulator 线路谱一致。"""
    from tyxonq.applications.chem.dynamics.sqw import compute_sqw_kicked

    model = heisenberg_chain(4, j_xy=0.5, j_z=0.0)
    times = np.linspace(0.0, 4.0, 41)
    num = compute_sqw_kicked(model, times, h_kick=0.1, n_frequency=100)
    circ = compute_sqw_kicked(
        model, times, h_kick=0.1, provider="simulator",
        shots=8192, n_frequency=100,
    )
    n1 = num["Sqw"] / (abs(num["Sqw"]).max() or 1.0)
    c1 = circ["Sqw"] / (abs(circ["Sqw"]).max() or 1.0)
    assert float(np.corrcoef(n1.ravel(), c1.ravel())[0, 1]) > 0.85


def test_kicked_hardware_options_are_explicit_offline(monkeypatch):
    """硬件参数透传用 mock 验证；此测试不提交任何真实任务。"""
    from tyxonq.applications.chem.dynamics import circuits
    from tyxonq.applications.chem.dynamics.sqw import compute_sqw_kicked
    from tyxonq.core.ir.circuit import Circuit

    calls = []

    def fake_measure(circuit, obs, n_qubits, **kwargs):
        calls.append((circuit, kwargs))
        return 0.0

    monkeypatch.setattr(circuits, "measure_pauli_expectation", fake_measure)
    model = heisenberg_chain(2, j_xy=0.5, j_z=0.0)
    out = compute_sqw_kicked(
        model, [0.0, 0.1], q_points=[0.0, np.pi], provider="lqcloud",
        device="mock-device", shots=64, n_frequency=8,
    )
    assert out["Sqw"].shape == (8, 2)
    assert len(calls) == 8
    for circuit, kwargs in calls:
        assert isinstance(circuit, Circuit)
        assert kwargs["provider"] == "lqcloud"
        assert kwargs["device"] == "mock-device"
        assert kwargs["shots"] == 64

    with pytest.raises(ValueError, match="显式指定 device"):
        compute_sqw_kicked(
            model, [0.0, 0.1], provider="lqcloud", shots=64, n_frequency=8
        )


def test_correlations_exact_at_t_zero():
    """t=0 一致性：C(0)_{ij} = ⟨ψ0|S^α_i S^β_j|ψ0⟩。

    i=j 时 Z_i·Z_i = I → ⟨Z_i²⟩=+1（Pauli items 惯例不允许同比特重复，
    故参照分两种情形断言）。
    """
    model = heisenberg_chain(3, j_xy=0.5, j_z=0.0)
    psi0 = model.initial_state("dw")
    res = compute_spin_correlations(
        model.pauli_items(), psi0, [0.0], 3, ops=("Z",)
    )
    corr = res["corr"]
    for j in range(3):
        for i in range(3):
            if i == j:
                assert abs(corr[0, i, j, 0, 0] - 1.0) < 1e-12, "Z_i² = I"
            else:
                expect = pauli_expectation(psi0, [(1.0, [("Z", i), ("Z", j)])], 3)
                assert abs(corr[0, i, j, 0, 0] - expect) < 1e-12


def test_compute_spin_correlations_provider_guard():
    model = heisenberg_chain(2, j_xy=0.5, j_z=0.0)
    with pytest.raises(ValueError):
        compute_spin_correlations(
            model.pauli_items(), model.initial_state("dw"),
            np.linspace(0, 0.2, 3), 2, provider="bogus",
        )
    with pytest.raises(ValueError):
        compute_spin_correlations(
            model.pauli_items(), model.initial_state("dw"),
            np.linspace(0, 0.2, 3), 2, ops=("W",),
        )
