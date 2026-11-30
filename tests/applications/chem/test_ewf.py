"""Merged subsystem tests; test cases and assertions retain their original semantics."""

from __future__ import annotations

from dataclasses import replace
import numpy as np
import pytest
from pyscf import ao2mo, gto, mcscf, scf
from tyxonq.applications.chem.algorithms.ewf import EWF
from tyxonq.applications.chem.algorithms.ewf.density import DensityResult, assemble_density, effective_rdm2
from tyxonq.applications.chem.algorithms.ewf.gradient import nuclear_gradient
from dataclasses import fields, replace
import json
from pyscf import gto, scf
from pyscf.fci import cistring
from tyxonq.applications.chem.algorithms.ewf.cluster import build_cluster
from tyxonq.applications.chem.algorithms.ewf.density import assemble_density
from tyxonq.applications.chem.algorithms.sqd import solve_sci, sci_result_to_solver_result
from types import SimpleNamespace
from pyscf import cc, fci, gto, scf
from tyxonq.applications.chem.algorithms.ewf import EWF, build_bath, build_cluster, solve_cluster
from tyxonq.applications.chem.algorithms.ewf import bath as bath_module
from pyscf import gto
from tyxonq.applications.chem.interfaces import ewf_scanner as module
from tyxonq.applications.chem.interfaces.ewf_scanner import EWFScanner
from tyxonq.applications.chem.algorithms.ewf import EWF, SolverResult, build_bath, build_cluster, ccsd_to_cisd, fci_to_cisd
from tyxonq.applications.chem.algorithms.ewf import driver as driver_module
from tyxonq.applications.chem.algorithms.ewf import energy as energy_module

# Source: test_ewf_density_gradient.py
def _rhf_density_gradient(atom, unit="Angstrom"):
    """小体系参考态收紧 SCF 精度，避免有限差分放大求解误差。"""

    mol = gto.M(atom=atom, basis="sto-3g", unit=unit, verbose=0)
    mf = scf.RHF(mol)
    mf.conv_tol = 1e-12
    return mf.run()


def _inputs(mf):
    emb = EWF(mf, solver="FCI")
    emb.kernel()
    return tuple((r.cluster, r.solver, f.c_proj) for r, f in zip(emb.result.fragments, emb.fragments))


@pytest.fixture(scope="module")
def lih_data():
    mf = _rhf_density_gradient("Li 0 0 0; H 0 0 1.6")
    return mf, _inputs(mf)


@pytest.mark.parametrize("assembly", ["rdm_t", "rdm_t_lambda"])
def test_density_energy_is_linear_and_has_correct_particle_number(lih_data, assembly):
    mf, inputs = lih_data
    density = assemble_density(mf, inputs, assembly=assembly)
    coeff = mf.mo_coeff
    nmo = coeff.shape[1]
    eri = ao2mo.kernel(mf.mol, coeff, compact=False).reshape((nmo,) * 4)
    dm2 = effective_rdm2(density.rdm1, density.dm2_corr, mf.mo_occ)
    contracted = (mf.energy_nuc() + np.einsum("pq,pq", coeff.T @ mf.get_hcore() @ coeff, density.rdm1)
                  + 0.5 * np.einsum("pqrs,pqrs", eri, dm2))
    np.testing.assert_allclose(density.energy, contracted, atol=1e-10, rtol=0)
    np.testing.assert_allclose(np.trace(density.rdm1), mf.mol.nelectron, atol=1e-10, rtol=0)
    # 错误地加入 Δγ⊗Δγ 会改变能量；避免只检查同一公式的自洽性。
    quadratic = (density.dm2_corr + np.einsum("ij,kl->ijkl", density.rdm1, density.rdm1)
                 - np.einsum("ij,kl->iklj", density.rdm1, density.rdm1) / 2)
    assert abs(0.5 * np.einsum("pqrs,pqrs", eri, quadratic - dm2)) > 1e-8
    assert density.diagnostics["amplitudes_optimized"] is False
    assert density.diagnostics["bath_projector_response"] is False


def test_full_space_fci_density_gradient_matches_pyscf():
    """用真实 FCI 密度验证积分/响应引擎，不声称有效 T 重构等于 FCI。"""

    mf = _rhf_density_gradient("Li 0 0 0; H 0 0 1.6")
    nmo = mf.mo_coeff.shape[1]
    mc = mcscf.CASCI(mf, nmo, mf.mol.nelec).run()
    dm1, dm2 = mc.fcisolver.make_rdm12(mc.ci, nmo, mf.mol.nelec)
    corr = dm2 - effective_rdm2(dm1, np.zeros_like(dm2), mf.mo_occ)
    density = DensityResult(float(mc.e_tot), dm1, corr, np.empty(0), np.empty(0), {})
    np.testing.assert_allclose(nuclear_gradient(mf, density), mc.nuc_grad_method().kernel(), atol=1e-8, rtol=0)


def test_no_virtual_orbitals_reduces_to_hf():
    mf = _rhf_density_gradient("He 0 0 0")
    density = assemble_density(mf, _inputs(mf))
    assert density.energy == pytest.approx(mf.e_tot, abs=1e-12)
    np.testing.assert_allclose(density.dm2_corr, 0, atol=1e-12)
    np.testing.assert_allclose(nuclear_gradient(mf, density), 0, atol=1e-12)


def test_unconverged_lambda_stops_before_returning_density(lih_data, monkeypatch):
    mf, inputs = lih_data
    from pyscf.cc.ccsd import CCSD

    def fail_lambda(self, t1, t2, **kwargs):
        self.converged_lambda = False
        return t1, t2

    monkeypatch.setattr(CCSD, "solve_lambda", fail_lambda)
    with pytest.raises(RuntimeError, match="Lambda equations did not converge"):
        assemble_density(mf, inputs)


def test_reject_invalid_particle_number_and_cluster_convergence(lih_data):
    mf, inputs = lih_data
    c, solution, p = inputs[0]
    with pytest.raises(ValueError, match="particle number"):
        assemble_density(mf, [(c, replace(solution, rdm1=solution.rdm1 * 0.5), p)])
    with pytest.raises(RuntimeError, match="cluster solver did not converge"):
        assemble_density(mf, [(c, replace(solution, converged=False), p)])


def test_multistep_fixed_density_and_rebuilt_energy_finite_difference(record_property):
    """区分固定密度的公式导数与完整 EWF 重建产生的近似误差。"""

    bond = 1.4
    mf = _rhf_density_gradient(f"H 0 0 0; H 0 0 {bond}", unit="Bohr")
    density = assemble_density(mf, _inputs(mf))
    analytic = nuclear_gradient(mf, density)[1, 2]
    frozen_fd, rebuilt_fd = [], []
    for step in (1e-3, 5e-4, 2.5e-4):
        frozen, rebuilt = [], []
        for sign in (-1, 1):
            displaced = _rhf_density_gradient(f"H 0 0 0; H 0 0 {bond + sign * step}", unit="Bohr")
            coeff = displaced.mo_coeff
            eri = ao2mo.kernel(displaced.mol, coeff, compact=False).reshape((2,) * 4)
            # H2 对称伸缩中 MO 奇偶性固定，无占据/虚轨道内部规范歧义。
            frozen.append(displaced.e_tot + np.einsum("pq,pq", coeff.T @ displaced.get_fock() @ coeff,
                          density.rdm1 - np.diag(displaced.mo_occ))
                          + 0.5 * np.einsum("pqrs,pqrs", eri, density.dm2_corr))
            rebuilt.append(assemble_density(displaced, _inputs(displaced)).energy)
        frozen_fd.append((frozen[1] - frozen[0]) / (2 * step))
        rebuilt_fd.append((rebuilt[1] - rebuilt[0]) / (2 * step))
    record_property("analytic_Hartree_per_Bohr", analytic)
    record_property("fixed_density_finite_differences", frozen_fd)
    record_property("rebuilt_energy_finite_differences", rebuilt_fd)
    record_property("rebuilt_gradient_error", rebuilt_fd[-1] - analytic)
    np.testing.assert_allclose(frozen_fd[-1], analytic, atol=1e-7, rtol=0)
    # 完整重建差分应随步长稳定；不把真实近似误差写成数值实现失败。
    assert abs(rebuilt_fd[-1] - rebuilt_fd[-2]) < 1e-6
    assert np.all(np.isfinite(rebuilt_fd))

# Source: test_ewf_fixed_space_gradient.py
def test_fixed_bath_and_determinant_spaces_finite_difference():
    """H₂O 中固定 MO 坐标的浴子空间，并在相同 determinant pool 重新求 CI。

    不冻结 CI 系数或全局密度。只沿一个 O–H 分量做多步长诊断，避免把
    浴截断、组态筛选变化及振幅响应混为一谈。完整重建作为另一路对照。
    """
    mol = gto.M(atom="O 0 0 0; H 0 0 0.96; H 0.9 0 -0.24", basis="sto-3g", verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1e-12)
    options = dict(solver="FCI", energy_functional="density",
                   bath_options={"bathtype": "dmet", "canonicalize": False})
    reference = EWF(mf, **options)
    reference.kernel()
    gradient = reference.nuclear_gradient()[1, 2]
    coords = mol.atom_coords()
    overlap = mf.get_ovlp()
    pools = [tuple(cistring.make_strings(range(f.cluster.norb), n) for n in f.cluster.nelec)
             for f in reference.result.fragments]

    def displaced_energy(displacement, fixed):
        geometry = coords.copy()
        geometry[1, 2] += displacement
        displaced = scf.RHF(mol.set_geom_(geometry, unit="Bohr", inplace=False)).run(conv_tol=1e-12)
        if not fixed:
            emb = EWF(displaced, **options)
            return emb.kernel()
        # 该非简并小体系只需对齐各个规范 MO 的符号；禁止在此重排或优化浴。
        cross = gto.intor_cross("int1e_ovlp", mol, displaced.mol)
        mo_overlap = mf.mo_coeff.T @ cross @ displaced.mo_coeff
        assert np.all(np.abs(np.diag(mo_overlap)) > 0.99)
        aligned = displaced.mo_coeff * np.sign(np.diag(mo_overlap))
        transport = aligned @ mf.mo_coeff.T @ overlap
        inputs = []
        for fragment, result, strings in zip(reference.fragments, reference.result.fragments, pools):
            updates = {field.name: transport @ getattr(result.bath, field.name)
                       for field in fields(result.bath) if field.name.startswith("c_")}
            bath = replace(result.bath, **updates)
            cluster = build_cluster(displaced, bath, canonicalize=False)
            assert (cluster.norb, cluster.nelec) == (result.cluster.norb, result.cluster.nelec)
            sci = solve_sci(strings, cluster.h_eff, cluster.eri, cluster.norb, cluster.nelec,
                            tol=1e-13, max_cycle=200)
            solution = sci_result_to_solver_result(sci, cluster, include_cisd=False)
            inputs.append((cluster, solution, transport @ fragment.c_proj))
        return assemble_density(displaced, inputs).energy

    # 零位移仍应重现同一物理空间和密度能量。
    assert abs(displaced_energy(0, True) - reference.e_tot) < 1e-9
    report = {"analytic_hartree_per_bohr": float(gradient)}
    for fixed, key in ((True, "fixed_bath_pool_fd"), (False, "rebuilt_fd")):
        values = [(displaced_energy(h, fixed) - displaced_energy(-h, fixed)) / (2 * h)
                  for h in (1e-3, 5e-4, 2.5e-4)]
        assert np.all(np.isfinite(values))
        # 只验收差分稳定性，不要求近似解析梯度等于重建能量导数。
        assert abs(values[-1] - values[-2]) < 2e-5
        report[key] = values
        report[key + "_minus_analytic"] = values[-1] - float(gradient)
    print("fixed_space_gradient_diagnostic=" + json.dumps(report, sort_keys=True))

# Source: test_ewf_open_shell.py
@pytest.fixture(scope="module")
def h2o_cation_uhf():
    mol = gto.M(
        atom="O 0 0 0; H 0 0 0.96; H 0.9 0 -0.24",
        basis="sto-3g",
        charge=1,
        spin=1,
        verbose=0,
    )
    return scf.UHF(mol).run()


@pytest.mark.parametrize("method", ["FCI", "CCSD"])
def test_full_fragment_uhf_matches_direct_solver(h2o_cation_uhf, method):
    mf = h2o_cation_uhf
    if method == "FCI":
        reference = float(fci.FCI(mf).kernel()[0])
        solver_options = None
    else:
        direct = cc.UCCSD(mf)
        direct.conv_tol = 1e-9
        reference = float(direct.run().e_tot)
        solver_options = {"conv_tol": 1e-9}

    emb = EWF(
        mf,
        solver=method,
        bath_options={"bathtype": "full"},
        solver_options=solver_options,
    )
    with emb.iao_fragmentation() as fragmentation:
        fragmentation.add_atomic_fragment([0, 1, 2], name="H2O+")

    np.testing.assert_allclose(emb.kernel(), reference, atol=1e-7, rtol=0)
    np.testing.assert_allclose(emb.get_dmet_energy(), reference, atol=1e-7, rtol=0)
    result = emb.result.fragments[0]
    cluster = result.cluster
    assert cluster.is_unrestricted
    assert cluster.nelec == mf.mol.nelec == (5, 4)
    assert cluster.physical_norb == (7, 7)
    assert cluster.dummy_orbitals == ((), ())
    assert cluster.spin_orbital_overlap.shape == (cluster.norb, cluster.norb)
    np.testing.assert_allclose(
        [np.trace(value) for value in result.solver.rdm1],
        cluster.nelec,
        atol=1e-9,
        rtol=0,
    )


@pytest.mark.parametrize("bathtype", ["dmet", "mp2", "full"])
@pytest.mark.parametrize("method", ["FCI", "CCSD"])
@pytest.mark.parametrize("energy_functional", ["wf", "dmet"])
def test_uhf_all_bath_solver_energy_combinations(
    h2o_cation_uhf,
    bathtype,
    method,
    energy_functional,
):
    emb = EWF(
        h2o_cation_uhf,
        solver=method,
        bath_options={"bathtype": bathtype},
        solver_options={"conv_tol": 1e-8} if method == "CCSD" else None,
        energy_functional=energy_functional,
    )
    energy = emb.kernel()
    assert np.isfinite(energy)
    assert emb.converged
    for fragment in emb.result.fragments:
        assert isinstance(fragment.bath.c_dmet, tuple)
        assert isinstance(fragment.cluster.h_eff, tuple)
        assert len(fragment.cluster.eri) == 3
        assert isinstance(fragment.solver.rdm1, tuple)
        assert len(fragment.solver.rdm2) == 3


def test_unequal_spin_cluster_adds_and_freezes_dummy_virtual():
    mol = gto.M(
        atom="O 0 0 0; H 0 0 1.0",
        basis="6-31g",
        spin=1,
        verbose=0,
    )
    mf = scf.UHF(mol).run()
    emb = EWF(mf, solver="CCSD")
    with emb.iao_fragmentation() as fragmentation:
        oxygen = fragmentation.add_atomic_fragment(0)
    bath = build_bath(oxygen, bathtype="mp2", threshold=1e-3)
    cluster = build_cluster(mf, bath)
    assert cluster.physical_norb == (9, 8)
    assert cluster.norb == 9
    assert cluster.dummy_orbitals == ((), (8,))
    dummy_energy = 10.0 + max(np.max(np.diag(value)[:n]) for value, n in zip(cluster.fock, cluster.physical_norb))
    np.testing.assert_allclose(cluster.fock[1][8, 8], dummy_energy, atol=1e-10, rtol=0)
    _, gab, gbb = cluster.eri
    np.testing.assert_allclose(gab[:, :, 8, :], 0.0, atol=0, rtol=0)
    np.testing.assert_allclose(gab[:, :, :, 8], 0.0, atol=0, rtol=0)
    for axis in range(4):
        np.testing.assert_allclose(np.take(gbb, 8, axis=axis), 0.0, atol=0, rtol=0)

    result = solve_cluster(cluster, mf, method="CCSD", options={"conv_tol": 1e-8})
    assert result.converged
    np.testing.assert_allclose(
        [np.trace(value) for value in result.rdm1],
        cluster.nelec,
        atol=1e-9,
        rtol=0,
    )
    np.testing.assert_allclose(result.rdm1[1][8], 0.0, atol=1e-12, rtol=0)
    np.testing.assert_allclose(result.rdm1[1][:, 8], 0.0, atol=1e-12, rtol=0)


def test_uhf_mp2_validation_accepts_unequal_dmet_occupation_lengths(monkeypatch):
    """UHF 的 alpha/beta DMET bath 数目不等时也应逐 spin 验证。"""

    fragment = SimpleNamespace(
        c_frag=(np.zeros((2, 1)), np.zeros((2, 1))),
    )
    dmet = SimpleNamespace(
        occupations=(np.array([0.25, 0.75]), np.array([0.50])),
    )
    sentinel = object()

    def fake_build_uhf(*args, **kwargs):
        return sentinel

    monkeypatch.setattr(bath_module, "_build_mp2_bno_uhf", fake_build_uhf)
    result = bath_module.build_mp2_bno(
        fragment,
        dmet,
        occtype="occupied",
        project_dmet_mode="squared-entropy",
    )
    assert result is sentinel


@pytest.mark.parametrize("method", ["FCI", "CCSD"])
def test_rohf_warns_and_matches_explicit_uhf_conversion(method):
    mol = gto.M(
        atom="O 0 0 0; H 0 0 1.0",
        basis="sto-3g",
        spin=1,
        verbose=0,
    )
    rohf = scf.ROHF(mol).run()
    explicit_uhf = rohf.to_uhf()
    solver_options = {"conv_tol": 1e-9} if method == "CCSD" else None
    with pytest.warns(RuntimeWarning, match="converted to UHF"):
        converted = EWF(
            rohf,
            solver=method,
            bath_options={"bathtype": "full"},
            solver_options=solver_options,
        )
    direct = EWF(
        explicit_uhf,
        solver=method,
        bath_options={"bathtype": "full"},
        solver_options=solver_options,
    )
    with converted.iao_fragmentation() as fragmentation:
        fragmentation.add_atomic_fragment([0, 1], name="OH")
    with direct.iao_fragmentation() as fragmentation:
        fragmentation.add_atomic_fragment([0, 1], name="OH")
    np.testing.assert_allclose(converted.kernel(), direct.kernel(), atol=1e-10, rtol=0)

# Source: test_ewf_scanner.py
def test_scanner_cache_rebuild_and_invalid_gradient(monkeypatch):
    mol = gto.M(atom="H 0 0 0; H 0 0 0.75", basis="sto-3g", verbose=0)
    calls = []
    class FakeEmbedding:
        def __init__(self, mf, **kwargs):
            self.mf = mf
            calls.append(self)
        def kernel(self):
            coords = self.mf.mol.atom_coords()
            self.result = SimpleNamespace(converged=True, e_tot=float(np.sum(coords**2)),
                                          fragments=(), diagnostics={})
        def nuclear_gradient(self):
            return 2 * self.mf.mol.atom_coords()
    monkeypatch.setattr(module, "EWF", FakeEmbedding)
    scanner = EWFScanner(mol)
    coords = mol.atom_coords()
    energy = scanner.energy(coords)
    assert scanner(coords)[0] == energy
    assert len(calls) == 1
    gradient = scanner(coords)[1]
    gradient[:] = 0
    assert np.allclose(scanner(coords)[1], 2 * coords)
    changed = coords.copy()
    changed[1, 2] += .01
    assert scanner.energy(changed) != energy
    assert len(calls) == len(scanner.history) == 2
    assert calls[0].mf is not calls[1].mf
    assert np.array_equal(mol.atom_coords(), coords)
    with pytest.raises(ValueError, match="finite"):
        scanner.energy(coords * np.nan)
    calls[-1].nuclear_gradient = lambda: np.zeros((1, 3))
    with pytest.raises(RuntimeError, match="invalid nuclear gradient"):
        scanner(changed)


def test_scanner_stops_when_scf_fails(monkeypatch):
    mol = gto.M(atom="H 0 0 0; H 0 0 .75", basis="sto-3g", verbose=0)
    scanner = EWFScanner(mol, scf_options={"max_cycle": 0})
    with pytest.raises(RuntimeError, match="RHF did not converge"):
        scanner.energy(mol.atom_coords())
    assert not scanner.history


def test_ase_energy_force_units_and_identity_guard():
    ase = pytest.importorskip("ase")
    from tyxonq.applications.chem.interfaces.ase_calculator import BOHR_TO_ANGSTROM, HARTREE_TO_EV
    from tyxonq.applications.chem.interfaces.ewf_calculator import EWFCalculator
    class HarmonicScanner:
        symbols = ("H", "H")
        def energy(self, coords):
            return float(np.sum(coords**2) / 2)
        def __call__(self, coords):
            return self.energy(coords), coords.copy()
    atoms = ase.Atoms("HH", positions=[[0, 0, 0], [0, 0, BOHR_TO_ANGSTROM]])
    atoms.calc = EWFCalculator(HarmonicScanner())
    assert atoms.get_potential_energy() == pytest.approx(HARTREE_TO_EV / 2)
    assert atoms.get_forces()[1, 2] == pytest.approx(-HARTREE_TO_EV / BOHR_TO_ANGSTROM)
    atoms.positions[1, 2] *= 2
    assert atoms.get_potential_energy() == pytest.approx(2 * HARTREE_TO_EV)
    atoms.pbc = True
    with pytest.raises(ValueError, match="periodic"):
        atoms.get_forces()
    atoms.pbc = False
    atoms[0].symbol = "He"
    with pytest.raises(ValueError, match="identities/order"):
        atoms.get_potential_energy()

# Source: test_ewf_vayesta_migration.py
def _rhf_vayesta_migration(atom: str, basis: str = "sto-3g"):
    mol = gto.M(
        atom=atom,
        basis=basis,
        unit="Angstrom",
        charge=0,
        spin=0,
        verbose=0,
    )
    return scf.RHF(mol).run()


def _ao_projector(coeff: np.ndarray, overlap: np.ndarray) -> np.ndarray:
    """返回 AO 协变表示的 metric projector，避免比较任意轨道列。"""

    return overlap @ coeff @ coeff.T @ overlap


def test_dmet_kernel_reuses_fragment_energy_contributions(monkeypatch):
    mf = _rhf_vayesta_migration("H 0 0 0; H 0 0 0.74")
    original = energy_module.fragment_dmet_energy
    calls = 0

    def counted(*args, **kwargs):
        nonlocal calls
        calls += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(energy_module, "fragment_dmet_energy", counted)
    monkeypatch.setattr(driver_module, "fragment_dmet_energy", counted)
    emb = EWF(mf, solver="FCI", energy_functional="dmet")
    energy = emb.kernel()

    assert calls == len(emb.result.fragments)
    np.testing.assert_allclose(energy, emb.get_dmet_energy(), atol=1e-12, rtol=0)


def test_iao_basis_and_atomic_owner_partition_are_complete():
    mf = _rhf_vayesta_migration("H 0 0 0; H 0 0 0.74", basis="cc-pvdz")
    emb = EWF(mf, solver="FCI", bath_options={"bathtype": "dmet"})
    with emb.iao_fragmentation() as fragmentation:
        fragments = fragmentation.add_all_atomic_fragments()

    overlap = mf.get_ovlp()
    np.testing.assert_allclose(
        fragmentation.coeff.T @ overlap @ fragmentation.coeff,
        np.eye(mf.mo_coeff.shape[1]),
        atol=1e-8,
        rtol=0,
    )
    assert fragmentation.coeff.shape == mf.mo_coeff.shape
    assert fragmentation.owner_coeff.shape[1] == len(fragmentation.labels) == 2
    assert sorted(index for fragment in fragments for index in fragment.full_orbital_indices) == [0, 1]
    assert fragmentation.fragmentation_complete
    assert fragmentation.owner_projector_error < 1e-8


def test_h2_ccpvdz_mp2_bno_matches_vayesta_golden():
    mf = _rhf_vayesta_migration("H 0 0 0; H 0 0 0.74", basis="cc-pvdz")
    emb = EWF(mf, solver="FCI")
    with emb.iao_fragmentation() as fragmentation:
        fragment = fragmentation.add_atomic_fragment(0)

    bath = build_bath(
        fragment,
        bathtype="mp2",
        threshold=1e-4,
        dmet_threshold=1e-8,
        canonicalize=True,
        project_dmet_order=2,
        project_dmet_mode="squared-entropy",
    )
    golden_virtual = np.array(
        [
            1.839768550927812e-3,
            1.0584592451269908e-3,
            1.0584592451269891e-3,
            3.0506730887349255e-4,
            1.4440994525722668e-4,
            1.1191632227293694e-4,
            1.1191632227293684e-4,
            3.837943478692128e-5,
        ]
    )
    np.testing.assert_allclose(bath.dmet_occupations, [0.5], atol=1e-8, rtol=0)
    np.testing.assert_allclose(
        bath.mp2_vir_occupations,
        golden_virtual,
        atol=1e-8,
        rtol=0,
    )
    assert bath.c_mp2_occ.shape[1] == 0
    assert bath.c_mp2_vir.shape[1] == 7
    assert bath.n_mp2_occ_kept == 0
    assert bath.n_mp2_vir_kept == 7
    assert bath.diagnostics["n_mp2_vir_candidates"] == 8
    assert bath.diagnostics["assembled_orthonormality_error"] < 1e-8

    canonical_bath = build_bath(
        fragment,
        bathtype="mp2",
        threshold=1e-3,
        canonicalize=True,
    )
    noncanonical_bath = build_bath(
        fragment,
        bathtype="mp2",
        threshold=1e-3,
        canonicalize=False,
    )
    np.testing.assert_allclose(
        noncanonical_bath.mp2_vir_occupations,
        canonical_bath.mp2_vir_occupations,
        atol=1e-8,
        rtol=0,
    )
    np.testing.assert_allclose(
        _ao_projector(noncanonical_bath.c_mp2_vir, mf.get_ovlp()),
        _ao_projector(canonical_bath.c_mp2_vir, mf.get_ovlp()),
        atol=1e-8,
        rtol=0,
    )

    # Vayesta 的 global canonicalize=False 只关闭最终 cluster 旋转，
    # MP2-BNO 内部仍使用 canonical 轨道构造振幅与 occupation。
    noncanonical = EWF(
        mf,
        solver="FCI",
        bath_options={
            "bathtype": "mp2",
            "threshold": 1e-3,
            "canonicalize": False,
        },
    )
    np.testing.assert_allclose(
        noncanonical.kernel(),
        -1.1605792467895906,
        atol=1e-9,
        rtol=0,
    )
    for result in noncanonical.result.fragments:
        assert result.bath.c_mp2_vir.shape[1] == 3
        assert result.cluster.norb == 5


def test_lih_sto3g_dmet_and_mp2_match_vayesta_golden():
    """固定 LiH 的 bath occupation、分片能量和总能量参考值。"""

    mf = _rhf_vayesta_migration("Li 0 0 0; H 0 0 1.6")

    mp2_emb = EWF(mf, solver="FCI", bath_options={"bathtype": "mp2"})
    np.testing.assert_allclose(mp2_emb.kernel(), -7.882324378874305, atol=1e-9, rtol=0)
    np.testing.assert_allclose(
        [result.e_corr_wf for result in mp2_emb.result.fragments],
        [-0.010457380333820166, -0.010002228731838168],
        atol=1e-9,
        rtol=0,
    )
    lithium_bath, hydrogen_bath = [result.bath for result in mp2_emb.result.fragments]
    np.testing.assert_allclose(lithium_bath.dmet_occupations, [0.49355796109092753], atol=1e-8, rtol=0)
    np.testing.assert_allclose(hydrogen_bath.dmet_occupations, [0.5064420389090738], atol=1e-8, rtol=0)
    np.testing.assert_allclose(
        hydrogen_bath.mp2_occ_occupations,
        [1.6055050067978153e-5],
        atol=1e-8,
        rtol=0,
    )
    np.testing.assert_allclose(
        hydrogen_bath.mp2_vir_occupations,
        [7.036797399028275e-4, 7.036797399028274e-4, 3.4155621900603994e-4],
        atol=1e-8,
        rtol=0,
    )

    dmet_emb = EWF(mf, solver="FCI", bath_options={"bathtype": "dmet"})
    np.testing.assert_allclose(dmet_emb.kernel(), -7.8807989921187, atol=1e-9, rtol=0)
    np.testing.assert_allclose(
        [result.e_corr_wf for result in dmet_emb.result.fragments],
        [-0.010457380333842256, -0.008476841976210986],
        atol=1e-9,
        rtol=0,
    )

    pathological = EWF(
        mf,
        solver="FCI",
        bath_options={"bathtype": "dmet", "dmet_threshold": 0.499},
    )
    with pytest.raises(RuntimeError, match="density eigenvalues"):
        pathological.kernel()

    # 非平凡多分片 CCSD 同时覆盖 first-index WF 与 DMET cumulant 能量。
    ccsd_emb = EWF(mf, solver="CCSD", energy_functional="dmet")
    np.testing.assert_allclose(ccsd_emb.kernel(), -7.882313820333443, atol=1e-9, rtol=0)
    np.testing.assert_allclose(ccsd_emb.get_wf_energy(), -7.882313821664061, atol=1e-9, rtol=0)
    np.testing.assert_allclose(
        [result.e_dmet for result in ccsd_emb.result.fragments],
        [-10.915417428289823, -1.5520482718228596],
        atol=1e-9,
        rtol=0,
    )


def test_full_fragment_fci_wf_and_dmet_recover_direct_fci():
    mf = _rhf_vayesta_migration("H 0 0 0; H 0 0 0.735")
    reference = float(fci.FCI(mf).kernel()[0])
    emb = EWF(mf, solver="FCI", bath_options={"bathtype": "full"})
    with emb.iao_fragmentation() as fragmentation:
        fragmentation.add_atomic_fragment([0, 1], name="H2")

    np.testing.assert_allclose(emb.kernel(), reference, atol=1e-9, rtol=0)
    np.testing.assert_allclose(emb.get_wf_energy(), reference, atol=1e-9, rtol=0)
    fragment_result = emb.result.fragments[0]
    c0, c1, c2 = fci_to_cisd(fragment_result.solver, fragment_result.cluster)
    assert c0 == 1.0
    assert c1.shape == (fragment_result.cluster.nocc, fragment_result.cluster.nvir)
    assert c2.shape == (
        fragment_result.cluster.nocc,
        fragment_result.cluster.nocc,
        fragment_result.cluster.nvir,
        fragment_result.cluster.nvir,
    )
    np.testing.assert_allclose(
        fragment_result.solver.reference_amplitude,
        fragment_result.solver.ci[0, 0],
        atol=0,
        rtol=0,
    )
    for part_cumulant in (False, True):
        for approx_cumulant in (False, True):
            np.testing.assert_allclose(
                emb.get_dmet_energy(
                    part_cumulant=part_cumulant,
                    approx_cumulant=approx_cumulant,
                ),
                reference,
                atol=1e-9,
                rtol=0,
            )

    # 同时覆盖把 DMET 直接选作 kernel() 默认能量泛函的入口。
    dmet_emb = EWF(
        mf,
        solver="FCI",
        bath_options={"bathtype": "full"},
        energy_functional="dmet",
    )
    with dmet_emb.iao_fragmentation() as fragmentation:
        fragmentation.add_atomic_fragment([0, 1], name="H2")
    np.testing.assert_allclose(dmet_emb.kernel(), reference, atol=1e-9, rtol=0)


def test_full_fragment_ccsd_wf_recovers_direct_ccsd():
    mf = _rhf_vayesta_migration("H 0 0 0; H 0 0 0.735", basis="cc-pvdz")
    reference_solver = cc.CCSD(mf)
    reference_solver.conv_tol = 1e-11
    reference = float(reference_solver.run().e_tot)

    emb = EWF(
        mf,
        solver="CCSD",
        bath_options={"bathtype": "full"},
        solver_options={"conv_tol": 1e-11},
    )
    with emb.iao_fragmentation() as fragmentation:
        fragmentation.add_atomic_fragment([0, 1], name="H2")
    np.testing.assert_allclose(emb.kernel(), reference, atol=1e-9, rtol=0)

    result = emb.result.fragments[0]
    cluster = result.cluster
    occupied = slice(0, cluster.nocc)
    active_potential = 2 * np.einsum(
        "iipq->pq", cluster.eri[occupied, occupied, :, :], optimize=True
    ) - np.einsum(
        "iqpi->pq", cluster.eri[occupied, :, :, occupied], optimize=True
    )
    np.testing.assert_allclose(
        cluster.h_eff + active_potential,
        cluster.fock,
        atol=1e-10,
        rtol=0,
    )
    overlap = mf.get_ovlp()
    np.testing.assert_allclose(
        cluster.c_total.T @ overlap @ cluster.c_total,
        np.eye(mf.mo_coeff.shape[1]),
        atol=1e-8,
        rtol=0,
    )
    assert cluster.nelec == (cluster.nocc, cluster.nocc)
    np.testing.assert_allclose(
        np.trace(result.solver.rdm1),
        sum(cluster.nelec),
        atol=1e-10,
        rtol=0,
    )
    assert result.solver.t1 is not None and result.solver.l1 is not None
    assert result.solver.t2 is not None and result.solver.l2 is not None
    assert result.solver.t1.shape == result.solver.l1.shape
    assert result.solver.t2.shape == result.solver.l2.shape


def test_ccsd_to_cisd_uses_intermediate_normalization():
    """直接固定 CCSD→CISD 的 disconnected singles 约定。"""

    t1 = np.array([[0.1, -0.2], [0.3, 0.4]])
    t2 = np.arange(16, dtype=float).reshape(2, 2, 2, 2) / 100
    result = SolverResult(
        method="CCSD",
        converged=True,
        energy=0.0,
        rdm1=np.zeros((4, 4)),
        rdm2=np.zeros((4, 4, 4, 4)),
        t1=t1,
        t2=t2,
    )
    c0, c1, c2 = ccsd_to_cisd(result)
    assert c0 == 1.0
    np.testing.assert_allclose(c1, t1, atol=0, rtol=0)
    np.testing.assert_allclose(
        c2,
        t2 + np.einsum("ia,jb->ijab", t1, t1),
        atol=0,
        rtol=0,
    )


def test_active_all_is_identity_and_active_subset_rebuilds_environment():
    mf = _rhf_vayesta_migration("H 0 0 0; H 0 0 0.735")

    baseline = EWF(mf, solver="FCI", bath_options={"bathtype": "dmet"})
    baseline_energy = baseline.kernel()

    all_active = EWF(mf, solver="FCI", bath_options={"bathtype": "dmet"})
    with all_active.iao_fragmentation() as fragmentation:
        for fragment in fragmentation.add_all_atomic_fragments():
            fragment.set_active_orbitals(list(range(fragment.n_full_orbitals)))
    np.testing.assert_allclose(all_active.kernel(), baseline_energy, atol=1e-10, rtol=0)
    assert all_active.result.fragmentation_complete
    overlap = mf.get_ovlp()
    for baseline_result, active_result in zip(
        baseline.result.fragments,
        all_active.result.fragments,
    ):
        np.testing.assert_allclose(
            active_result.bath.dmet_occupations,
            baseline_result.bath.dmet_occupations,
            atol=1e-8,
            rtol=0,
        )
        np.testing.assert_allclose(
            _ao_projector(active_result.cluster.c_active, overlap),
            _ao_projector(baseline_result.cluster.c_active, overlap),
            atol=1e-8,
            rtol=0,
        )
        np.testing.assert_allclose(
            active_result.e_corr_wf,
            baseline_result.e_corr_wf,
            atol=1e-10,
            rtol=0,
        )

    lih_mf = _rhf_vayesta_migration("Li 0 0 0; H 0 0 1.6")
    active = EWF(lih_mf, solver="FCI", bath_options={"bathtype": "dmet"})
    with active.iao_fragmentation() as fragmentation:
        lithium = fragmentation.add_atomic_fragment(0)
        fragmentation.add_atomic_fragment(1)
        lih_overlap = lih_mf.get_ovlp()
        unselected_coeff = lithium.c_full[:, [0, -1]]
        full_bath = build_bath(lithium, bathtype="dmet")
        full_cluster = build_cluster(lih_mf, full_bath)
        lithium.set_active_orbitals([1, 2, 3])
        environment_overlap = unselected_coeff.T @ lih_overlap @ lithium.c_env
        np.testing.assert_allclose(
            environment_overlap @ environment_overlap.T,
            np.eye(2),
            atol=1e-8,
            rtol=0,
        )

    with pytest.warns(RuntimeWarning, match="fragmentation is incomplete"):
        active.kernel()
    assert not active.result.fragmentation_complete
    assert active.result.n_unassigned_owner_orbitals == 2
    assert active.result.owner_projector_error > 1
    assert lithium.c_env.shape[1] == lih_mf.mo_coeff.shape[1] - 3
    assert lithium.cluster is not None
    assert np.linalg.norm(
        _ao_projector(full_cluster.c_active, lih_overlap)
        - _ao_projector(lithium.cluster.c_active, lih_overlap)
    ) > 1e-6


def test_active_selector_validation_and_locking():
    mf = _rhf_vayesta_migration("Li 0 0 0; H 0 0 1.6")
    emb = EWF(mf, solver="FCI", bath_options={"bathtype": "dmet"})
    with emb.iao_fragmentation() as fragmentation:
        lithium = fragmentation.add_atomic_fragment(0)
        fragmentation.add_atomic_fragment(1)
        with pytest.raises(ValueError, match="不能为空"):
            lithium.set_active_orbitals([])
        with pytest.raises(TypeError, match="布尔"):
            lithium.set_active_orbitals([True])
        with pytest.raises(ValueError, match="空字符串"):
            lithium.set_active_orbitals([""])
        with pytest.raises(TypeError, match="一维"):
            lithium.set_active_orbitals(np.array([[0, 1]]))
        with pytest.raises(TypeError, match="不能混合"):
            lithium.set_active_orbitals([0, "Li 2s"])
        with pytest.raises(ValueError, match="不能重复"):
            lithium.set_active_orbitals([0, 0])
        with pytest.raises(ValueError, match="越界"):
            lithium.set_active_orbitals([99])
        with pytest.raises(ValueError, match="没有匹配"):
            lithium.set_active_orbitals(["does-not-exist"])

        # 重叠标签按原始 IAO 顺序稳定去重，且不做能量重排。
        expected_indices = tuple(
            index
            for index, label in zip(lithium.full_orbital_indices, lithium.full_labels)
            if label[2] == "2p"
        )
        expected_labels = tuple(
            label for label in lithium.full_labels if label[2] == "2p"
        )
        lithium.set_active_orbitals(["Li 2p", "Li 2px"])
        assert lithium.active_orbital_indices == expected_indices
        assert lithium.active_labels == expected_labels

    with pytest.warns(RuntimeWarning, match="fragmentation is incomplete"):
        emb.kernel()
    with pytest.raises(RuntimeError, match="不能再修改"):
        lithium.set_active_orbitals([0])


def test_unknown_options_are_rejected():
    mf = _rhf_vayesta_migration("H 0 0 0; H 0 0 0.735")
    with pytest.raises(ValueError, match="solver must"):
        EWF(mf, solver="MP2")
    with pytest.raises(ValueError, match="energy_functional"):
        EWF(mf, energy_functional="unknown")
    with pytest.raises(ValueError, match="Unsupported bathtype"):
        EWF(mf, bath_options={"bathtype": "rpa"})
    with pytest.raises(TypeError, match="project_dmet_order"):
        EWF(mf, bath_options={"project_dmet_order": 1.5})
    with pytest.raises(TypeError, match="Unsupported bath option"):
        EWF(mf, bath_options={"screening": "rpa"})
    with pytest.raises(TypeError, match="Unsupported CCSD option"):
        EWF(mf, solver="CCSD", solver_options={"tailoring": True})
    with pytest.raises(TypeError, match="Unsupported FCI option"):
        EWF(mf, solver="FCI", solver_options={"init_guess": "CISD"})

    unconverged = scf.RHF(mf.mol)
    with pytest.raises(ValueError, match="must be converged"):
        EWF(unconverged)


def test_density_fitted_rhf_uses_consistent_cluster_eris():
    """DF Fock、MP2 bath 与 cluster ERI 必须使用同一 auxiliary basis。"""

    mf = _rhf_vayesta_migration("H 0 0 0; H 0 0 0.735")
    density_fitted = scf.RHF(mf.mol).density_fit().run()
    density_fitted_emb = EWF(density_fitted, solver="FCI")
    np.testing.assert_allclose(
        density_fitted_emb.kernel(),
        -1.1373326833980497,
        atol=1e-9,
        rtol=0,
    )
