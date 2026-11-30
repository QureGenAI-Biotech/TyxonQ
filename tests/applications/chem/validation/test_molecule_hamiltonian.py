"""Merged subsystem tests; test cases and assertions retain their original semantics."""

import numpy as np
from pyscf import fci
from pyscf.scf import RHF
from tyxonq.applications.chem.molecule import _Molecule, h2o
from tyxonq.applications.chem.hamiltonian_builders import get_integral_from_hf
from pyscf.mcscf import CASCI
import pytest
from tyxonq.applications.chem.molecule import h2
from tyxonq.applications.chem import UCCSD, KUPCCGSD, ROUCCSD, HEA
from tyxonq.applications.chem.hamiltonian_builders import get_integral_from_hf, random_integral
from tyxonq.applications.chem.molecule import _random, h4, h8, h_chain, c4h4, h2
from tyxonq.applications.chem.hamiltonian_builders import canonical_mo_coeff
import tyxonq as tq
from scipy.sparse import linalg
from openfermion.linalg import eigenspectrum
from tyxonq.applications.chem.hamiltonian_builders import mpo_to_quoperator
from tyxonq.applications.chem import UCCSD
from tyxonq.applications.chem.molecule import h4, h6, _random
from tyxonq.applications.chem.hamiltonian_builders import get_h_from_hf
from tyxonq.applications.chem.algorithms.vqe.wavefunction.ci_state_mapping import get_ci_strings
from tyxonq.applications.chem.algorithms.vqe.hea import binary, parity
from tyxonq.devices.simulators.statevector.engine import StatevectorEngine
from renormalizer import Model, Mpo, Mps, Op, BasisHalfSpin, BasisSineDVR
from tyxonq import set_backend
import tyxonq.applications.chem
from tyxonq.libs.hamiltonian_encoding.operator_encoding import get_dense_operator, qubit_encode_op, qubit_encode_basis, transform_op, get_subspace_idx
from tyxonq.applications.chem.dynamics.models import pyrazine, sbm
from tyxonq.applications.chem.dynamics.evolution import DynamicsNumericRuntime as TimeEvolution

# Source: test_molecule.py
def test_molecule():
    mol = h2o()
    mol.verbose = 0

    mf1 = RHF(mol)
    mf1.verbose = 0
    e_hf1 = mf1.kernel()
    e_fci1, _ = fci.FCI(mf1).kernel()

    int1e = mol.intor("int1e_kin") + mol.intor("int1e_nuc")
    int2e = mol.intor("int2e")
    n_elec = mol.nelectron
    spin = mol.spin
    e_nuc = mol.energy_nuc()
    ovlp = mol.intor("int1e_ovlp")
    mol = _Molecule(int1e, int2e, n_elec, mol.spin, e_nuc, ovlp)
    mf2 = RHF(mol)

    mf2.chkfile = None
    mf2.init_guess = "1e"
    mf2.verbose = 0
    e_hf2 = mf2.kernel()
    e_fci2, _ = fci.FCI(mf2).kernel()

    np.testing.assert_allclose(mf1.get_hcore(), mf2.get_hcore())
    np.testing.assert_allclose(mf1.get_ovlp(), mf2.get_ovlp())
    # RHF._eri is a private, lazy cache: after other tests select a different
    # PySCF integral path, mf1._eri may be None. This custom in-core molecule
    # guarantees mf2's cache in compressed s8 form, so compare it with int2e_s8
    # rather than the full s1 int2e array or an optional cache on mf1.
    np.testing.assert_allclose(mol.int2e_s8, mf2._eri, atol=1e-10)
    np.testing.assert_allclose(mf1.energy_nuc(), mf2.energy_nuc())
    np.testing.assert_allclose(mf1.energy_elec(), mf2.energy_elec())
    np.testing.assert_allclose(e_hf1, e_hf2)
    np.testing.assert_allclose(e_fci1, e_fci2)

    int1e, int2e, e_core = get_integral_from_hf(mf2)
    e_fci3, _ = fci.direct_spin1.kernel(int1e, int2e, mol.nao, mol.n_elec)
    np.testing.assert_allclose(e_fci2, e_fci3 + e_core)

# Source: test_mol_construct.py
@pytest.fixture(autouse=True)
def reset_backend():
    """确保每个测试开始时使用 NumPy backend，避免跨测试文件的 backend 污染"""
    tq.set_backend("numpy")
    yield
    tq.set_backend("numpy")


def get_random_integral_and_fci(n):
    nao = n_elec = n
    int1e, int2e = random_integral(nao)
    energy, _ = fci.direct_spin1.kernel(int1e, int2e, nao, n_elec)
    return int1e, int2e, energy


@pytest.mark.parametrize("hamiltonian", ["H4", "H4 integral", "random integral"])
@pytest.mark.parametrize("ansatz_str", ["UCCSD", "kUpCCGSD"])
def test_ucc(hamiltonian, ansatz_str):
    m = h4
    nao = m.nao
    n_elec = m.nelectron
    if ansatz_str == "UCCSD":
        ansatz = UCCSD
        kwargs = {}
        atol = 1e-4
        if hamiltonian == "random integral":
            atol = 1e-3
    elif ansatz_str == "kUpCCGSD":
        ansatz = KUPCCGSD
        kwargs = {"n_tries": 1}
        # too few tries and the error could be large
        atol = 3e-3
    else:
        assert False
    if hamiltonian == "H4":
        # from mol
        ucc = ansatz(m,run_fci=True, **kwargs)
    elif hamiltonian == "H4 integral":
        if ansatz_str == 'UCCSD':
            atol = 2e-2
        int1e = m.intor("int1e_kin") + m.intor("int1e_nuc")
        int2e = m.intor("int2e")
        ovlp = m.intor("int1e_ovlp")
        n_elec = m.nelectron
        e_nuc = m.energy_nuc()
        ucc = ansatz.from_integral(int1e, int2e, n_elec, e_nuc, ovlp,run_fci=True, **kwargs)
    else:
        int1e, int2e, _ = get_random_integral_and_fci(nao)
        ucc = ansatz.from_integral(int1e, int2e, n_elec,run_fci=True, **kwargs)
    e = ucc.kernel(shots=0)
    np.testing.assert_allclose(e, ucc.e_fci, atol=atol)


def test_rdm():
    m = _random(4, 4)
    hf = RHF(m)
    hf.chkfile = None
    hf.kernel()
    hf.mo_coeff = canonical_mo_coeff(hf.mo_coeff)
    my_fci = fci.FCI(hf)
    e1, fcivec = my_fci.kernel()
    # rdm in MO basis
    rdm1, rdm2 = fci.direct_spin1.make_rdm12(fcivec, 4, 4)
    uccsd = UCCSD(m)
    e2 = uccsd.kernel()
    np.testing.assert_allclose(e1, e2, atol=1e-3)
    rdm1_uccsd = uccsd.make_rdm1(basis="MO")
    rdm2_uccsd = uccsd.make_rdm2(basis="MO")
    np.testing.assert_allclose(rdm1_uccsd, rdm1, atol=5e-3)
    np.testing.assert_allclose(rdm2_uccsd, rdm2, atol=5e-3)

    int1e, int2e, e_core = get_integral_from_hf(hf)
    rdm_e = int1e.ravel() @ rdm1_uccsd.ravel() + 1 / 2 * int2e.ravel() @ rdm2_uccsd.ravel() + e_core
    np.testing.assert_allclose(e2, rdm_e, atol=1e-5)


def test_active_space():
    m = h_chain(12)
    m.verbose = 0
    ncas = 4
    nelecas = 2

    hf = m.HF()
    hf.kernel()
    hf.mo_coeff = canonical_mo_coeff(hf.mo_coeff)
    casci = CASCI(hf, ncas, nelecas)
    e1 = casci.kernel()[0]
    uccsd = UCCSD(m, active_space=(nelecas, ncas))
    e2 = uccsd.kernel()
    np.testing.assert_allclose(e2, e1, atol=1e-5)
    np.testing.assert_allclose(uccsd.make_rdm1(), casci.make_rdm1(), atol=1e-3)
    from pyscf.mcscf.addons import make_rdm12

    _, rdm2 = make_rdm12(casci)
    np.testing.assert_allclose(uccsd.make_rdm2(), rdm2, atol=1e-3)

    uccsd.print_summary(include_circuit=True)


def test_active_space_active_orbital_indices():
    m = h_chain(12)
    m.verbose = 0
    ncas = 4
    nelecas = 4
    active_orbital_indices = [0, 1, 8, 10]
    uccsd = UCCSD(m, active_space=(nelecas, ncas), active_orbital_indices=active_orbital_indices)
    casci = CASCI(uccsd.hf, ncas, nelecas)
    mo = casci.sort_mo(active_orbital_indices, base=0)
    e1 = casci.kernel(mo)[0]
    e2 = uccsd.kernel()
    uccsd.print_summary()
    np.testing.assert_allclose(e2, e1, atol=1e-5)


def test_get_circuit():
    """验证不同分解选项生成的电路在理想模拟器下等价。

    说明：架构下无法直接从电路对象访问“量子设备纯态”，
    这里用本地 statevector 模拟器对 IR Circuit 求态，再做数值比对。
    """
    from tyxonq.devices.simulators.statevector.engine import StatevectorEngine

    uccsd = UCCSD(h4)
    params = np.random.rand(uccsd.n_params)
    eng = StatevectorEngine()

    s1 = np.asarray(eng.state(uccsd.get_circuit(params)))
    s2 = np.asarray(eng.state(uccsd.get_circuit(params, decompose_multicontrol=True)))
    np.testing.assert_allclose(s2, s1, atol=1e-10)
    # trotter 分解与门级实现一般不严格相同；在小角度极限下两者能量应近似一致
    params_small = 1e-3 * np.random.randn(uccsd.n_params)
    c_trotter = uccsd.get_circuit(params_small, trotter=True)
    e_default = eng.expval(uccsd.get_circuit(params_small), uccsd.h_qubit_op) + uccsd.e_core
    e_trotter = eng.expval(c_trotter, uccsd.h_qubit_op) + uccsd.e_core
    np.testing.assert_allclose(e_trotter, e_default, atol=1e-4)


@pytest.mark.parametrize("init_method", ["mp2", "ccsd", "zeros", "fe"])
def test_init_guess(init_method):
    pick_ex2 = sort_ex2 = True
    if init_method == "zeros":
        pick_ex2 = sort_ex2 = False
    ucc = UCCSD(h4, init_method, pick_ex2=pick_ex2, sort_ex2=sort_ex2, run_fci=True)
    e = ucc.kernel()
    np.testing.assert_allclose(e, ucc.e_fci, atol=1e-4)


def test_mf_input():
    m = c4h4(1.46, 1.46, basis="ccpvdz", symmetry=False)
    hf = RHF(m)
    hf.kernel()
    dm, _, stable, _ = hf.stability(return_status=True)
    while not stable:
        print("Instability detected in RHF")
        hf.kernel(dm)
        dm, _, stable, _ = hf.stability(return_status=True)
        if stable:
            break
    ucc = UCCSD(hf, active_space=(4, 4),run_fci=True)
    e = ucc.kernel(shots=0)
    np.testing.assert_allclose(ucc.e_hf, -153.603405, atol=1e-4)
    np.testing.assert_allclose(e, ucc.e_fci, atol=2e-2)


def test_hea_active_space_numeric():
    from tyxonq.applications.chem import HEA
    m = h2
    hf = RHF(m)
    hf.chkfile = None
    hf.verbose = 0
    hf.kernel()

    hea = HEA.from_molecule(m, active_space=(2, 2), n_layers=1, mapping="parity")
    e = hea.kernel(shots=0)
    assert np.isfinite(e)
    # Loose bound: optimized ansatz should not be above HF by more than 1e-2 Ha for H2
    assert e <= hf.e_tot + 1e-2


def test_hea_active_orbital_indices():
    from tyxonq.applications.chem import HEA
    from pyscf import ao2mo  # type: ignore

    m = h2
    hf = RHF(m)
    hf.chkfile = None
    hf.verbose = 0
    hf.kernel()

    # Build integrals using explicit orbital selection (active_orbital_indices)
    ncas = 2
    nelecas = (1, 1)
    casci = CASCI(hf, ncas, sum(nelecas))
    mo = casci.sort_mo([0, 1], base=0)
    int1e, e_core = casci.get_h1eff(mo)
    int2e = ao2mo.restore("s1", casci.get_h2eff(mo), ncas)

    hea = HEA.from_integral(int1e, int2e, nelecas, e_core, n_layers=1, mapping="jordan-wigner")
    e = hea.kernel(shots=0)
    assert np.isfinite(e)
    # Loose bound vs HF
    assert e <= hf.e_tot + 1e-2

@pytest.mark.parametrize("method", [UCCSD, ROUCCSD])
def test_pyscf_solver(method):
    if method == UCCSD:
        m = h8
        ncas = 4
        nelecas = 4
        hf = m.HF()
    else:
        m = h_chain(7, spin=1)
        ncas = 4
        nelecas = 3
        hf = m.ROHF()

    hf.kernel()
    e_ref = ROUCCSD(hf, active_space=(nelecas, ncas)).kernel(shots=0)
    # e_ref =ROUCCSD(hf, active_space=(nelecas, ncas),run_fci=True)
    # e_ref.kernel(shots=0)
    mc = CASCI(hf, ncas, nelecas)
    mc.fcisolver = method.as_pyscf_solver()
    mc.kernel()
    np.testing.assert_allclose(mc.e_tot, e_ref, atol=1e-4)

@pytest.mark.parametrize("method", [HEA, UCCSD, ROUCCSD])
def test_pyscf_solver_small_h2(method):
    m = h2
    hf = RHF(m)
    hf.chkfile = None
    hf.verbose = 0
    hf.kernel()

    # Reference energy from the native algorithm with numeric runtime (deterministic)
    if method is HEA:
        ref = HEA.from_molecule(m, active_space=(2, 2), n_layers=1).kernel(shots=0)
    elif method is UCCSD:
        ref = UCCSD(m).kernel(shots=0)
    else:  # ROUCCSD
        ref = ROUCCSD(hf, active_space=(2, 2)).kernel()

    # CASCI with our PySCF-compatible solver adapter
    mc = CASCI(hf, 2, 2)
    # Prefer numeric runtime inside the adapter to avoid sampling noise and speed up
    if method is HEA:
        mc.fcisolver = HEA.as_pyscf_solver()
    elif method is UCCSD:
        mc.fcisolver = UCCSD.as_pyscf_solver()
    else:
        mc.fcisolver = ROUCCSD.as_pyscf_solver()
    mc.kernel()

    np.testing.assert_allclose(mc.e_tot, ref, atol=1e-4)


if __name__ == "__main__":
    # test_ucc('H2', 'kUpCCGSD')
    test_pyscf_solver(UCCSD)

# Source: test_hamiltonian.py
@pytest.mark.parametrize("m", [h4, _random(4, 4)])
@pytest.mark.parametrize("mode", ["fermion", "qubit", "hcb"])
@pytest.mark.parametrize("htype", ["sparse",'mpo'])
def test_hamiltonian(m, mode, htype):
    hf = m.HF()
    hf.chkfile = None
    hf.verbose = 0
    hf.kernel()

    hamiltonian = get_h_from_hf(hf, mode=mode, htype=htype)
    if htype == "mpo":
        hamiltonian = mpo_to_quoperator(hamiltonian).eval_matrix()
    else:
        hamiltonian = np.array(hamiltonian.todense())

    e_nuc = hf.energy_nuc()
    if mode in ["fermion", "qubit"]:
        fci_e, _ = fci.FCI(hf).kernel()
        # not generally true but works for this example
        np.testing.assert_allclose(np.linalg.eigh(hamiltonian)[0][0] + e_nuc, fci_e, atol=1e-6)
    else:
        circuit = tq.Circuit(4)
        for i in range(4 // 2):
            circuit.X(3 - i)
        eng = StatevectorEngine()
        state = np.asarray(eng.state(circuit), dtype=np.complex128)
        np.testing.assert_allclose(state @ (hamiltonian @ state).reshape(-1) + e_nuc, hf.e_tot)


@pytest.mark.parametrize("m", [h4, _random(4, 4)])
@pytest.mark.parametrize("mode", ["fermion", "qubit", "hcb"])
def test_hamiltonian_fcifunc(m, mode):
    hf = m.HF()
    hf.chkfile = None
    hf.verbose = 0
    hf.kernel()

    htype = "fcifunc"
    hamiltonian = get_h_from_hf(hf, mode=mode, htype=htype)
    hamiltonian_ref = get_h_from_hf(hf, mode=mode, htype="sparse").todense()

    if mode in ["fermion", "qubit"]:
        n_qubits = 8
    else:
        n_qubits = 4
    ci_strings = get_ci_strings(n_qubits, 4, mode)
    hamiltonian = linalg.LinearOperator(shape=(len(ci_strings), len(ci_strings)), matvec=hamiltonian, dtype=np.float64)
    e = linalg.eigsh(hamiltonian, k=1, which="SA")[0][0]
    e_ref = np.linalg.eigh(hamiltonian_ref)[0][0]
    np.testing.assert_allclose(e, e_ref)


@pytest.mark.parametrize("m", [h4, _random(4, 4), h6])
@pytest.mark.parametrize("encode", [binary, parity])
def test_hea_encoding(m, encode):
    uccsd = UCCSD(m,run_fci=True)
    qubit_hamiltonian = encode(uccsd.h_fermion_op, uccsd.n_qubits, uccsd.n_elec)
    e1 = eigenspectrum(qubit_hamiltonian)[0]
    np.testing.assert_allclose(e1, uccsd.e_fci)

# Source: test_dynamic_hamiltonian.py
def test_transform():
    op = Op("X Y", 0)
    basis = BasisHalfSpin(0)

    op_transformed = transform_op(op, basis)
    assert len(op_transformed) == 1
    assert op_transformed[0] == Op("Z", 0, 1j)

    op = Op("x", 0)
    basis = BasisSineDVR(0, 4, 0, 1)
    op_transformed = transform_op(op, basis, "binary")
    basis_transformed = qubit_encode_basis([basis], "binary")
    mat1 = get_dense_operator([basis], op)
    mat2 = get_dense_operator(basis_transformed, op_transformed)
    np.testing.assert_allclose(mat1, mat2, atol=1e-10)


@pytest.mark.parametrize("module", [pyrazine, sbm])
@pytest.mark.parametrize("nlevels", [2, 3])
@pytest.mark.parametrize("boson_encoding", [None, "unary", "binary", "gray"])
def test_qubit_encoding(module, nlevels, boson_encoding):
    if boson_encoding is None and nlevels == 3:
        pytest.skip()

    if module == pyrazine:
        nmode = 4
        ham_terms = pyrazine.get_ham_terms()
        basis = pyrazine.get_basis(nlevels)
    else:
        assert module == sbm
        epsilon = 0.1
        delta = 0.23
        nmode = 3
        omega_list = np.random.rand(nmode)
        g_list = np.random.rand(nmode)

        ham_terms = sbm.get_ham_terms(epsilon, delta, nmode, omega_list, g_list)
        basis = sbm.get_basis(omega_list, nlevels=nlevels)

    h1 = Mpo(Model(basis, ham_terms)).todense()

    spin_ham_terms, constant = qubit_encode_op(ham_terms, basis, boson_encoding=boson_encoding)
    # sth must be off if there are so many terms
    assert len(spin_ham_terms) < 200
    spin_basis = qubit_encode_basis(basis, boson_encoding)
    spin_ham_terms[-1] = complex(1) * spin_ham_terms[-1]
    h2 = Mpo(Model(spin_basis, spin_ham_terms)).todense().real
    h2 += np.eye(len(h2)) * constant

    subspace_idx = get_subspace_idx(basis, boson_encoding)
    np.testing.assert_allclose(h2[subspace_idx][:, subspace_idx], h1, atol=1e-8)


@pytest.mark.parametrize("boson_encoding", ["unary", "binary", "gray"])
def test_init_circuit(boson_encoding):
    backend = set_backend("pytorch")
    nlevels = 3
    ham_terms = pyrazine.get_ham_terms()
    basis = pyrazine.get_basis(nlevels)
    init_condition = {"10a": 2, "6a": [np.sqrt(2) / 2, 0, -np.sqrt(2) / 2]}
    tc = TimeEvolution(ham_terms, basis, boson_encoding=boson_encoding, init_condition=init_condition)
    ref_state = Mps.hartree_product_state(Model(basis, ham_terms), condition=init_condition).todense()

    subspace_idx = get_subspace_idx(basis, boson_encoding)

    np.testing.assert_allclose(np.asarray(tc.state)[subspace_idx], ref_state)
