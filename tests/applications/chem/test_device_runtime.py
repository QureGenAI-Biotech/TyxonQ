"""Merged subsystem tests; test cases and assertions retain their original semantics."""

from __future__ import annotations

import math
import pytest
import time
import numpy as np
from pyscf import gto, mcscf, qmmm, scf
from tyxonq.applications.chem.algorithms.sqd import lucj_sampler
from tyxonq.applications.chem.interfaces import qc_scanner
from itertools import combinations
from pyscf import gto, scf, mcscf

# Source: test_hea_device_smoke.py
def test_headevice_energy_smoke():
    from tyxonq.applications.chem.algorithms import HEA

    # Simple 2-qubit Z Hamiltonian: H = Z0 + Z1
    H = [(1.0, [("Z", 0)]), (1.0, [("Z", 1)])]
    hea = HEA(n_qubits=2, layers=1, hamiltonian=H)

    e = hea.energy(shots=1024, provider="simulator", device="statevector")
    assert isinstance(e, float) and math.isfinite(e)

    e2, g = hea.energy_and_grad(hea.init_guess, shots=512, provider="simulator", device="statevector")
    assert isinstance(e2, float)
    assert g.shape == (hea.n_params,)

# Source: test_qc_scanner_hea_device.py
_T0 = time.time()


def _step(msg):
    """步骤进度日志（pytest -s 可见）。"""
    print(f"  [{time.time() - _T0:6.1f}s] {msg}", flush=True)


def _has_pyscf():
    try:
        import pyscf  # noqa: F401
        return True
    except Exception:
        return False


needs_pyscf = pytest.mark.skipif(not _has_pyscf(), reason="PySCF not installed; skipping.")

B2A = 0.52917721092
# 水几何（Å）与 E6b/E9 同款嵌入体系：QM 水 + tip3p MM 水
H2O_ANG = np.array([(0.0, 0.0, 0.1173), (0.0, 0.7572, -0.4692), (0.0, -0.7572, -0.4692)])
H2O_BOHR = H2O_ANG / B2A
MM_POS_BOHR = (H2O_ANG + np.array([2.9, 0.8, 0.3])) / B2A
MM_CHARGES = np.array([-0.834, 0.417, 0.417])
SPEC = [("O", tuple(H2O_ANG[0])), ("H", tuple(H2O_ANG[1])), ("H", tuple(H2O_ANG[2]))]


@needs_pyscf
def test_hea_scanner_sampling_passthrough():
    """shots=0 与 numeric 一致；shots>0 采样档全链路跑通且落在统计容差内。"""
    from tyxonq.applications.chem.interfaces import qc_scanner

    _step("HEA numeric 参考优化…")
    scan_ref = qc_scanner(SPEC, basis="sto-3g", active_space=(4, 4), unit="Bohr",
                          method="hea", solver_kwargs={"shots": 0})
    e_ref, _ = scan_ref(H2O_BOHR)

    _step("HEA device 解析档（shots=0）…")
    scan = qc_scanner(SPEC, basis="sto-3g", active_space=(4, 4), unit="Bohr",
                      method="hea",
                      solver_kwargs={"n_layers": 1,
                                     "provider": "simulator", "device": "statevector",
                                     "shots": 0})
    e_dev, _ = scan(H2O_BOHR)
    assert float(e_dev) == pytest.approx(float(e_ref), rel=1e-8)

    # 采样档：HEA 的真实工作形态（真机提交同款链路）。
    # 带噪优化收敛损失是重尾分布：4096 shots 实测偶发 +0.1 Ha 量级坏抽签
    # （会超过 3e-2 容差），8192 shots 多次实测稳定在 ~1e-3；故用 8192 + 3e-2，
    # 对曾经的 0.25 Ha 量级位序回归仍有 8 倍余量。
    _step("HEA 采样档（shots=8192，带噪变分优化，预计数分钟）…")
    scan_s = qc_scanner(SPEC, basis="sto-3g", active_space=(4, 4), unit="Bohr",
                        method="hea",
                        solver_kwargs={"n_layers": 1,
                                       "provider": "simulator", "device": "statevector",
                                       "shots": 8192})
    e_s, _ = scan_s(H2O_BOHR)
    assert abs(float(e_s) - float(e_ref)) < 3e-2

    assert scan_s.fcisolver.instance is not None
    assert scan_s.fcisolver.device_opts["shots"] == 8192
    assert scan_s.fcisolver.device_opts["provider"] == "simulator"
    assert scan_s.fcisolver.device_opts["device"] == "statevector"


@needs_pyscf
def test_hea_scanner_embedding_sampling():
    """method='hea' + 静电嵌入 + 采样档：能量位移存在，MM 电荷进入哈密顿量。"""
    from tyxonq.applications.chem.interfaces import qc_scanner

    _step("HEA 嵌入采样档（shots=4096，带噪变分优化，预计数分钟）…")
    scan = qc_scanner(SPEC, basis="sto-3g", active_space=(4, 4), unit="Bohr",
                      method="hea", mm_charges=(MM_POS_BOHR, MM_CHARGES),
                      solver_kwargs={"n_layers": 1,
                                     "provider": "simulator", "device": "statevector",
                                     "shots": 4096})
    e_emb, de = scan(H2O_BOHR)

    _step("裸算 numeric 对照…")
    scan_bare = qc_scanner(SPEC, basis="sto-3g", active_space=(4, 4), unit="Bohr",
                           method="hea", solver_kwargs={"shots": 0})
    e_bare, _ = scan_bare(H2O_BOHR)

    assert abs(float(e_emb) - float(e_bare)) > 1e-4, "MM 电荷未进入哈密顿量"
    assert np.asarray(de).shape == (3, 3)

# Source: test_qc_scanner_sqd_device.py
# 水几何（Å）与 E6b/E9/E10 同款嵌入体系：QM 水 + tip3p MM 水





SYMBOLS = ("O", "H", "H")
NCAS, NELECAS = 4, (2, 2)


def _ref_mf(with_mm: bool = False):
    """在 ``H2O_BOHR`` 几何上建 RHF（可选叠加 tip3p MM 嵌入），供 lucj_sampler 初始化 LUCJ 参数。

    sampler 只用 ``mf`` 的 ``mo_coeff`` 做活性空间 frozen-CCSD → LUCJ 参数（只算一次，
    跨几何复用）；每帧实际的 h1/h2 由 qc_scanner 内部 CASCI 在**当前几何**上给出。
    嵌入场景须用同一嵌入 mf 初始化，LUCJ 参考才与实际哈密顿量一致。
    """
    mol = gto.M(
        atom=[(s, tuple(c)) for s, c in zip(SYMBOLS, H2O_BOHR)],
        basis="sto-3g", unit="Bohr", verbose=0,
    )
    mf = scf.RHF(mol)
    if with_mm:
        mf = qmmm.add_mm_charges(mf, MM_POS_BOHR, MM_CHARGES, unit="Bohr")
    return mf.run()


def _full_cas_energy(mf) -> float:
    """同一 mf 上的全 CAS（FCI in active space）能量：SQD 冻结子空间的变分下界参考。"""
    return float(mcscf.CASCI(mf, NCAS, NELECAS).kernel()[0])


@needs_pyscf
def test_sqd_sampler_frozen_energy_and_gradient():
    """numeric 采样路径：冻结子空间能量近全 CAS（变分上界），解析梯度与有限差分一致。

    首帧采样确定子空间后锁存，后续几何复用同一子空间——能量面光滑，
    故 pyscf CASCI 解析核梯度应是该冻结面导数，与有限差分吻合（subspace="frozen"
    是唯一允许解析梯度 / MD 的模式）。这是采样路径（非显式 ci_strs）在门面层的验证。
    """
    mf = _ref_mf()
    e_full = _full_cas_energy(mf)

    sampler = lucj_sampler(mf, n_layers=1, shots=4096, noise_p=0.0, seed=7, runtime="numeric")
    scan = qc_scanner(SPEC, basis="sto-3g", active_space=(sum(NELECAS), NCAS), unit="Bohr",
                      method="sqd", sampler=sampler, subspace="frozen")

    coords = H2O_BOHR.copy()
    e0, de0 = scan(coords)
    de0 = np.asarray(de0)

    # 采样冻结子空间是全 CAS 的变分上界且近 FCI（对齐守卫用例 5：+7.4e-3 量级）。
    assert 0.0 < float(e0) - e_full < 0.05
    assert de0.shape == (3, 3) and np.all(np.isfinite(de0))

    # 冻结面光滑 → 解析梯度 == 有限差分（同 scanner 复用冻结子空间；步长对齐用例 2）。
    h = 1.89e-3  # ≈ 1e-3 Angstrom

    def energy_at(atom: int, axis: int, hh: float) -> float:
        c = coords.copy()
        c[atom, axis] += hh
        e, _ = scan(c)
        return float(e)

    for atom, axis in ((1, 2), (2, 1)):
        fd = (energy_at(atom, axis, h) - energy_at(atom, axis, -h)) / (2 * h)
        assert abs(de0[atom, axis] - fd) < 1e-4


@needs_pyscf
def test_sqd_device_runtime_passthrough():
    """device 采样档（runtime='device'）经 devices.base.run 真实执行，与 numeric 档一致。

    LUCJ 电路补满 measure_z 后提交到 simulator::statevector，取回计数 → 反转 →
    run_sqd_fermion 冻结子空间。因 H2O/sto-3g 的 LUCJ（n_layers=1）分布高度集中于
    HF 行列式，device 与 numeric 冻到同一子空间，能量应吻合（容差给采样统计偏差
    6e-3，足以抓住曾经的 3 Ha 量级位序回归）；两档都须落在全 CAS 化学精度内。
    """
    mf = _ref_mf()
    e_full = _full_cas_energy(mf)

    scan_num = qc_scanner(SPEC, basis="sto-3g", active_space=(sum(NELECAS), NCAS), unit="Bohr",
                          method="sqd", subspace="frozen",
                          sampler=lucj_sampler(mf, n_layers=1, shots=4096, seed=7, runtime="numeric"))
    e_num, _ = scan_num(H2O_BOHR)

    scan_dev = qc_scanner(SPEC, basis="sto-3g", active_space=(sum(NELECAS), NCAS), unit="Bohr",
                          method="sqd", subspace="frozen",
                          sampler=lucj_sampler(mf, n_layers=1, shots=4096,
                                               runtime="device", provider="simulator",
                                               device="statevector"))
    e_dev, de_dev = scan_dev(H2O_BOHR)

    assert abs(float(e_dev) - float(e_num)) < 6e-3, "device 采样档与 numeric 档能量不一致"
    assert 0.0 < float(e_dev) - e_full < 0.05
    assert np.asarray(de_dev).shape == (3, 3) and np.all(np.isfinite(de_dev))


@needs_pyscf
def test_sqd_device_runtime_rejects_zero_shots():
    """device 采样档必须 shots>0（要有样本才能确定子空间）；shots<=0 应被拒绝。"""
    mf = _ref_mf()
    with pytest.raises(ValueError, match="shots > 0"):
        lucj_sampler(mf, runtime="device", provider="simulator", device="statevector", shots=0)


@needs_pyscf
def test_sqd_embedding_with_sampler():
    """method='sqd' + 采样路径 + 静电嵌入：能量位移存在、mm_gradient 正确、device 档一致。

    MM 点电荷经 qc_scanner 内部 qmmm.add_mm_charges 进入哈密顿量；sampler 用同一
    嵌入 mf 初始化 LUCJ 参数。嵌入能量必须相对裸体系有可测位移；mm_gradient 返回
    当前态对 MM 粒子的反作用力（形状 (n_mm, 3)）。device 档与 numeric 档能量一致。
    """
    mf_emb = _ref_mf(with_mm=True)

    sampler_num = lucj_sampler(mf_emb, n_layers=1, shots=4096, seed=7, runtime="numeric")
    scan_emb = qc_scanner(SPEC, basis="sto-3g", active_space=(sum(NELECAS), NCAS), unit="Bohr",
                          method="sqd", sampler=sampler_num, subspace="frozen",
                          mm_charges=(MM_POS_BOHR, MM_CHARGES))
    e_emb, de_emb = scan_emb(H2O_BOHR)
    g_mm = np.asarray(scan_emb.mm_gradient())

    # 裸体系（无 MM）对照：嵌入必须真实改变能量。
    sampler_bare = lucj_sampler(_ref_mf(), n_layers=1, shots=4096, seed=7, runtime="numeric")
    scan_bare = qc_scanner(SPEC, basis="sto-3g", active_space=(sum(NELECAS), NCAS), unit="Bohr",
                           method="sqd", sampler=sampler_bare, subspace="frozen")
    e_bare, _ = scan_bare(H2O_BOHR)

    assert abs(float(e_emb) - float(e_bare)) > 1e-4, "MM 电荷未进入哈密顿量"
    assert np.asarray(de_emb).shape == (3, 3)
    assert g_mm.shape == (MM_POS_BOHR.shape[0], 3) and np.all(np.isfinite(g_mm))

    # device 采样档 + 同一嵌入：与 numeric 档能量一致（证明 device 路径穿透到嵌入体系）。
    sampler_dev = lucj_sampler(mf_emb, n_layers=1, shots=4096,
                               runtime="device", provider="simulator", device="statevector")
    scan_dev = qc_scanner(SPEC, basis="sto-3g", active_space=(sum(NELECAS), NCAS), unit="Bohr",
                          method="sqd", sampler=sampler_dev, subspace="frozen",
                          mm_charges=(MM_POS_BOHR, MM_CHARGES))
    e_dev, _ = scan_dev(H2O_BOHR)
    assert abs(float(e_dev) - float(e_emb)) < 6e-3

# Source: test_qc_scanner_uccsd_device.py
# 水几何（Å）与 E6b/E9 同款嵌入体系：QM 水 + tip3p MM 水







@needs_pyscf
def test_uccsd_device_opts_passthrough():
    """solver_kwargs 里的 shots/provider/device 透传到 UCCSD.kernel（simulator 档）。

    shots=0 回退解析路径，应与 numeric 参考在数值上完全一致；
    shots>0 采样档同链路可跑通且落在化学精度内（证明 device 路径真实执行）。
    """
    from tyxonq.applications.chem.interfaces import qc_scanner

    scan_ref = qc_scanner(SPEC, basis="sto-3g", active_space=(4, 4), unit="Bohr",
                          method="uccsd", solver_kwargs={"shots": 0})
    e_ref, de_ref = scan_ref(H2O_BOHR)

    scan = qc_scanner(SPEC, basis="sto-3g", active_space=(4, 4), unit="Bohr",
                      method="uccsd",
                      solver_kwargs={"provider": "simulator",
                                     "device": "statevector", "shots": 0})
    e_dev, de_dev = scan(H2O_BOHR)
    assert float(e_dev) == pytest.approx(float(e_ref), rel=1e-10)
    assert np.max(np.abs(np.asarray(de_dev) - np.asarray(de_ref))) < 1e-8

    # 采样档：device 路径真实执行（4096 shots 的统计偏差典型 ~3e-3，
    # 容差给 6e-3；足以抓住曾经的 0.25 Ha 量级位序回归）
    scan_s = qc_scanner(SPEC, basis="sto-3g", active_space=(4, 4), unit="Bohr",
                        method="uccsd",
                        solver_kwargs={"provider": "simulator",
                                       "device": "statevector", "shots": 4096})
    e_s, _ = scan_s(H2O_BOHR)
    assert abs(float(e_s) - float(e_ref)) < 6e-3


@needs_pyscf
def test_uccsd_embedding_with_device_opts():
    """method='uccsd' + 静电嵌入 + device_opts：能量位移与 mm_gradient 与 numeric 一致。"""
    from tyxonq.applications.chem.interfaces import qc_scanner

    scan = qc_scanner(SPEC, basis="sto-3g", active_space=(4, 4), unit="Bohr",
                      method="uccsd", mm_charges=(MM_POS_BOHR, MM_CHARGES),
                      solver_kwargs={"provider": "simulator",
                                     "device": "statevector", "shots": 0})
    e_emb, de = scan(H2O_BOHR)
    g_mm = np.asarray(scan.mm_gradient())

    scan_num = qc_scanner(SPEC, basis="sto-3g", active_space=(4, 4), unit="Bohr",
                          method="uccsd", mm_charges=(MM_POS_BOHR, MM_CHARGES),
                          solver_kwargs={"shots": 0})
    e_num, de_num = scan_num(H2O_BOHR)
    g_num = np.asarray(scan_num.mm_gradient())

    scan_bare = qc_scanner(SPEC, basis="sto-3g", active_space=(4, 4), unit="Bohr",
                           method="uccsd", solver_kwargs={"shots": 0})
    e_bare, _ = scan_bare(H2O_BOHR)

    assert abs(float(e_emb) - float(e_bare)) > 1e-4, "MM 电荷未进入哈密顿量"
    assert float(e_emb) == pytest.approx(float(e_num), rel=1e-10)
    assert np.asarray(de).shape == (3, 3)
    assert np.max(np.abs(np.asarray(de) - np.asarray(de_num))) < 1e-8
    assert g_mm.shape == (3, 3) and np.max(np.abs(g_mm - g_num)) < 1e-8

# Source: test_qc_scanner_hea.py
# 水几何（Å）与 E6b/E9 同款嵌入体系：QM 水 + tip3p MM 水







@needs_pyscf
def test_hea_device_opts_passthrough():
    """solver_kwargs 里的 shots/provider/device 透传到 HEA.kernel（simulator 档）。"""
    from tyxonq.applications.chem.interfaces import qc_scanner

    scan = qc_scanner(SPEC, basis="sto-3g", active_space=(4, 4), unit="Bohr",
                      method="hea",
                      solver_kwargs={"provider": "simulator",
                                     "device": "statevector", "shots": 0})
    e_dev, _ = scan(H2O_BOHR)

    assert scan.fcisolver.instance is not None
    assert scan.fcisolver.device_opts == {
        "provider": "simulator", "device": "statevector", "shots": 0,
    }

    # shots=0 回退解析路径：与 numeric 参考一致
    scan_ref = qc_scanner(SPEC, basis="sto-3g", active_space=(4, 4), unit="Bohr",
                          method="hea", solver_kwargs={"shots": 0})
    e_ref, _ = scan_ref(H2O_BOHR)
    assert float(e_dev) == pytest.approx(float(e_ref), rel=1e-8)


@needs_pyscf
def test_hea_embedding_with_device_opts():
    """method='hea' + 静电嵌入 + 真机参数占位：能量位移与 mm_gradient 可用。"""
    from tyxonq.applications.chem.interfaces import qc_scanner

    scan = qc_scanner(SPEC, basis="sto-3g", active_space=(4, 4), unit="Bohr",
                      method="hea",
                      mm_charges=(MM_POS_BOHR, MM_CHARGES),
                      solver_kwargs={"provider": "simulator",
                                     "device": "statevector", "shots": 0})
    e_emb, de = scan(H2O_BOHR)
    g_mm = np.asarray(scan.mm_gradient())

    scan_bare = qc_scanner(SPEC, basis="sto-3g", active_space=(4, 4), unit="Bohr",
                           method="hea", solver_kwargs={"shots": 0})
    e_bare, _ = scan_bare(H2O_BOHR)

    assert abs(float(e_emb) - float(e_bare)) > 1e-4, "MM 电荷未进入哈密顿量"
    assert np.asarray(de).shape == (3, 3)
    assert g_mm.shape == (3, 3) and np.linalg.norm(g_mm) > 1e-4

# Source: test_qc_scanner.py
H2O_ATOM = "O 0 0 0; H 0 -0.757 0.587; H 0 0.757 0.587"
ALL_STRS = [sum(1 << o for o in occ) for occ in combinations(range(4), 2)]


def _reference(mol):
    mf = scf.RHF(mol).run()
    mc = mcscf.CASCI(mf, 4, (2, 2))
    e_tot = mc.kernel()[0]
    # 注意：不能用 as_scanner()(mol.atom_coords())——裸数组会按 mol.unit（Å）
    # 解读而 atom_coords() 返回 Bohr，几何被缩小 1.889 倍。直接 kernel() 无此问题。
    de = mc.nuc_grad_method().kernel()
    return e_tot, np.asarray(de)


@pytest.mark.skipif(not _has_pyscf(), reason="PySCF not installed; skipping qc_scanner tests.")
def test_uccsd_path_matches_stock_casci():
    """用例 5：VQE 族（UCCSD）路径回归。

    实测基准（§4.1）：max|dg| = 2.91e-06（残余误差为 ansatz 误差）。
    """
    scan = qc_scanner(H2O_ATOM, basis="sto-3g", active_space=(4, 4), method="uccsd")
    mol = gto.M(atom=H2O_ATOM, basis="sto-3g", verbose=0)
    e, de = scan(mol.atom_coords())
    e_ref, de_ref = _reference(mol)

    assert abs(e - e_ref) < 1e-4  # ansatz 能量误差量级
    assert np.abs(np.asarray(de) - de_ref).max() < 1e-4


@pytest.mark.skipif(not _has_pyscf(), reason="PySCF not installed; skipping qc_scanner tests.")
def test_cross_geometry_consistency():
    """用例 6a：同一 scanner 连续吃两个几何，均与 stock CASCI 一致。"""
    scan = qc_scanner(
        H2O_ATOM,
        basis="sto-3g",
        active_space=(4, 4),
        solver_kwargs={"ci_strs": (ALL_STRS, ALL_STRS)},
    )
    mol = gto.M(atom=H2O_ATOM, basis="sto-3g", verbose=0)
    coords0 = mol.atom_coords()
    for dz in (0.0, 0.05):
        coords = coords0.copy()
        coords[1, 2] += dz
        e, de = scan(coords)

        m2 = gto.M(
            atom=[(sym, c.tolist()) for sym, c in zip(("O", "H", "H"), coords)],
            basis="sto-3g",
            unit="Bohr",
            verbose=0,
        )
        e_ref, de_ref = _reference(m2)
        assert abs(e - e_ref) < 1e-7
        assert np.abs(np.asarray(de) - de_ref).max() < 1e-6


@pytest.mark.skipif(not _has_pyscf(), reason="PySCF not installed; skipping qc_scanner tests.")
def test_mm_charges_consistency():
    """用例 6b：mm_charges 与手工 qmmm.add_mm_charges 链路一致，且电荷真进哈密顿量。

    实测基准（§4.1）：与手工链路 dE = 2.96e-07；MM 电荷带来 ~1e-2 Ha 量级位移。
    """
    from pyscf import qmmm

    mol = gto.M(atom=H2O_ATOM, basis="sto-3g", verbose=0)
    mm_coords = np.array([[0.0, 3.0, 0.0]])
    mm_q = np.array([-1.0])

    # 手工链路
    mf = scf.RHF(mol)
    mf = qmmm.add_mm_charges(mf, mm_coords, mm_q)
    mf.run()
    mc = mcscf.CASCI(mf, 4, (2, 2))
    mc.fcisolver = _make_full_cas_solver()
    e_ref = mc.kernel()[0]
    de_ref = mc.nuc_grad_method().kernel()

    scan = qc_scanner(
        H2O_ATOM,
        basis="sto-3g",
        active_space=(4, 4),
        mm_charges=(mm_coords, mm_q),
        solver_kwargs={"ci_strs": (ALL_STRS, ALL_STRS)},
    )
    e, de = scan(mol.atom_coords())
    # 两条链各自跑 DIIS-SCF，收敛差异 ~1e-8，容差取 1e-7
    assert abs(e - e_ref) < 1e-7
    assert np.abs(np.asarray(de) - np.asarray(de_ref)).max() < 1e-5

    # MM 电荷必须真实影响结果（对照无 MM 的能量）
    scan_bare = qc_scanner(
        H2O_ATOM,
        basis="sto-3g",
        active_space=(4, 4),
        solver_kwargs={"ci_strs": (ALL_STRS, ALL_STRS)},
    )
    e_bare, _ = scan_bare(mol.atom_coords())
    assert abs(e - e_bare) > 1e-3


def _make_full_cas_solver():
    from tyxonq.applications.chem.algorithms.sqd import as_pyscf_solver

    return as_pyscf_solver(ci_strs=(ALL_STRS, ALL_STRS))

# Source: test_ucc_device_runtime_smoke.py
def test_ucc_device_execution_smoke():
    pytest.importorskip("pyscf")
    from tyxonq.applications.chem.algorithms.vqe.uccsd import UCCSD
    from tyxonq.applications.chem.molecule import h2

    ucc = UCCSD(h2)
    energy = ucc.energy(shots=1024, provider="simulator", device="statevector")
    assert isinstance(energy, float) and math.isfinite(energy)

# Source: test_uccsd_device_smoke.py
@pytest.mark.skipif(not _has_pyscf(), reason="PySCF not installed; skipping chem UCCSD device smoke test")
def test_uccsd_energy_device_h2_smoke():
    import tyxonq as tq
    # Use legacy UCCSD explicitly from static path
    from tyxonq.applications.chem.algorithms.vqe.uccsd import UCCSD
    from tyxonq.applications.chem import molecule

    # Build UCCSD with preset H2 molecule (RHF default)
    ucc = UCCSD(molecule.h2)

    # Evaluate energy via device chain API (counts-based) on simulator
    e = ucc.energy(shots=2048, provider="simulator", device="statevector")
    e2, g = ucc.energy_and_grad([0.0, -0.07260814651571323], shots=0)
    assert isinstance(e2, float)
    assert g.shape == (ucc.n_params,)

    e_opt = ucc.kernel(shots=0)
    assert isinstance(e_opt, float)

    # Basic sanity: finite float and within reasonable chemical range
    assert isinstance(e, float)
    assert math.isfinite(e)
    assert -3.0 < e < 0.0
