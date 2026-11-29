"""Merged subsystem tests; test cases and assertions retain their original semantics."""

from __future__ import annotations

import numpy as np
import pytest
from pyscf import gto, qmmm
from tyxonq.applications.chem.interfaces import qc_scanner

# Source: test_qmmm_embedding.py
def _has(mod):
    try:
        __import__(mod)
        return True
    except Exception:
        return False


needs_pyscf = pytest.mark.skipif(not _has("pyscf"), reason="pyscf not installed.")
needs_ase = pytest.mark.skipif(
    not (_has("pyscf") and _has("ase")), reason="pyscf/ase not all installed."
)

BOHR_TO_ANGSTROM = 0.52917721092
HARTREE_TO_EV = 27.211386245988

# 水分子几何（Å）+ 两个 MM 点电荷（±0.5 e，在分子外侧约 3 Å）
H2O = "O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692"
H2O_POS_ANG = np.array([(0.0, 0.0, 0.1173), (0.0, 0.7572, -0.4692), (0.0, -0.7572, -0.4692)])
MM_POS_ANG = np.array([(3.0, 1.0, 0.5), (-3.0, -1.0, 0.0)])
MM_Q = np.array([0.5, -0.5])


def _make_scan(mm_pos_ang=None):
    from tyxonq.applications.chem.interfaces import qc_scanner

    mm = None if mm_pos_ang is None else (np.asarray(mm_pos_ang), MM_Q)
    return qc_scanner(
        H2O, basis="sto-3g", active_space=(4, 4), method="uccsd", mm_charges=mm
    )


@needs_pyscf
def test_set_mm_charges_matches_fresh_build():
    """每步更新 MM 环境后的结果 == 用新环境新鲜构建的结果。"""
    scan = _make_scan(MM_POS_ANG)
    pos_bohr = H2O_POS_ANG / BOHR_TO_ANGSTROM
    e0, de0 = scan(pos_bohr)

    # 把两个点电荷整体平移 0.3 Å
    mm_new = MM_POS_ANG + np.array([0.2, -0.1, 0.3])
    scan.set_mm_charges(mm_new)
    e1, de1 = scan(pos_bohr)

    ref = _make_scan(mm_new)
    e_ref, de_ref = ref(pos_bohr)

    assert e1 != pytest.approx(e0, abs=1e-8)  # 嵌入确实变了（不是静默忽略）
    assert e1 == pytest.approx(e_ref, abs=1e-8)
    # UCCSD 数值求解器跨初始猜测有 ~1e-8 Ha / ~1e-4 Ha·Bohr⁻¹ 级抖动，
    # 属正常量子数值误差；两条链路能量已一致到 1e-8，差异全来自求解器抖动。
    np.testing.assert_allclose(de1, de_ref, rtol=1e-3, atol=1e-5)


@needs_pyscf
def test_mm_gradient_matches_finite_difference():
    """mm_gradient（反作用力梯度）与 MM 坐标中心差分一致。"""
    scan = _make_scan(MM_POS_ANG)
    pos_bohr = H2O_POS_ANG / BOHR_TO_ANGSTROM
    scan(pos_bohr)
    g_mm = scan.mm_gradient()
    assert g_mm.shape == MM_POS_ANG.shape
    assert np.max(np.abs(g_mm)) > 1e-6  # 反作用力非零

    delta = 0.05  # Å：步长足够大使嵌入信号（~5e-5 Ha）远超求解器抖动（~1e-8 Ha）
    g_fd = np.zeros_like(g_mm)
    for i in range(len(MM_Q)):
        for x in range(3):
            mm_p = MM_POS_ANG.copy()
            mm_m = MM_POS_ANG.copy()
            mm_p[i, x] += delta
            mm_m[i, x] -= delta
            scan.set_mm_charges(mm_p)
            e_p, _ = scan(pos_bohr)
            scan.set_mm_charges(mm_m)
            e_m, _ = scan(pos_bohr)
            # dE/dR 中 R 以 Bohr 度量，坐标位移按 Å→Bohr 换算
            g_fd[i, x] = (e_p - e_m) / (2 * delta / BOHR_TO_ANGSTROM)
    # 5% 相对容差：覆盖 UCCSD 求解器抖动（~1% 噪声/信号）与差分截断误差（~0.5%）。
    np.testing.assert_allclose(g_mm, g_fd, rtol=5e-2, atol=1e-4)


@needs_ase
def test_region_partition_forces_assemble_qm_plus_mm():
    """区域划分模式：全原子力 = QM 梯度 ⊕ MM 反作用力，与手搭链路一致。"""
    from ase import Atoms
    from tyxonq.applications.chem.interfaces.ase_calculator import TyxonQCalculator

    # 全体系 = 水（QM，下标 0-2）+ 两个氢形占位原子作 MM 点电荷位点
    mm_sites = MM_POS_ANG
    atoms = Atoms(
        "OHHHH",
        positions=np.vstack([H2O_POS_ANG, mm_sites]),
    )
    atom_charges = np.array([0.0, 0.0, 0.0, MM_Q[0], MM_Q[1]])
    calc = TyxonQCalculator(
        active_space=(4, 4), method="uccsd",
        qm_indices=[0, 1, 2], atom_charges=atom_charges,
    )
    atoms.calc = calc
    e_ev = atoms.get_potential_energy()
    forces = atoms.get_forces()

    # ---- 手搭参考：qc_scanner(水, mm_charges) ----
    ref = _make_scan(mm_sites)
    e_ref, de_qm_ref = ref(H2O_POS_ANG / BOHR_TO_ANGSTROM)
    de_mm_ref = ref.mm_gradient()

    assert e_ev == pytest.approx(e_ref * HARTREE_TO_EV, rel=1e-10)
    # QM 梯度与 MM 反作用力都走同一套上游代码，仅存在求解器抖动级差异。
    np.testing.assert_allclose(
        forces[:3], -np.asarray(de_qm_ref) * HARTREE_TO_EV / BOHR_TO_ANGSTROM,
        rtol=1e-3, atol=1e-5,
    )
    np.testing.assert_allclose(
        forces[3:], -np.asarray(de_mm_ref) * HARTREE_TO_EV / BOHR_TO_ANGSTROM,
        rtol=1e-3, atol=1e-5,
    )
    assert np.max(np.abs(forces[3:])) > 1e-6  # MM 位点受力非零

    # ---- 第二步：MM 位点移动后重算，验证每步更新生效 ----
    atoms.positions[3:] = mm_sites + np.array([0.0, 0.25, -0.15])
    e2 = atoms.get_potential_energy()
    ref2 = _make_scan(mm_sites + np.array([0.0, 0.25, -0.15]))
    e2_ref, _ = ref2(H2O_POS_ANG / BOHR_TO_ANGSTROM)
    assert e2 != pytest.approx(e_ev, abs=1e-8)
    # rel=1e-8 对应 ~1e-8 Ha，与 UCCSD 求解器抖动同量级；第一步已按同样量级验证过。
    assert e2 == pytest.approx(e2_ref * HARTREE_TO_EV, rel=1e-8)


@needs_ase
def test_region_partition_guards():
    """参数守卫：qm_indices 与 mm_charges 互斥；qm_indices 必须配 atom_charges。"""
    from tyxonq.applications.chem.interfaces.ase_calculator import TyxonQCalculator

    with pytest.raises(ValueError, match="do not pass static mm_charges"):
        TyxonQCalculator(
            active_space=(4, 4), method="uccsd",
            qm_indices=[0, 1, 2], atom_charges=[0.0] * 5,
            mm_charges=(MM_POS_ANG, MM_Q),
        )
    with pytest.raises(ValueError, match="requires atom_charges"):
        TyxonQCalculator(active_space=(4, 4), method="uccsd", qm_indices=[0, 1, 2])

# Source: test_qmmm_pbc_embedding.py
try:
    import pyscf  # noqa: F401

    _HAS_PYSCF = True
except Exception:  # pragma: no cover
    _HAS_PYSCF = False

needs_pyscf_pbc = pytest.mark.skipif(not _HAS_PYSCF, reason="pyscf not installed.")



# 与阶段 A / 验证门同款的基准体系：水分子（Å）+ 两个 ±0.5 e 点电荷。





L_20 = np.eye(3) * 20.0   # 验证门基准盒（Å）
L_40 = np.eye(3) * 40.0   # 大盒：周期镜像影响趋于零，用于簇/周期一致性
RCUT_EWALD = 12.0
RCUT_HCORE = 9.0

POS_BOHR = H2O_POS_ANG / BOHR_TO_ANGSTROM


def _make_pbc_scan(mm_pos_ang=MM_POS_ANG, lattice=L_20, rcut_hcore=RCUT_HCORE):
    return qc_scanner(
        H2O,
        basis="sto-3g",
        active_space=(4, 4),
        method="uccsd",
        mm_charges=(np.asarray(mm_pos_ang, dtype=float), MM_Q),
        mm_lattice=lattice,
        rcut_ewald=RCUT_EWALD,
        rcut_hcore=rcut_hcore,
    )


@needs_pyscf_pbc
def test_pbc_matches_cluster_embedding_large_box():
    """RB1：大盒极限下周期嵌入收敛到分子版簇嵌入（能量与 MM 梯度）。"""
    scan_pbc = _make_pbc_scan(lattice=L_40, rcut_hcore=17.0)
    e_pbc, _ = scan_pbc(POS_BOHR)
    g_pbc = scan_pbc.mm_gradient()

    scan_cl = qc_scanner(
        H2O,
        basis="sto-3g",
        active_space=(4, 4),
        method="uccsd",
        mm_charges=(MM_POS_ANG, MM_Q),
    )
    e_cl, _ = scan_cl(POS_BOHR)
    g_cl = scan_cl.mm_gradient()

    # 能量：UCCSD 跨初始猜测抖动 ~1e-8 Ha，容差 5e-8 已远大于抖动。
    assert e_pbc == pytest.approx(e_cl, abs=5e-8)
    # MM 梯度：抖动 ~1e-4 Ha/Bohr 量级，15% 相对 + 绝对兜底。
    np.testing.assert_allclose(g_pbc, g_cl, rtol=0.15, atol=5e-5)


@needs_pyscf_pbc
def test_pbc_set_mm_charges_matches_fresh_build():
    """RB7：pbc 重入（重置 5 个缓存 + 重跑平均场）后 == 新鲜构建。"""
    scan = _make_pbc_scan()
    e0, _ = scan(POS_BOHR)
    mm_new = MM_POS_ANG + np.array([0.2, -0.1, 0.3])
    scan.set_mm_charges(mm_new)  # 电荷沿用初始值
    e1, _ = scan(POS_BOHR)

    ref = _make_pbc_scan(mm_pos_ang=mm_new)
    e_ref, _ = ref(POS_BOHR)

    assert e1 != pytest.approx(e0, abs=1e-8)  # 嵌入确实变了（不是静默忽略）
    assert e1 == pytest.approx(e_ref, abs=5e-8)


def test_pbc_guards():
    """RB2/RB3/RB4/RB10：参数守卫报带源码位置的 ValueError。"""
    kw = dict(basis="sto-3g", active_space=(4, 4), method="uccsd")

    with pytest.raises(ValueError, match="requires mm_charges"):
        qc_scanner(H2O, mm_lattice=L_20, rcut_ewald=12.0, rcut_hcore=9.0, **kw)

    with pytest.raises(ValueError, match="rcut_ewald and rcut_hcore"):
        qc_scanner(
            H2O, mm_charges=(MM_POS_ANG, MM_Q), mm_lattice=L_20, **kw
        )

    with pytest.raises(ValueError, match="must be diagonal"):
        offdiag = L_20.copy()
        offdiag[0, 1] = 1.0
        qc_scanner(
            H2O, mm_charges=(MM_POS_ANG, MM_Q), mm_lattice=offdiag,
            rcut_ewald=12.0, rcut_hcore=9.0, **kw,
        )

    with pytest.raises(ValueError, match="rcut_ewald=25.0 must be < min box edge"):
        qc_scanner(
            H2O, mm_charges=(MM_POS_ANG, MM_Q), mm_lattice=L_20,
            rcut_ewald=25.0, rcut_hcore=9.0, **kw,
        )

    with pytest.raises(ValueError, match="rcut_hcore=12.0 must be < half"):
        qc_scanner(
            H2O, mm_charges=(MM_POS_ANG, MM_Q), mm_lattice=L_20,
            rcut_ewald=12.0, rcut_hcore=12.0, **kw,
        )


@needs_pyscf_pbc
def test_pbc_rcut_hcore_too_small_for_qm_region():
    """RB3/RB10：rcut_hcore 小于 QM 区半径时构建期报错（get_hcore L183）。"""
    scan = _make_pbc_scan(rcut_hcore=0.5)  # 水分子半径约 1.06 Å
    with pytest.raises(ValueError, match="must exceed the QM region"):
        scan(POS_BOHR)


@needs_pyscf_pbc
def test_pbc_mm_gradient_finite_difference():
    """RB5：mm_gradient（含 Ewald 项）与总能量的中心差分一致（含已知近似）。

    有限差分路径做完整重优化（含轨道响应），解析路径缺轨道响应项
    （基准偏置 ~4.3e-5 Ha/Bohr），故容差 = 绝对 2e-4 + 相对 5%。
    """
    scan = _make_pbc_scan()
    scan(POS_BOHR)
    g_analytic = scan.mm_gradient()
    assert g_analytic.shape == MM_POS_ANG.shape

    h_ang = 0.1  # 嵌入信号 ~2.5e-4 Ha，远高于 UCCSD 抖动
    fd = np.zeros_like(MM_POS_ANG)
    for i in range(len(MM_POS_ANG)):
        for x in range(3):
            mp = MM_POS_ANG.copy()
            mm = MM_POS_ANG.copy()
            mp[i, x] += h_ang
            mm[i, x] -= h_ang
            e_p = _make_pbc_scan(mm_pos_ang=mp)(POS_BOHR)[0]
            e_m = _make_pbc_scan(mm_pos_ang=mm)(POS_BOHR)[0]
            # Å 位移换算成 Bohr 后才是 Hartree/Bohr。
            fd[i, x] = (e_p - e_m) / (2 * h_ang / BOHR_TO_ANGSTROM)

    np.testing.assert_allclose(g_analytic, fd, rtol=5e-2, atol=2e-4)
