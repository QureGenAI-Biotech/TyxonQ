"""Merged subsystem tests; test cases and assertions retain their original semantics."""

from __future__ import annotations

import numpy as np
import pytest
import shutil
import socket
import struct
import subprocess
import multiprocessing
import time

# Source: test_ase_calculator.py
def _has_pyscf():
    try:
        import pyscf  # noqa: F401
        return True
    except Exception:
        return False


def _has_ase():
    try:
        import ase  # noqa: F401
        return True
    except Exception:
        return False


needs_pyscf = pytest.mark.skipif(not _has_pyscf(), reason="PySCF not installed; skipping.")
needs_ase = pytest.mark.skipif(not _has_ase(), reason="ASE not installed; skipping.")

# 与附录 B / ase_calculator.py 中同一组常数（测试侧独立书写以防互相抄袭）。
BOHR_TO_ANGSTROM = 0.52917721092
HARTREE_TO_EV = 27.211386245988

ASE_H2O_POS_ANG = [(0.0, 0.0, 0.1173), (0.0, 0.7572, -0.4692), (0.0, -0.7572, -0.4692)]


def _make_atoms():
    from ase import Atoms
    return Atoms("OHH", positions=ASE_H2O_POS_ANG)


def _make_calc():
    from tyxonq.applications.chem.interfaces.ase_calculator import TyxonQCalculator
    return TyxonQCalculator(basis="sto-3g", active_space=(4, 4), method="uccsd")


@needs_pyscf
@needs_ase
def test_units_and_force_sign_match_scanner():
    """单位换算与力符号：ASE 结果 == scanner 原始值按附录 B 换算（rtol=1e-10），力取负。"""
    from tyxonq.applications.chem.interfaces import qc_scanner

    atoms = _make_atoms()
    calc = _make_calc()
    atoms.calc = calc

    e_ev = atoms.get_potential_energy()
    forces = atoms.get_forces()

    # 同一几何直接走 scanner（Å → Bohr）；构造几何带显式坐标避免被解析成 Z-matrix，
    # 首次调用会用下面的 Bohr 坐标覆盖。
    scan = qc_scanner(
        "O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692",
        basis="sto-3g", active_space=(4, 4), method="uccsd",
    )
    e_ha, de_ha_bohr = scan(np.array(ASE_H2O_POS_ANG) / BOHR_TO_ANGSTROM)

    assert np.isclose(e_ev, e_ha * HARTREE_TO_EV, rtol=1e-10, atol=0.0)
    expected_forces = -np.asarray(de_ha_bohr) * HARTREE_TO_EV / BOHR_TO_ANGSTROM
    assert np.allclose(forces, expected_forces, rtol=1e-10, atol=0.0)
    # free_energy 与 energy 同值（0 K）
    assert atoms.get_potential_energy(force_consistent=True) == pytest.approx(e_ev, abs=0.0)


@needs_pyscf
@needs_ase
def test_implemented_properties_no_stress():
    calc = _make_calc()
    assert set(calc.implemented_properties) == {"energy", "free_energy", "forces"}


@needs_pyscf
@needs_ase
def test_forces_point_downhill():
    """力指向能量下降方向：沿力方向微移，能量应降低。"""
    atoms = _make_atoms()
    atoms.calc = _make_calc()

    e0 = atoms.get_potential_energy()
    f0 = atoms.get_forces()
    assert np.abs(f0).max() > 1e-6  # 非平衡几何，力不为为零

    step = 1e-3 * f0 / np.abs(f0).max()  # 沿力方向小幅移动（Å）
    atoms.positions = atoms.positions + step
    e1 = atoms.get_potential_energy()
    assert e1 < e0


@needs_pyscf
@needs_ase
def test_one_step_bfgs_lowers_energy():
    """1 步 BFGS 优化能量下降。"""
    from ase.optimize import BFGS

    atoms = _make_atoms()
    # 轻微扰动，避免恰在驻点上
    rng = np.random.default_rng(7)
    atoms.positions = atoms.positions + rng.normal(scale=0.02, size=atoms.positions.shape)
    atoms.calc = _make_calc()

    e_before = atoms.get_potential_energy()
    opt = BFGS(atoms, logfile=None)
    opt.run(fmax=1e-3, steps=1)
    e_after = atoms.get_potential_energy()
    assert e_after < e_before

# Source: test_ipi_driver.py
def _has(mod):
    try:
        __import__(mod)
        return True
    except Exception:
        return False


needs_all = pytest.mark.skipif(
    not (_has("pyscf") and _has("ase") and _has("ipi")),
    reason="pyscf/ase/ipi not all installed; skipping i-PI driver test.",
)

HDRLEN = 12


# 水分子几何（Å），与 test_ase_calculator 同一参考几何
IPI_H2O_POS_ANG = np.array([(0.0, 0.0, 0.1173), (0.0, 0.7572, -0.4692), (0.0, -0.7572, -0.4692)])

XYZ = """3
water template for TyxonQDriver
O  0.000000  0.000000  0.117300
H  0.000000  0.757200 -0.469200
H  0.000000 -0.757200 -0.469200
"""


def _msg(s):
    return s.upper().ljust(HDRLEN).encode()


def _recv_exact(sock, n):
    buf = b""
    while len(buf) < n:
        part = sock.recv(n - len(buf))
        if not part:
            raise RuntimeError("socket disconnected")
        buf += part
    return buf


def _recv_header(sock):
    return _recv_exact(sock, HDRLEN).decode().strip()


@needs_all
def test_driver_socket_roundtrip_matches_scanner(tmp_path):
    """server 发 POSDATA/GETFORCE，driver 回包与裸 scanner 一致。"""
    from tyxonq.applications.chem.interfaces import qc_scanner
    import tyxonq.applications.chem.interfaces.ipi_driver as ipi_mod

    driver_bin = shutil.which("i-pi-driver-py")
    if driver_bin is None:
        pytest.skip("i-pi-driver-py not on PATH")

    xyz = tmp_path / "water.xyz"
    xyz.write_text(XYZ)

    # ---- server 端 socket ----
    # 注意必须绑 127.0.0.1 而不是 "localhost"：driver 用 AF_INET（IPv4），
    # 而 macOS 上 "localhost" 可能解析到 ::1，双栈不一致会连不上。
    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind(("127.0.0.1", 0))
    port = server.getsockname()[1]
    server.listen(1)
    server.settimeout(120)

    proc = subprocess.Popen(
        [
            driver_bin, "-p", str(port),
            "-m", "custom", "-P", ipi_mod.__file__,
            "-o", f"{xyz},basis=sto-3g,active_space=4 4,method=uccsd",
        ],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
    )
    try:
        conn, _ = server.accept()
        conn.settimeout(120)

        # STATUS → NEEDINIT；INIT（先 12 字节头部，再 rid/len/串）；STATUS → READY
        conn.sendall(_msg("STATUS"))
        assert _recv_header(conn) == "NEEDINIT"
        init = b"tyxonq-test"
        conn.sendall(_msg("INIT"))
        conn.sendall(struct.pack("ii", 0, len(init)) + init)
        conn.sendall(_msg("STATUS"))
        assert _recv_header(conn) == "READY"

        # POSDATA（原子单位 Bohr）
        pos_bohr = IPI_H2O_POS_ANG / BOHR_TO_ANGSTROM
        nat = len(pos_bohr)
        cell = np.eye(3) * 20.0  # 任意大盒子；分子体系无 pbc，calculator 忽略
        conn.sendall(_msg("POSDATA"))
        conn.sendall(cell.astype(np.float64).tobytes())
        conn.sendall(np.linalg.inv(cell).astype(np.float64).tobytes())
        conn.sendall(struct.pack("i", nat))
        conn.sendall(pos_bohr.astype(np.float64).tobytes())

        # GETFORCE → FORCEREADY + (pot, nat, force, vir, extras)
        conn.sendall(_msg("GETFORCE"))
        assert _recv_header(conn) == "FORCEREADY"
        pot = struct.unpack("d", _recv_exact(conn, 8))[0]
        (n2,) = struct.unpack("i", _recv_exact(conn, 4))
        assert n2 == nat
        force = np.frombuffer(_recv_exact(conn, 8 * nat * 3), np.float64).reshape(nat, 3)
        _recv_exact(conn, 8 * 9)  # virial：has_stress=False，应为零，不深究
        (elen,) = struct.unpack("i", _recv_exact(conn, 4))
        _recv_exact(conn, elen)

        conn.sendall(_msg("EXIT"))
        out, _ = proc.communicate(timeout=60)
        server.close()
    except BaseException:
        # 失败时先 dump driver 子进程输出，方便定位协议/崩溃问题
        if proc.poll() is None:
            proc.kill()
        out, _ = proc.communicate()
        server.close()
        print("---- driver output ----\n" + out.decode(errors="replace"))
        raise

    # ---- 与裸 scanner 对比 ----
    scan = qc_scanner(
        "O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692",
        basis="sto-3g", active_space=(4, 4), method="uccsd",
    )
    e_ha, de_ha = scan(pos_bohr)

    # 容差说明：i-PI 在 post_process 里把 ASE 的 eV/(eV·Å⁻¹) 换算回原子单位，
    # 其 ipi.utils.units 常数只有约 8 位有效数字（如 eV→Hartree 为 0.036749326，
    # 精确值 0.03674932217…）。回转引入 ~1e-7 相对误差，对 -2040 eV 的水分子
    # 约 7.5e-6 Hartree。spy 实验证实计算器内部能量正确（-74.9704540926），
    # 偏差全部来自上游单位常数，故按 1e-5 Hartree 绝对容差断言。
    assert pot == pytest.approx(e_ha, abs=1e-5)
    # i-PI 内部力的单位是 Hartree/Bohr，方向为 -dE/dR
    np.testing.assert_allclose(force, -np.asarray(de_ha), rtol=1e-5, atol=1e-7)
    assert proc.returncode == 0

# Source: test_mdi_engine.py
def _has_mdi():
    try:
        import mdi  # noqa: F401
        return True
    except Exception:
        return False



needs_mdi = pytest.mark.skipif(not _has_mdi(), reason="pymdi not installed; skipping.")



# 水几何（Å → Bohr）
H2O_ANG = np.array([(0.0, 0.0, 0.1173), (0.0, 0.7572, -0.4692), (0.0, -0.7572, -0.4692)])
H2O_BOHR = H2O_ANG / BOHR_TO_ANGSTROM
MM_SHIFT_ANG = np.array([2.9, 0.8, 0.3])
# 全体系（两水）坐标，Bohr：>COORDS 协议传全体系，引擎内部自取 QM 子集
DIMER_BOHR = np.vstack([H2O_BOHR, (H2O_ANG + MM_SHIFT_ANG) / BOHR_TO_ANGSTROM])
TIP3P_MM_CHARGES = [-0.834, 0.417, 0.417]


def _engine_proc(port, symbols, qm_indices):
    """子进程：起 TyxonQMdiEngine。异常打印后退出（父进程以超时/断言捕获）。"""
    import traceback

    try:
        from tyxonq.applications.chem.interfaces.mdi_engine import TyxonQMdiEngine

        engine = TyxonQMdiEngine(symbols, qm_indices, active_space=(4, 4),
                                 method="uccsd")
        engine.run(hostname="localhost", port=port)
    except Exception:
        traceback.print_exc()


def _spawn_engine(port, symbols, qm_indices):
    p = multiprocessing.Process(target=_engine_proc, args=(port, symbols, qm_indices))
    p.start()
    time.sleep(1.0)  # engine 先 listen
    return p


def _driver(port):
    import mdi

    mdi.MDI_Init(f"-role DRIVER -name MM -method TCP -port {port} -hostname localhost", None)
    return mdi, mdi.MDI_Accept_Communicator()


def _send_cmd(mdi, comm, cmd):
    mdi.MDI_Send_Command(cmd, comm)


@needs_pyscf
@needs_mdi
def test_mdi_loopback_bare_matches_scanner():
    """无嵌入：命令回环 + (E, F) 与裸 scanner 一致（原子单位）；元数据命令正确。"""
    from tyxonq.applications.chem.interfaces import qc_scanner

    port = 38177
    proc = _spawn_engine(port, ["O", "H", "H"], [0, 1, 2])
    try:
        mdi, comm = _driver(port)

        _send_cmd(mdi, comm, "<NATOMS")
        assert int(np.asarray(mdi.MDI_Recv(1, mdi.MDI_INT, comm)).flat[0]) == 3
        _send_cmd(mdi, comm, "<DIMENSIONS")
        assert int(np.asarray(mdi.MDI_Recv(1, mdi.MDI_INT, comm)).flat[0]) == 3
        _send_cmd(mdi, comm, "<ELEMENTS")
        assert list(mdi.MDI_Recv(3, mdi.MDI_INT, comm)) == [8, 1, 1]
        _send_cmd(mdi, comm, "<MASSES")
        masses = mdi.MDI_Recv(3, mdi.MDI_DOUBLE, comm)
        assert masses[0] == pytest.approx(15.999, abs=0.01) and masses[1] > 0.9
        _send_cmd(mdi, comm, "<TOTCHARGE")
        assert mdi.MDI_Recv(1, mdi.MDI_DOUBLE, comm) == pytest.approx(0.0)
        _send_cmd(mdi, comm, "<ELEC_MULT")
        assert int(np.asarray(mdi.MDI_Recv(1, mdi.MDI_INT, comm)).flat[0]) == 1

        _send_cmd(mdi, comm, ">COORDS")
        mdi.MDI_Send(H2O_BOHR.reshape(-1).tolist(), 9, mdi.MDI_DOUBLE, comm)
        _send_cmd(mdi, comm, "<ENERGY")
        e_mdi = mdi.MDI_Recv(1, mdi.MDI_DOUBLE, comm)
        _send_cmd(mdi, comm, "<FORCES")
        f_mdi = np.asarray(mdi.MDI_Recv(9, mdi.MDI_DOUBLE, comm)).reshape(3, 3)
        _send_cmd(mdi, comm, "EXIT")

        scan = qc_scanner([("O", tuple(H2O_ANG[0])), ("H", tuple(H2O_ANG[1])),
                           ("H", tuple(H2O_ANG[2]))],
                          basis="sto-3g", active_space=(4, 4), method="uccsd")
        e_ref, de_ref = scan(H2O_BOHR)
        assert e_mdi == pytest.approx(float(e_ref), rel=1e-6)
        np.testing.assert_allclose(f_mdi, -np.asarray(de_ref), rtol=1e-4, atol=1e-6)
    finally:
        proc.join(timeout=60)
        if proc.is_alive():
            proc.terminate()
            pytest.fail("MDI engine did not exit cleanly.")


@needs_pyscf
@needs_mdi
def test_mdi_lattice_embedding_matches_scanner():
    """静电嵌入：>NLATTICE/>CLATTICE/>LATTICE 后 E/F 与带 mm_charges 的 scanner 一致。"""
    port = 38178
    proc = _spawn_engine(port, ["O", "H", "H", "O", "H", "H"], [0, 1, 2])
    try:
        mdi, comm = _driver(port)
        mm_pos_bohr = (H2O_ANG + MM_SHIFT_ANG) / BOHR_TO_ANGSTROM

        _send_cmd(mdi, comm, ">NLATTICE")
        mdi.MDI_Send(3, 1, mdi.MDI_INT, comm)
        _send_cmd(mdi, comm, ">CLATTICE")
        mdi.MDI_Send(TIP3P_MM_CHARGES, 3, mdi.MDI_DOUBLE, comm)
        _send_cmd(mdi, comm, ">LATTICE")
        mdi.MDI_Send(mm_pos_bohr.reshape(-1).tolist(), 9, mdi.MDI_DOUBLE, comm)

        _send_cmd(mdi, comm, ">COORDS")
        mdi.MDI_Send(DIMER_BOHR.reshape(-1).tolist(), 18, mdi.MDI_DOUBLE, comm)
        _send_cmd(mdi, comm, "<ENERGY")
        e_mdi = mdi.MDI_Recv(1, mdi.MDI_DOUBLE, comm)
        _send_cmd(mdi, comm, "<FORCES")
        f_mdi = np.asarray(mdi.MDI_Recv(18, mdi.MDI_DOUBLE, comm)).reshape(6, 3)
        _send_cmd(mdi, comm, "EXIT")

        from tyxonq.applications.chem.interfaces import qc_scanner

        scan = qc_scanner([("O", tuple(H2O_ANG[0])), ("H", tuple(H2O_ANG[1])),
                           ("H", tuple(H2O_ANG[2]))],
                          basis="sto-3g", active_space=(4, 4), method="uccsd",
                          unit="Bohr",
                          mm_charges=(mm_pos_bohr, np.array(TIP3P_MM_CHARGES)))
        e_ref, de_ref = scan(H2O_BOHR)
        de_mm_ref = scan.mm_gradient()

        # 嵌入位移：与裸算差 ~3e-3 Ha（§4.1 同类量级，证明电荷进了哈密顿量）
        scan_bare = qc_scanner([("O", tuple(H2O_ANG[0])), ("H", tuple(H2O_ANG[1])),
                                ("H", tuple(H2O_ANG[2]))],
                               basis="sto-3g", active_space=(4, 4), method="uccsd",
                               unit="Bohr")
        e_bare, _ = scan_bare(H2O_BOHR)
        assert abs(e_mdi - float(e_bare)) > 1e-4

        assert e_mdi == pytest.approx(float(e_ref), rel=1e-6)
        np.testing.assert_allclose(f_mdi[:3], -np.asarray(de_ref), rtol=1e-4, atol=1e-6)
        np.testing.assert_allclose(f_mdi[3:], -np.asarray(de_mm_ref), rtol=1e-4, atol=1e-6)
    finally:
        proc.join(timeout=60)
        if proc.is_alive():
            proc.terminate()
            pytest.fail("MDI engine did not exit cleanly.")


@needs_pyscf
@needs_mdi
def test_mdi_lattice_after_bare_first_frame():
    """先裸 >COORDS 后推 >LATTICE（E9 教程时序）：首次嵌入仍生效（重建路径）。"""
    port = 38180
    proc = _spawn_engine(port, ["O", "H", "H", "O", "H", "H"], [0, 1, 2])
    try:
        mdi, comm = _driver(port)
        mm_pos_bohr = (H2O_ANG + MM_SHIFT_ANG) / BOHR_TO_ANGSTROM

        # 首帧无 lattice：裸算一次（引擎已裸建 scanner）
        _send_cmd(mdi, comm, ">COORDS")
        mdi.MDI_Send(DIMER_BOHR.reshape(-1).tolist(), 18, mdi.MDI_DOUBLE, comm)
        _send_cmd(mdi, comm, "<ENERGY")
        e_bare = mdi.MDI_Recv(1, mdi.MDI_DOUBLE, comm)

        # 随后推入晶格：裸建后首次带电荷必须生效（重建而非丢弃新对象）
        _send_cmd(mdi, comm, ">NLATTICE")
        mdi.MDI_Send(3, 1, mdi.MDI_INT, comm)
        _send_cmd(mdi, comm, ">CLATTICE")
        mdi.MDI_Send(TIP3P_MM_CHARGES, 3, mdi.MDI_DOUBLE, comm)
        _send_cmd(mdi, comm, ">LATTICE")
        mdi.MDI_Send(mm_pos_bohr.reshape(-1).tolist(), 9, mdi.MDI_DOUBLE, comm)

        _send_cmd(mdi, comm, ">COORDS")
        mdi.MDI_Send(DIMER_BOHR.reshape(-1).tolist(), 18, mdi.MDI_DOUBLE, comm)
        _send_cmd(mdi, comm, "<ENERGY")
        e_mdi = mdi.MDI_Recv(1, mdi.MDI_DOUBLE, comm)
        _send_cmd(mdi, comm, "<FORCES")
        f_mdi = np.asarray(mdi.MDI_Recv(18, mdi.MDI_DOUBLE, comm)).reshape(6, 3)
        _send_cmd(mdi, comm, "EXIT")

        from tyxonq.applications.chem.interfaces import qc_scanner

        scan = qc_scanner([("O", tuple(H2O_ANG[0])), ("H", tuple(H2O_ANG[1])),
                           ("H", tuple(H2O_ANG[2]))],
                          basis="sto-3g", active_space=(4, 4), method="uccsd",
                          unit="Bohr",
                          mm_charges=(mm_pos_bohr, np.array(TIP3P_MM_CHARGES)))
        e_ref, de_ref = scan(H2O_BOHR)
        de_mm_ref = scan.mm_gradient()

        assert abs(e_mdi - e_bare) > 1e-4, "裸建后首次嵌入未生效"
        assert e_mdi == pytest.approx(float(e_ref), rel=1e-6)
        np.testing.assert_allclose(f_mdi[:3], -np.asarray(de_ref), rtol=1e-4, atol=1e-6)
        np.testing.assert_allclose(f_mdi[3:], -np.asarray(de_mm_ref), rtol=1e-4, atol=1e-6)
    finally:
        proc.join(timeout=60)
        if proc.is_alive():
            proc.terminate()
            pytest.fail("MDI engine did not exit cleanly.")


@needs_pyscf
@needs_mdi
def test_mdi_lattice_per_step_update():
    """每步更新：二次推 >LATTICE（MM 水位移 0.1 Å）后能量跟随新环境（重入路径）。"""
    port = 38179
    proc = _spawn_engine(port, ["O", "H", "H", "O", "H", "H"], [0, 1, 2])
    try:
        mdi, comm = _driver(port)
        mm0 = (H2O_ANG + MM_SHIFT_ANG) / BOHR_TO_ANGSTROM
        mm1 = mm0 + np.array([0.1, 0.0, 0.0]) / BOHR_TO_ANGSTROM

        energies = []
        for mm_pos in (mm0, mm1):
            _send_cmd(mdi, comm, ">NLATTICE")
            mdi.MDI_Send(3, 1, mdi.MDI_INT, comm)
            _send_cmd(mdi, comm, ">CLATTICE")
            mdi.MDI_Send(TIP3P_MM_CHARGES, 3, mdi.MDI_DOUBLE, comm)
            _send_cmd(mdi, comm, ">LATTICE")
            mdi.MDI_Send(mm_pos.reshape(-1).tolist(), 9, mdi.MDI_DOUBLE, comm)
            _send_cmd(mdi, comm, ">COORDS")
            mdi.MDI_Send(DIMER_BOHR.reshape(-1).tolist(), 18, mdi.MDI_DOUBLE, comm)
            _send_cmd(mdi, comm, "<ENERGY")
            energies.append(mdi.MDI_Recv(1, mdi.MDI_DOUBLE, comm))
        _send_cmd(mdi, comm, "EXIT")

        from tyxonq.applications.chem.interfaces import qc_scanner

        refs = []
        for mm_pos in (mm0, mm1):
            scan = qc_scanner([("O", tuple(H2O_ANG[0])), ("H", tuple(H2O_ANG[1])),
                               ("H", tuple(H2O_ANG[2]))],
                              basis="sto-3g", active_space=(4, 4), method="uccsd",
                              unit="Bohr",
                              mm_charges=(mm_pos, np.array(TIP3P_MM_CHARGES)))
            e, _ = scan(H2O_BOHR)
            refs.append(float(e))

        assert energies[0] != pytest.approx(energies[1], abs=1e-7)  # 更新确实生效
        assert energies[0] == pytest.approx(refs[0], rel=1e-6)
        assert energies[1] == pytest.approx(refs[1], rel=1e-6)
    finally:
        proc.join(timeout=60)
        if proc.is_alive():
            proc.terminate()
            pytest.fail("MDI engine did not exit cleanly.")

# Source: test_openmm_potential.py
def _has_openmm():
    try:
        import openmm  # noqa: F401
        from openmmml import MLPotential  # noqa: F401
        return True
    except Exception:
        return False




needs_openmm = pytest.mark.skipif(not _has_openmm(), reason="OpenMM/OpenMM-ML not installed; skipping.")

# 换算常数（测试侧独立书写，与 ase_calculator / 附录 B 一致）


HARTREE_TO_KJMOL = HARTREE_TO_EV * 96.4853321233100184   # eV → kJ/mol
EV_A_TO_KJMOL_NM = 96.4853321233100184 * 10.0            # eV/Å → kJ/mol/nm
BOHR_TO_NM = BOHR_TO_ANGSTROM * 0.1

# 与用例 7 相同的水几何（Å）
OPENMM_H2O_POS_ANG = np.array([(0.0, 0.0, 0.1173), (0.0, 0.7572, -0.4692), (0.0, -0.7572, -0.4692)])
# MM 水相对平移（与 E8 系列教程同一几何约定，用于混合体系）
MM_SHIFT = np.array([2.9, 0.8, 0.3])


def _water_topology(positions_ang):
    """逐水一个 chain、residue 名 'HOH'、原子名 O/H1/H2（tip3p.xml 模板约定）。"""
    from openmm.app import Element, Topology

    top = Topology()
    elem_o, elem_h = Element.getBySymbol("O"), Element.getBySymbol("H")
    n_water = len(positions_ang) // 3
    for w in range(n_water):
        chain = top.addChain()
        res = top.addResidue("HOH", chain)
        o = top.addAtom("O", elem_o, res)
        h1 = top.addAtom("H1", elem_h, res)
        h2 = top.addAtom("H2", elem_h, res)
        top.addBond(o, h1)
        top.addBond(o, h2)
    return top


def _context(system, positions_ang):
    import openmm
    import openmm.unit as unit

    integ = openmm.VerletIntegrator(0.001 * unit.femtoseconds)
    ctx = openmm.Context(system, integ)
    ctx.setPositions(positions_ang * 0.1 * unit.nanometers)  # Å → nm
    return ctx


def _scanner_reference(positions_ang):
    """同一几何直接走 qc_scanner：返回 (E Ha, dE/dR Ha/Bohr)。"""
    from tyxonq.applications.chem.interfaces import qc_scanner

    spec = [(sym, tuple(map(float, p))) for sym, p in
            zip(["O", "H", "H"], positions_ang)]
    scan = qc_scanner(spec, basis="sto-3g", active_space=(4, 4), method="uccsd")
    return scan(positions_ang / BOHR_TO_ANGSTROM)


@needs_pyscf
@needs_ase
@needs_openmm
def test_pure_qm_system_matches_scanner():
    """纯 QM System：Context 的 (E, F) 与 scanner 按 kJ/mol/nm 换算一致。"""
    import openmm
    from tyxonq.applications.chem.interfaces.openmm_potential import create_tyxonq_system

    top = _water_topology(OPENMM_H2O_POS_ANG)
    system = create_tyxonq_system(top, basis="sto-3g", active_space=(4, 4), method="uccsd")
    ctx = _context(system, OPENMM_H2O_POS_ANG)
    state = ctx.getState(getEnergy=True, getForces=True)

    e_kj = state.getPotentialEnergy().value_in_unit(openmm.unit.kilojoule_per_mole)
    f_kj_nm = np.asarray(state.getForces().value_in_unit(
        openmm.unit.kilojoule_per_mole / openmm.unit.nanometer))

    e_ha, de_ha_bohr = _scanner_reference(OPENMM_H2O_POS_ANG)
    # UCCSD 跨调用抖动 ~1e-8 Ha；换算链 PythonForce→ASE→scanner 不引入额外近似
    assert e_kj == pytest.approx(e_ha * HARTREE_TO_KJMOL, rel=1e-7)
    expected_f = -np.asarray(de_ha_bohr) * HARTREE_TO_KJMOL / BOHR_TO_NM  # F = -dE/dR
    np.testing.assert_allclose(f_kj_nm, expected_f, rtol=1e-6, atol=1e-3)


@needs_pyscf
@needs_ase
@needs_openmm
def test_info_charge_mapping():
    """``info={'charge': 0}`` 与显式 ``charge=0`` 等价（映射经 setdefault）。"""
    from tyxonq.applications.chem.interfaces.openmm_potential import create_tyxonq_system

    top = _water_topology(OPENMM_H2O_POS_ANG)
    sys_a = create_tyxonq_system(top, info={"charge": 0}, basis="sto-3g",
                                 active_space=(4, 4), method="uccsd")
    sys_b = create_tyxonq_system(top, charge=0, basis="sto-3g",
                                 active_space=(4, 4), method="uccsd")

    import openmm
    e_a = _context(sys_a, OPENMM_H2O_POS_ANG).getState(getEnergy=True) \
        .getPotentialEnergy().value_in_unit(openmm.unit.kilojoule_per_mole)
    e_b = _context(sys_b, OPENMM_H2O_POS_ANG).getState(getEnergy=True) \
        .getPotentialEnergy().value_in_unit(openmm.unit.kilojoule_per_mole)
    assert e_a == pytest.approx(e_b, rel=1e-7)


@needs_pyscf
@needs_ase
@needs_openmm
def test_mixed_system_builds_with_lambda_interpolate():
    """混合体系（interpolate=True）：含 lambda_interpolate；λ=0/1 能量有限可算。"""
    import openmm
    import openmm.app as app
    from tyxonq.applications.chem.interfaces.openmm_potential import create_mixed_system

    positions = np.vstack([OPENMM_H2O_POS_ANG, OPENMM_H2O_POS_ANG + MM_SHIFT])
    top = _water_topology(positions)
    mm_system = app.ForceField("tip3p.xml").createSystem(
        top, nonbondedMethod=app.NoCutoff)

    system = create_mixed_system(
        top, mm_system, qm_atoms=[0, 1, 2], interpolate=True,
        basis="sto-3g", active_space=(4, 4), method="uccsd")

    cvs = [f for f in system.getForces() if isinstance(f, openmm.CustomCVForce)]
    assert len(cvs) == 1
    cv = cvs[0]
    params = [cv.getGlobalParameterName(i) for i in range(cv.getNumGlobalParameters())]
    assert "lambda_interpolate" in params

    ctx = _context(system, positions)
    energies = {}
    for lam in (0.0, 1.0):
        ctx.setParameter("lambda_interpolate", lam)
        e = ctx.getState(getEnergy=True).getPotentialEnergy() \
            .value_in_unit(openmm.unit.kilojoule_per_mole)
        assert np.isfinite(e)
        energies[lam] = e
    # λ=0 是纯经典（全 tip3p），λ=1 把 QM 水内部换成 TyxonQ：两端能量应不同
    assert energies[0.0] != pytest.approx(energies[1.0], abs=1e-9)


@needs_pyscf
@needs_ase
@needs_openmm
def test_mixed_system_removes_qm_internal_mm_terms():
    """混合体系（interpolate=False）：QM 子集内部经典项被移除、QM-MM 保留。

    判据：原 ``mm_system`` 里 QM 水的键/角项（HarmonicBond/Angle）在混合
    体系里全部消失（改由 TyxonQ 势能面负责），而 MM 水自身的与跨区项保留。
    """
    import openmm
    import openmm.app as app
    from tyxonq.applications.chem.interfaces.openmm_potential import create_mixed_system

    positions = np.vstack([OPENMM_H2O_POS_ANG, OPENMM_H2O_POS_ANG + MM_SHIFT])
    top = _water_topology(positions)
    # rigidWater=False：缺省 True 会把水的键/角换成约束，就看不到键合项移除了
    mm_system = app.ForceField("tip3p.xml").createSystem(
        top, nonbondedMethod=app.NoCutoff, rigidWater=False)

    def _bonded_terms(system):
        qm = {0, 1, 2}
        n_bond_in_qm = n_angle_in_qm = 0
        n_bond_total = 0
        for f in system.getForces():
            if isinstance(f, openmm.HarmonicBondForce):
                n_bond_total = f.getNumBonds()
                for i in range(f.getNumBonds()):
                    p1, p2, *_ = f.getBondParameters(i)
                    if p1 in qm and p2 in qm:
                        n_bond_in_qm += 1
            elif isinstance(f, openmm.HarmonicAngleForce):
                for i in range(f.getNumAngles()):
                    p1, p2, p3, *_ = f.getAngleParameters(i)
                    if {p1, p2, p3} <= qm:
                        n_angle_in_qm += 1
        return n_bond_in_qm, n_angle_in_qm, n_bond_total

    b0, a0, total0 = _bonded_terms(mm_system)
    assert b0 == 2 and a0 == 1  # 原体系：QM 水有 2 键 1 角（sanity）

    system = create_mixed_system(
        top, mm_system, qm_atoms=[0, 1, 2], interpolate=False,
        basis="sto-3g", active_space=(4, 4), method="uccsd")
    b1, a1, total1 = _bonded_terms(system)
    assert (b1, a1) == (0, 0)        # QM 内部键/角全部移除
    assert total1 == total0 - 2      # 只剩 MM 水的 2 个键


# ---- 静电嵌入（create_qmmm_ee_system，簇嵌入）----
# 两水二聚体：chain 0 = QM 水，chain 1 = MM 水（tip3p 电荷）。
TIP3P_CHARGES = [-0.834, 0.417, 0.417, -0.834, 0.417, 0.417]
KC_KJ_NM = 138.935456  # OpenMM 库仑常数，kJ·nm/(mol·e²)


def _ee_setup():
    """两水二聚体的 topology / 经典 System / 坐标（rigidWater=False 保留键合项）。"""
    import openmm.app as app

    positions = np.vstack([OPENMM_H2O_POS_ANG, OPENMM_H2O_POS_ANG + MM_SHIFT])
    top = _water_topology(positions)
    mm_system = app.ForceField("tip3p.xml").createSystem(
        top, nonbondedMethod=app.NoCutoff, rigidWater=False)
    return top, mm_system, positions


def _nonbonded_of(system):
    import openmm

    for f in system.getForces():
        if isinstance(f, openmm.NonbondedForce):
            return f
    raise AssertionError("no NonbondedForce in system")


def _strip_python_force(system):
    """移除 PythonForce，得到同一手术后的纯经典参考体系（含 MM 水自身键合项）。"""
    import openmm

    for i in range(system.getNumForces()):
        if isinstance(system.getForce(i), openmm.PythonForce):
            system.removeForce(i)
            return system
    raise AssertionError("no PythonForce in system")


@needs_pyscf
@needs_ase
@needs_openmm
def test_ee_system_surgery_and_guards():
    """防双计数手术：QM 电荷置 0、含 QM 例外清零、QM 内部键合项移除；pbc 参数拒收。"""
    import openmm
    from tyxonq.applications.chem.interfaces.openmm_potential import create_qmmm_ee_system

    top, mm_system, positions = _ee_setup()

    with pytest.raises(ValueError, match="cluster"):
        create_qmmm_ee_system(top, mm_system, [0, 1, 2], TIP3P_CHARGES,
                              mm_lattice=np.eye(3) * 2.0,
                              basis="sto-3g", active_space=(4, 4))

    system = create_qmmm_ee_system(top, mm_system, qm_atoms=[0, 1, 2],
                                   atom_charges=TIP3P_CHARGES,
                                   basis="sto-3g", active_space=(4, 4), method="uccsd")
    nb = _nonbonded_of(system)
    for i in (0, 1, 2):
        charge, *_ = nb.getParticleParameters(i)
        assert charge._value == 0.0                # QM 电荷置 0（防双计数）
    for i in (3, 4, 5):
        charge, *_ = nb.getParticleParameters(i)
        assert charge._value == pytest.approx(TIP3P_CHARGES[i])  # MM 电荷保留（供 MM-MM）
    for k in range(nb.getNumExceptions()):
        p1, p2, charge_prod, *_ = nb.getExceptionParameters(k)
        if p1 in (0, 1, 2) or p2 in (0, 1, 2):
            assert charge_prod._value == 0.0       # 含 QM 的例外库仑全清零
    # QM 内部键/角移除（同用例 4 判据）
    n_bond_in_qm = 0
    for f in system.getForces():
        if isinstance(f, openmm.HarmonicBondForce):
            for i in range(f.getNumBonds()):
                p1, p2, *_ = f.getBondParameters(i)
                if p1 in (0, 1, 2) and p2 in (0, 1, 2):
                    n_bond_in_qm += 1
    assert n_bond_in_qm == 0


@needs_pyscf
@needs_ase
@needs_openmm
def test_ee_energy_decomposition():
    """总势能 = E_QM(嵌入) + E_MM(同一手术后的纯经典体系)。

    嵌入参考直接走 ``qc_scanner(mm_charges=...)``；经典参考用
    ``_strip_python_force`` 移除 PythonForce 后的同一 System（含 MM 水自身
    键合项与 QM-MM LJ）。另断言嵌入能量与裸算不同，证明 MM 电荷确实进了
    QM 哈密顿量；符号依赖几何取向（本例 O 对 O，库仑排斥主导，嵌入升能）。
    """
    import openmm
    from tyxonq.applications.chem.interfaces import qc_scanner
    from tyxonq.applications.chem.interfaces.openmm_potential import create_qmmm_ee_system

    top, mm_system, positions = _ee_setup()

    mm_idx = [3, 4, 5]
    scan = qc_scanner([("O", tuple(OPENMM_H2O_POS_ANG[0])), ("H", tuple(OPENMM_H2O_POS_ANG[1])),
                       ("H", tuple(OPENMM_H2O_POS_ANG[2]))],
                      basis="sto-3g", active_space=(4, 4), method="uccsd",
                      mm_charges=(positions[mm_idx], np.array(TIP3P_CHARGES)[mm_idx]))
    e_qm_emb, _ = scan(OPENMM_H2O_POS_ANG / BOHR_TO_ANGSTROM)
    scan_bare = qc_scanner([("O", tuple(OPENMM_H2O_POS_ANG[0])), ("H", tuple(OPENMM_H2O_POS_ANG[1])),
                            ("H", tuple(OPENMM_H2O_POS_ANG[2]))],
                           basis="sto-3g", active_space=(4, 4), method="uccsd")
    e_qm_bare, _ = scan_bare(OPENMM_H2O_POS_ANG / BOHR_TO_ANGSTROM)
    # 嵌入改变能量（符号随取向）：本例 O 对 O 排斥，e_qm_emb 高于裸算 ~3e-3 Ha
    assert e_qm_emb != pytest.approx(e_qm_bare, abs=1e-6)
    assert e_qm_emb > e_qm_bare  # 当前几何取向：排斥主导（实测归档，非普适结论）

    system = create_qmmm_ee_system(top, mm_system, qm_atoms=[0, 1, 2],
                                   atom_charges=TIP3P_CHARGES,
                                   basis="sto-3g", active_space=(4, 4), method="uccsd")
    ctx = _context(system, positions)
    e_total = ctx.getState(getEnergy=True).getPotentialEnergy() \
        .value_in_unit(openmm.unit.kilojoule_per_mole)

    classical = _strip_python_force(create_qmmm_ee_system(
        top, _ee_setup()[1], qm_atoms=[0, 1, 2], atom_charges=TIP3P_CHARGES,
        basis="sto-3g", active_space=(4, 4), method="uccsd"))
    e_mm = _context(classical, positions).getState(getEnergy=True) \
        .getPotentialEnergy().value_in_unit(openmm.unit.kilojoule_per_mole)
    e_ref = e_qm_emb * HARTREE_TO_KJMOL + e_mm
    assert e_total == pytest.approx(e_ref, rel=1e-6)


@needs_pyscf
@needs_ase
@needs_openmm
def test_ee_forces_match_region_partition():
    """全原子力 = （区域划分 Calculator 的 QM 梯度 ⊕ MM 反作用力）+ 纯经典力。

    区域划分参考走 ASE 端 ``TyxonQCalculator(qm_indices=..., atom_charges=...)``；
    经典参考用 ``_strip_python_force`` 后的同一 System（含 MM 水自身键合项与
    QM-MM LJ，QM 电荷已置 0），叠加后与 Context 力逐分量对齐。
    """
    import ase
    import openmm
    from tyxonq.applications.chem.interfaces.ase_calculator import TyxonQCalculator
    from tyxonq.applications.chem.interfaces.openmm_potential import create_qmmm_ee_system

    top, mm_system, positions = _ee_setup()

    calc = TyxonQCalculator(qm_indices=[0, 1, 2], atom_charges=TIP3P_CHARGES,
                            basis="sto-3g", active_space=(4, 4), method="uccsd")
    ref_atoms = ase.Atoms("OHHOHH", positions=positions, calculator=calc)
    f_qmmm_ev_a = ref_atoms.get_forces()  # 嵌入 QM 梯度 ⊕ MM 反作用力，eV/Å

    system = create_qmmm_ee_system(top, mm_system, qm_atoms=[0, 1, 2],
                                   atom_charges=TIP3P_CHARGES,
                                   basis="sto-3g", active_space=(4, 4), method="uccsd")
    ctx = _context(system, positions)
    f_ctx = np.asarray(ctx.getState(getForces=True).getForces().value_in_unit(
        openmm.unit.kilojoule_per_mole / openmm.unit.nanometer))

    classical = _strip_python_force(create_qmmm_ee_system(
        top, _ee_setup()[1], qm_atoms=[0, 1, 2], atom_charges=TIP3P_CHARGES,
        basis="sto-3g", active_space=(4, 4), method="uccsd"))
    f_classical = np.asarray(_context(classical, positions).getState(getForces=True)
                             .getForces().value_in_unit(
                                 openmm.unit.kilojoule_per_mole / openmm.unit.nanometer))

    expected = f_qmmm_ev_a * EV_A_TO_KJMOL_NM + f_classical  # eV/Å → kJ/mol/nm
    np.testing.assert_allclose(f_ctx, expected, rtol=1e-5, atol=1e-2)
