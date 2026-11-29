"""Merged subsystem tests; test cases and assertions retain their original semantics."""

from __future__ import annotations

import importlib
from typing import Any
import numpy as np
import pytest
from tyxonq.config import normalize_backend_name
from tyxonq.numerics import get_backend, set_backend, use_backend
import math
from tyxonq.numerics.api import get_backend
from tyxonq.libs.quantum_library.kernels.statevector import init_statevector, apply_1q_statevector, apply_2q_statevector, expect_z_statevector
from tyxonq.libs.quantum_library.kernels.gates import gate_h, gate_rz, gate_cx_4x4
from tyxonq.libs.quantum_library.kernels.density_matrix import init_density, apply_1q_density, apply_2q_density, exp_z_density
from tyxonq.libs.quantum_library.kernels.unitary import get_unitary
from tyxonq.libs.quantum_library.kernels.pauli import ps2xyz, xyz2ps, pauli_string_to_matrix, pauli_string_sum_dense, heisenberg_hamiltonian

# Source: test_numerics.py
# numerics 测试：ArrayBackend 工厂（numpy/pytorch/cupy）与全局后端切换。












class NumpyBackend:
    name = "numpy"

    def array(self, data: Any, dtype: Any | None = None) -> Any:
        return np.array(data, dtype=dtype)

    def asarray(self, data: Any) -> Any:
        return np.asarray(data)

    def to_numpy(self, data: Any) -> np.ndarray:  # type: ignore[override]
        return np.asarray(data)

    def matmul(self, a: Any, b: Any) -> Any:
        return a @ b

    def einsum(self, subscripts: str, *operands: Any) -> Any:
        return np.einsum(subscripts, *operands)

    def rng(self, seed: int | None = None) -> Any:
        return np.random.default_rng(seed)

    def normal(self, rng: Any, shape, dtype: Any | None = None) -> Any:
        out = rng.normal(size=shape)
        return out.astype(dtype) if dtype is not None else out

    def requires_grad(self, x: Any, flag: bool = True) -> Any:
        return x

    def detach(self, x: Any) -> Any:
        return np.asarray(x)


def test_factory_returns_numpy_backend_and_basic_ops():
    be = get_backend(normalize_backend_name("numpy(cpu)"))
    assert be.name == "numpy"
    a = be.array([[1.0, 2.0], [3.0, 4.0]])
    b = be.array([[1.0], [0.5]])
    c = be.matmul(a, b)
    assert be.to_numpy(c).shape == (2, 1)
    d = be.einsum("ij,jk->ik", be.array([[1, 0], [0, 1]]), be.array([[2], [3]]))
    assert be.to_numpy(d).tolist() == [[2], [3]]
    rng = be.rng(0)
    x = be.normal(rng, (2,))
    assert len(be.to_numpy(x)) == 2
    y = be.detach(a)
    assert isinstance(be.to_numpy(y), np.ndarray)


@pytest.mark.skipif(importlib.util.find_spec("torch") is None, reason="torch not installed")
def test_factory_returns_pytorch_backend():
    be = get_backend("pytorch")
    assert be.name == "pytorch"
    t = be.asarray([1, 2, 3]) if hasattr(be, "asarray") else be.array([1, 2, 3])
    assert be.to_numpy(t).shape == (3,)


@pytest.mark.skipif(importlib.util.find_spec("cupy") is None, reason="cupy not installed")
def test_factory_returns_cupy_backend():
    be = get_backend("cupy")
    assert be.name == "cupy"


def test_factory_rejects_unknown_backend():
    with pytest.raises(ValueError, match="Unknown numerics backend"):
        get_backend("cupynumeric")


def test_set_backend_by_name_affects_get_backend_none():
    set_backend("numpy")
    b = get_backend(None)
    assert getattr(b, "name", "") == "numpy"


def test_use_backend_context_manager_restores_previous():
    set_backend("numpy")
    b0 = get_backend(None)
    assert getattr(b0, "name", "") == "numpy"
    with use_backend("numpy"):
        b1 = get_backend(None)
        assert getattr(b1, "name", "") == "numpy"
    b2 = get_backend(None)
    assert getattr(b2, "name", "") == "numpy"

# Source: test_libs_kernels_numeric.py
def _all_backends():
    for name in ("numpy", "pytorch"):
        try:
            yield name, get_backend(name)
        except Exception:
            continue


def test_statevector_kernels_basic():
    for name, K in _all_backends():
        psi = init_statevector(2, backend=K)
        psi = apply_1q_statevector(K, psi, gate_h(), 0, 2)
        psi = apply_2q_statevector(K, psi, gate_cx_4x4(), 0, 1, 2)
        e0 = expect_z_statevector(psi, 0, 2, backend=K)
        e1 = expect_z_statevector(psi, 1, 2, backend=K)
        assert abs(e0) < 1e-9
        assert abs(e1 - 0.0) < 1e-9


def test_density_matrix_kernels_basic():
    for name, K in _all_backends():
        rho = init_density(1, backend=K)
        rho = apply_1q_density(K, rho, gate_rz(0.0), 0, 1)
        e = exp_z_density(K, rho, 0, 1)
        assert abs(e - 1.0) < 1e-9


# 以下用例迁自已删除的 test_core_operations.py（core.operations/core.measurements 属
# 死脚手架）；仅保留真正有物理价值、且依赖存活模块（kernels.unitary / kernels.pauli）
# 的断言：单比特/双比特门矩阵定义与 Pauli 字符串核函数。
def test_h_unitary_matches_definition():
    u = get_unitary("h")
    expected = (1.0 / np.sqrt(2.0)) * np.array([[1.0, 1.0], [1.0, -1.0]], dtype=np.complex128)
    np.testing.assert_allclose(u, expected, rtol=0, atol=1e-12)


def test_rz_unitary_matches_definition():
    theta = np.pi
    u = get_unitary("rz", theta)
    # RZ(theta) = exp(-i theta/2 Z) = diag(e^{-i theta/2}, e^{i theta/2})
    expected = np.diag([np.exp(-1j * theta / 2.0), np.exp(1j * theta / 2.0)])
    np.testing.assert_allclose(u, expected, rtol=0, atol=1e-12)


def test_cx_unitary_shape_and_action():
    u = get_unitary("cx")
    assert u.shape == (4, 4)
    # |10> -> |11>, |11> -> |10>, others unchanged
    basis = np.eye(4, dtype=np.complex128)
    out_10 = u @ basis[:, 2]
    out_11 = u @ basis[:, 3]
    np.testing.assert_allclose(out_10, basis[:, 3])
    np.testing.assert_allclose(out_11, basis[:, 2])


def test_ps2xyz_and_back_xyz2ps():
    ps = [1, 2, 2, 0, 3]
    xyz = ps2xyz(ps)
    assert set(xyz.keys()) == {"x", "y", "z"}
    ps_back = xyz2ps(xyz, n=len(ps))
    assert ps_back == ps


def test_pauli_string_to_matrix_single_qubit():
    X = pauli_string_to_matrix([1])
    expected = np.array([[0, 1], [1, 0]], dtype=np.complex128)
    np.testing.assert_allclose(X, expected)


def test_pauli_string_sum_dense_zz_on_two_qubits():
    H = pauli_string_sum_dense([[3, 3]])
    expected = np.diag([1, -1, -1, 1]).astype(np.complex128)
    np.testing.assert_allclose(H, expected)


def test_heisenberg_hamiltonian_line2_with_zz_only():
    H = heisenberg_hamiltonian(2, [(0, 1)], hzz=1.0, hxx=0.0, hyy=0.0)
    expected = np.diag([1, -1, -1, 1]).astype(np.complex128)
    np.testing.assert_allclose(H, expected)
