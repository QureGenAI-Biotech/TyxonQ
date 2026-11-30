"""Merged subsystem tests; test cases and assertions retain their original semantics."""

from __future__ import annotations

import math
import numpy as np
import pytest
from tyxonq.applications.chem.algorithms.lucj import LUCJ, build_lucj_circuit, lucj_parameter_count
from tyxonq.applications.chem.algorithms.lucj.circuit_builder import _append_diag_coulomb, _append_logical_op_to_circuit, _append_orbital_rotation, _append_reference_state
from tyxonq.applications.chem.algorithms.lucj.linalg import decompose_slater_determinant_to_adjacent_rotations
from tyxonq.applications.chem.algorithms.lucj.parameters import lucj_parameter_shapes, normalize_lucj_params
from tyxonq.applications.chem.algorithms.lucj.topology import alpha_qubit, beta_qubit
from tyxonq.core.ir.circuit import Circuit
import builtins
from scipy.optimize import OptimizeResult
from tyxonq.applications.chem.algorithms.lucj import double_factorization as df_module
from tyxonq.applications.chem.algorithms.lucj import LUCJ, initialize_lucj_parameters_from_ccsd, normalize_lucj_params
from tyxonq.applications.chem.algorithms.lucj.conversion import factors_to_lucj_parameters
from tyxonq.applications.chem.algorithms.lucj.double_factorization import DoubleFactorizationResult, double_factorize_t2, double_factorized_t2, double_factorized_t2_alpha_beta, orbital_rotation_from_t1_amplitudes, reconstruct_t2_alpha_beta_from_factors, reconstruct_t2_from_factors, t2_reconstruction_loss
from pyscf import fci, gto, scf
from pyscf.fci import cistring
from tyxonq.applications.chem.algorithms.ewf import EWF, build_bath, build_cluster, solve_cluster
from tyxonq.applications.chem.algorithms.ewf.solver import _pad_uccsd_amplitudes, _pad_matrix
from tyxonq.applications.chem.algorithms.ewf.types import Cluster
from tyxonq.applications.chem.algorithms.lucj import LUCJ, initialize_lucj_parameters_from_ccsd
from tyxonq.applications.chem.algorithms.sqd import bitstring_matrix_to_integers, reverse_bitstring_halves, run_sqd_fermion, samples_to_arrays
from tyxonq.devices.simulators.statevector.engine import StatevectorEngine

# Source: test_hea_api_top_import.py
def test_hea_top_import_smoke():
    from tyxonq.applications.chem import HEA

    H = [(1.0, [("Z", 0)]), (1.0, [("Z", 1)])]
    hea = HEA(n_qubits=2, layers=1, hamiltonian=H)
    e = hea.energy(shots=512, provider="simulator", device="statevector")
    assert isinstance(e, float) and math.isfinite(e)

# Source: test_lucj_circuit_builder.py
def _rotation(theta: float) -> np.ndarray:
    """生成一个简单的 2x2 unitary，方便测试 orbital rotation block。"""
    c = np.cos(theta)
    s = np.sin(theta)
    return np.array([[c, -s], [s, c]], dtype=complex)


def _params_for(n_orbitals=4, layers=1, topology="square"):
    """构造符合 matrix UCJ shape 的测试参数。"""
    orbital_rotations = np.tile(np.eye(n_orbitals, dtype=complex), (layers, 1, 1))
    if n_orbitals >= 2:
        orbital_rotations[:, :2, :2] = _rotation(0.2)
    diag_coulomb_mats = np.zeros((layers, 2, n_orbitals, n_orbitals), dtype=float)
    for layer in range(layers):
        for p in range(n_orbitals - 1):
            diag_coulomb_mats[layer, 0, p, p + 1] = 0.1 + 0.01 * p
            diag_coulomb_mats[layer, 0, p + 1, p] = 0.1 + 0.01 * p
        if topology in {"square", "paired7", "paired9", "paired10", "paired12"}:
            indices = range(n_orbitals)
        elif topology == "hex":
            indices = range(0, n_orbitals, 2)
        else:
            indices = [0]
        for p in indices:
            diag_coulomb_mats[layer, 1, p, p] = 0.2 + 0.01 * p
    return {
        "orbital_rotations": orbital_rotations,
        "diag_coulomb_mats": diag_coulomb_mats,
    }


def _open_shell_params(n_orbitals=3, layers=1):
    """构造 α/β 独立旋转及 `aa/ab/bb` 三通道参数。"""
    return {
        "orbital_rotations": np.tile(
            np.eye(n_orbitals, dtype=complex),
            (layers, 2, 1, 1),
        ),
        "diag_coulomb_mats": np.zeros(
            (layers, 3, n_orbitals, n_orbitals),
            dtype=float,
        ),
    }


def _logical_blocks(circuit):
    """提取逻辑 block 名，避免每个测试重复索引 metadata。"""
    return [op["block"] for op in circuit.metadata["lucj"]["logical_ops"]]


def _random_unitary(rng: np.random.Generator, n_orbitals: int) -> np.ndarray:
    """生成确定种子的复 unitary，覆盖一般 orbital rotation。"""
    matrix = rng.normal(size=(n_orbitals, n_orbitals)) + 1j * rng.normal(
        size=(n_orbitals, n_orbitals)
    )
    unitary, _ = np.linalg.qr(matrix)
    return unitary


def _random_params(
    *,
    n_orbitals: int,
    layers: int,
    spin_unbalanced: bool,
    seed: int,
) -> dict[str, np.ndarray]:
    """构造多层、含 final rotation 的一般测试参数。"""
    rng = np.random.default_rng(seed)
    if spin_unbalanced:
        orbital_rotations = np.stack(
            [
                np.stack([_random_unitary(rng, n_orbitals) for _ in range(2)])
                for _ in range(layers)
            ]
        )
        final = np.stack([_random_unitary(rng, n_orbitals) for _ in range(2)])
        n_channels = 3
    else:
        orbital_rotations = np.stack(
            [_random_unitary(rng, n_orbitals) for _ in range(layers)]
        )
        final = _random_unitary(rng, n_orbitals)
        n_channels = 2

    diag_coulomb_mats = rng.normal(
        scale=0.2,
        size=(layers, n_channels, n_orbitals, n_orbitals),
    )
    diag_coulomb_mats = 0.5 * (
        diag_coulomb_mats + np.swapaxes(diag_coulomb_mats, -1, -2)
    )
    return {
        "orbital_rotations": orbital_rotations,
        "diag_coulomb_mats": diag_coulomb_mats,
        "final_orbital_rotation": final,
    }


def _build_unoptimized_circuit_for_test(
    *,
    n_orbitals: int,
    n_electrons: int | tuple[int, int],
    layers: int,
    params: dict[str, np.ndarray],
    excluded_orbitals=None,
    with_final_orbital_rotation: bool,
) -> tuple[Circuit, list[dict]]:
    """仅在测试中复现优化前的 HF -> U† -> J -> U 门序列。"""
    normalized = normalize_lucj_params(
        params,
        n_orbitals,
        layers,
        "linear",
        spin_unbalanced=isinstance(n_electrons, tuple),
        excluded_orbitals=excluded_orbitals,
    )
    orbital_rotations = normalized["orbital_rotations"]
    diag_coulomb_mats = normalized["diag_coulomb_mats"]
    final = normalized["final_orbital_rotation"]
    assert isinstance(orbital_rotations, np.ndarray)
    assert isinstance(diag_coulomb_mats, np.ndarray)

    plan: list[dict] = []
    _append_reference_state(plan, n_electrons, n_orbitals)
    for layer in range(layers):
        _append_orbital_rotation(
            plan,
            np.swapaxes(orbital_rotations[layer].conj(), -1, -2),
            n_orbitals,
            block="orbital_rotation_dagger",
            layer=layer,
        )
        _append_diag_coulomb(
            plan,
            diag_coulomb_mats[layer],
            n_orbitals,
            "linear",
            layer=layer,
        )
        _append_orbital_rotation(
            plan,
            orbital_rotations[layer],
            n_orbitals,
            block="orbital_rotation",
            layer=layer,
        )
    if with_final_orbital_rotation and isinstance(final, np.ndarray):
        _append_orbital_rotation(
            plan,
            final,
            n_orbitals,
            block="final_orbital_rotation",
            layer=None,
        )

    circuit = Circuit(2 * n_orbitals)
    logical_ops: list[dict] = []
    for operation in plan:
        _append_logical_op_to_circuit(circuit, logical_ops, operation)
    return circuit, logical_ops


def _assert_states_equal_up_to_global_phase(
    reference: np.ndarray,
    actual: np.ndarray,
) -> None:
    """比较两个归一化态，允许 Slater 制备带来全局相位。"""
    overlap = np.vdot(reference, actual)
    assert abs(overlap) > 1e-12
    np.testing.assert_allclose(actual, overlap / abs(overlap) * reference, atol=1e-10)


@pytest.mark.parametrize(
    ("topology", "parameter_count"),
    [
        ("square", 23),
        ("hex", 21),
        ("linear", 20),
        ("paired7", 23),
        ("paired9", 23),
        ("paired10", 23),
        ("paired12", 23),
    ],
)
def test_parameter_shapes_and_counts(topology, parameter_count):
    shapes = lucj_parameter_shapes(n_orbitals=4, layers=1, topology=topology)

    assert shapes["orbital_rotations"] == (1, 4, 4)
    assert shapes["diag_coulomb_mats"] == (1, 2, 4, 4)
    assert set(shapes) == {"orbital_rotations", "diag_coulomb_mats"}
    assert lucj_parameter_count(4, 1, topology) == parameter_count


def test_open_shell_parameter_shapes_and_counts():
    lucj = LUCJ(4, (3, 1), 1, "linear")

    assert lucj.parameter_shapes() == {
        "orbital_rotations": (1, 2, 4, 4),
        "diag_coulomb_mats": (1, 3, 4, 4),
    }
    assert lucj.parameter_shapes(with_final_orbital_rotation=True)[
        "final_orbital_rotation"
    ] == (2, 4, 4)
    assert lucj_parameter_count(4, 1, "linear", spin_unbalanced=True) == 39


def test_qubit_mapping_alpha_beta_order():
    assert [alpha_qubit(p) for p in range(4)] == [0, 1, 2, 3]
    assert [beta_qubit(p, n_orbitals=4) for p in range(4)] == [4, 5, 6, 7]


def test_public_lucj_defaults_to_linear():
    lucj = LUCJ(4, 4, 1)

    assert lucj.topology == "linear"
    assert lucj_parameter_count(4, 1) == 20


@pytest.mark.parametrize(
    ("topology", "opposite_count"),
    [
        ("square", 4),
        ("hex", 2),
        ("linear", 1),
        ("paired7", 4),
        ("paired9", 4),
        ("paired10", 4),
        ("paired12", 4),
    ],
)
def test_j_block_topology_counts(topology, opposite_count):
    circuit = build_lucj_circuit(4, 4, 1, topology, _params_for(4, 1, topology))
    j_ops = [
        op
        for op in circuit.metadata["lucj"]["logical_ops"]
        if op["block"] == "diag_coulomb" and op["layer"] == 0
    ]

    assert sum(op["kind"] == "same_spin_cphase" for op in j_ops) == 6
    assert sum(op["kind"] == "opposite_spin_cphase" for op in j_ops) == opposite_count


@pytest.mark.parametrize(("n_orbitals", "expected"), [(6, 6), (12, 10)])
def test_paired10_opposite_spin_pair_count(n_orbitals, expected):
    """小分片保留全部 pair，大分片严格截断到前 10 个 pair。"""
    params = _params_for(n_orbitals, 1, "paired10")
    circuit = build_lucj_circuit(n_orbitals, 2, 1, "paired10", params)
    opposite_ops = [
        op
        for op in circuit.metadata["lucj"]["logical_ops"]
        if op["kind"] == "opposite_spin_cphase"
    ]

    assert len(opposite_ops) == expected
    assert {op["orbitals"] for op in opposite_ops} == {
        (p, p) for p in range(expected)
    }


@pytest.mark.parametrize(("n_orbitals", "expected"), [(6, 6), (12, 7)])
def test_paired7_opposite_spin_pair_count(n_orbitals, expected):
    """小分片保留全部 pair，大分片严格截断到前 7 个 pair。"""

    params = _params_for(n_orbitals, 1, "paired7")
    circuit = build_lucj_circuit(n_orbitals, 2, 1, "paired7", params)
    opposite_ops = [
        op
        for op in circuit.metadata["lucj"]["logical_ops"]
        if op["kind"] == "opposite_spin_cphase"
    ]

    assert len(opposite_ops) == expected
    assert {op["orbitals"] for op in opposite_ops} == {
        (p, p) for p in range(expected)
    }


@pytest.mark.parametrize(("n_orbitals", "expected"), [(6, 6), (12, 9), (37, 9)])
def test_paired9_opposite_spin_pair_count(n_orbitals, expected):
    """paired9 对小分片全保留，对大分片严格停在第 9 对。"""

    params = _params_for(n_orbitals, 1, "paired9")
    circuit = build_lucj_circuit(n_orbitals, 2, 1, "paired9", params)
    opposite_ops = [
        op
        for op in circuit.metadata["lucj"]["logical_ops"]
        if op["kind"] == "opposite_spin_cphase"
    ]

    assert len(opposite_ops) == expected
    assert {op["orbitals"] for op in opposite_ops} == {
        (p, p) for p in range(expected)
    }


def test_paired10_circuit_emits_only_allowed_interaction_pairs():
    """即使矩阵其余位置非零，线路也只能发射 rail 与前 10 个 rung。"""
    n_orbitals = 12
    params = _params_for(n_orbitals, 1, "paired10")
    params["diag_coulomb_mats"][0, 0] = 0.37
    params["diag_coulomb_mats"][0, 1] = 0.41
    circuit = build_lucj_circuit(n_orbitals, 2, 1, "paired10", params)
    j_ops = [
        op
        for op in circuit.metadata["lucj"]["logical_ops"]
        if op["block"] == "diag_coulomb"
    ]

    same_spin = {
        (op["spin"], op["orbitals"])
        for op in j_ops
        if op["kind"] == "same_spin_cphase"
    }
    opposite_spin = {
        op["orbitals"]
        for op in j_ops
        if op["kind"] == "opposite_spin_cphase"
    }
    expected_rail = {(p, p + 1) for p in range(n_orbitals - 1)}
    assert same_spin == {
        (spin, pair) for spin in ("alpha", "beta") for pair in expected_rail
    }
    assert opposite_spin == {(p, p) for p in range(10)}


@pytest.mark.parametrize(
    ("n_orbitals", "expected"),
    [(10, 10), (12, 12), (37, 12)],
)
def test_paired12_opposite_spin_pair_count(n_orbitals, expected):
    """paired12 对小分片全保留，对大分片严格停在第 12 对。"""

    params = _params_for(n_orbitals, 1, "paired12")
    circuit = build_lucj_circuit(n_orbitals, 2, 1, "paired12", params)
    opposite_ops = [
        operation
        for operation in circuit.metadata["lucj"]["logical_ops"]
        if operation["kind"] == "opposite_spin_cphase"
    ]

    assert len(opposite_ops) == expected
    assert {operation["orbitals"] for operation in opposite_ops} == {
        (p, p) for p in range(expected)
    }


def test_reference_state_prepares_closed_shell_rhf():
    circuit = build_lucj_circuit(4, 4, 1, "square", _params_for(4, 1, "square"))
    reference_ops = [
        op for op in circuit.metadata["lucj"]["logical_ops"] if op["block"] == "reference"
    ]

    assert [op["kind"] for op in reference_ops] == ["x", "x", "x", "x"]
    assert [op["qubits"] for op in reference_ops] == [(0,), (1,), (4,), (5,)]
    assert circuit.metadata["lucj"]["reference_occupations"] == {
        "alpha": (0, 1),
        "beta": (0, 1),
    }


def test_reference_state_prepares_open_shell_alpha_beta_counts():
    circuit = build_lucj_circuit(3, (2, 1), 1, "linear", _open_shell_params())
    reference_ops = [
        op for op in circuit.metadata["lucj"]["logical_ops"] if op["block"] == "reference"
    ]

    assert [op["qubits"] for op in reference_ops] == [(0,), (1,), (3,)]
    assert circuit.metadata["lucj"]["reference_occupations"] == {
        "alpha": (0, 1),
        "beta": (0,),
    }
    assert circuit.metadata["lucj"]["spin_unbalanced"] is True


def test_open_shell_uses_independent_rotations_and_three_coulomb_channels():
    params = _open_shell_params()
    params["orbital_rotations"][0, 0, :2, :2] = _rotation(0.2)
    params["orbital_rotations"][0, 1, 1:, 1:] = _rotation(0.3)
    params["diag_coulomb_mats"][0, 0, 0, 1] = 0.11
    params["diag_coulomb_mats"][0, 0, 1, 0] = 0.11
    params["diag_coulomb_mats"][0, 1, 0, 0] = 0.22
    params["diag_coulomb_mats"][0, 2, 1, 2] = 0.33
    params["diag_coulomb_mats"][0, 2, 2, 1] = 0.33

    circuit = build_lucj_circuit(3, (2, 1), 1, "linear", params)
    logical_ops = circuit.metadata["lucj"]["logical_ops"]
    dagger_ops = [op for op in logical_ops if op["block"] == "orbital_rotation_dagger"]
    orbital_ops = [op for op in logical_ops if op["kind"] == "orbital_givens"]
    coulomb_ops = [op for op in logical_ops if op["block"] == "diag_coulomb"]

    # beta 的第一段 rotation 只作用于虚轨道，不改变一电子参考态，因此会被 Slater 制备省略。
    assert {(op["spin"], op["orbitals"]) for op in dagger_ops} == {
        ("alpha", (0, 1))
    }
    assert {(op["spin"], op["orbitals"]) for op in orbital_ops} >= {
        ("alpha", (0, 1)),
        ("beta", (1, 2)),
    }
    assert {(op["spin"], op["theta"]) for op in coulomb_ops} == {
        ("alpha", 0.11),
        ("alpha-beta", 0.22),
        ("beta", 0.33),
    }
    beta_op = next(op for op in coulomb_ops if op["spin"] == "beta")
    assert beta_op["parameter"].startswith("diag_coulomb_mats[0,2")


def test_excluded_orbitals_remain_empty_and_decoupled():
    params = _open_shell_params()
    params["orbital_rotations"][0, 0, 1:, 1:] = _rotation(0.4)
    params["diag_coulomb_mats"][:] = 0.2
    for channel in (0, 2):
        params["diag_coulomb_mats"][0, channel] = (
            params["diag_coulomb_mats"][0, channel]
            + params["diag_coulomb_mats"][0, channel].T
        ) / 2

    circuit = LUCJ(
        3,
        (1, 1),
        1,
        excluded_orbitals=((2,), (2,)),
    ).get_circuit(params)
    logical_ops = circuit.metadata["lucj"]["logical_ops"]

    assert all(2 not in op["qubits"] and 5 not in op["qubits"] for op in logical_ops)
    assert circuit.metadata["lucj"]["excluded_orbitals"] == {
        "alpha": (2,),
        "beta": (2,),
    }


def test_layers_follow_reference_orbital_j_orbital_order():
    circuit = build_lucj_circuit(4, 4, 1, "square", _params_for(4, 1, "square"))
    blocks = [op["block"] for op in circuit.metadata["lucj"]["logical_ops"]]

    first_orbital = blocks.index("orbital_rotation_dagger")
    first_j = blocks.index("diag_coulomb")
    first_forward = blocks.index("orbital_rotation")
    assert all(block == "reference" for block in blocks[:first_orbital])
    assert first_orbital < first_j < first_forward


def test_final_orbital_rotation_can_be_disabled_explicitly():
    params = _params_for(4, 1, "square")
    params["final_orbital_rotation"] = np.eye(4, dtype=complex)
    params["final_orbital_rotation"][:2, :2] = _rotation(0.4)

    circuit = build_lucj_circuit(4, 4, 1, "square", params, with_final_orbital_rotation=False)
    class_circuit = LUCJ(4, 4, 1, "square").get_circuit(params, with_final_orbital_rotation=False)

    assert "final_orbital_rotation" not in _logical_blocks(circuit)
    assert "final_orbital_rotation" not in _logical_blocks(class_circuit)
    assert circuit.metadata["lucj"]["has_final_orbital_rotation"] is False


def test_final_orbital_rotation_can_be_enabled_explicitly():
    params = _params_for(4, 1, "square")
    params["final_orbital_rotation"] = np.eye(4, dtype=complex)
    params["final_orbital_rotation"][:2, :2] = _rotation(0.4)

    circuit = build_lucj_circuit(
        4,
        4,
        1,
        "square",
        params,
        with_final_orbital_rotation=True,
    )

    assert "final_orbital_rotation" in _logical_blocks(circuit)
    assert circuit.metadata["lucj"]["has_final_orbital_rotation"] is True


@pytest.mark.parametrize(
    ("n_electrons", "excluded_orbitals", "spin_unbalanced"),
    [
        (4, None, False),
        ((2, 1), ((3,), (2, 3)), True),
    ],
)
@pytest.mark.parametrize("with_final_orbital_rotation", [False, True])
def test_circuit_optimization_preserves_state_and_reduces_two_qubit_gates(
    n_electrons,
    excluded_orbitals,
    spin_unbalanced,
    with_final_orbital_rotation,
):
    """两种优化在 restricted/unrestricted 下都保持理想态并减少门数。"""
    n_orbitals = 4
    layers = 2
    params = _random_params(
        n_orbitals=n_orbitals,
        layers=layers,
        spin_unbalanced=spin_unbalanced,
        seed=20260817,
    )
    optimized = build_lucj_circuit(
        n_orbitals,
        n_electrons,
        layers,
        "linear",
        params,
        excluded_orbitals=excluded_orbitals,
        with_final_orbital_rotation=with_final_orbital_rotation,
    )
    unoptimized, unoptimized_logical_ops = _build_unoptimized_circuit_for_test(
        n_orbitals=n_orbitals,
        n_electrons=n_electrons,
        layers=layers,
        params=params,
        excluded_orbitals=excluded_orbitals,
        with_final_orbital_rotation=with_final_orbital_rotation,
    )

    _assert_states_equal_up_to_global_phase(
        unoptimized.state(form="numpy"),
        optimized.state(form="numpy"),
    )
    optimized_logical_ops = optimized.metadata["lucj"]["logical_ops"]
    optimized_givens = sum(
        operation["kind"] == "orbital_givens" for operation in optimized_logical_ops
    )
    unoptimized_givens = sum(
        operation["kind"] == "orbital_givens" for operation in unoptimized_logical_ops
    )
    assert optimized_givens < unoptimized_givens

    j_kinds = {"same_spin_cphase", "opposite_spin_cphase"}
    assert sum(operation["kind"] in j_kinds for operation in optimized_logical_ops) == sum(
        operation["kind"] in j_kinds for operation in unoptimized_logical_ops
    )
    assert sum(operation[0] in {"unitary", "rzz"} for operation in optimized.ops) < sum(
        operation[0] in {"unitary", "rzz"} for operation in unoptimized.ops
    )

    if excluded_orbitals is not None:
        excluded_qubits = {3, 6, 7}
        assert all(
            excluded_qubits.isdisjoint(operation["qubits"])
            for operation in optimized_logical_ops
        )

    if with_final_orbital_rotation:
        assert optimized.metadata["lucj"]["has_final_orbital_rotation"] is True
        assert "final_orbital_rotation" in _logical_blocks(optimized)
    else:
        assert optimized.metadata["lucj"]["has_final_orbital_rotation"] is False
        assert "final_orbital_rotation" not in _logical_blocks(optimized)
        params_without_final = dict(params)
        params_without_final.pop("final_orbital_rotation")
        without_final_data = build_lucj_circuit(
            n_orbitals,
            n_electrons,
            layers,
            "linear",
            params_without_final,
            excluded_orbitals=excluded_orbitals,
        )
        _assert_states_equal_up_to_global_phase(
            without_final_data.state(form="numpy"),
            optimized.state(form="numpy"),
        )


def test_slater_decomposition_handles_empty_and_full_occupation():
    """零电子和满占据自旋块都不需要 Givens 门。"""
    assert decompose_slater_determinant_to_adjacent_rotations(
        np.empty((0, 3), dtype=complex)
    ) == []
    assert decompose_slater_determinant_to_adjacent_rotations(
        _random_unitary(np.random.default_rng(7), 3)
    ) == []


def test_builder_uses_supported_circuit_ops_only():
    circuit = build_lucj_circuit(4, 4, 1, "linear", _params_for(4, 1, "linear"))
    op_names = {op[0] for op in circuit.ops}

    assert op_names <= {"x", "rz", "rzz", "unitary"}
    assert "rxx" not in op_names
    assert "ryy" not in op_names


def test_explicit_linear_builder_preserves_gate_order_and_metadata_contract():
    circuit = build_lucj_circuit(2, 2, 1, "linear", _params_for(2, 1, "linear"))

    assert [op[0] for op in circuit.ops] == [
        "x",
        "x",
        "unitary",
        "unitary",
        "rz",
        "rz",
        "rzz",
        "rz",
        "rz",
        "rzz",
        "rz",
        "rz",
        "rzz",
        "unitary",
        "unitary",
    ]
    logical_ops = circuit.metadata["lucj"]["logical_ops"]
    assert [(op["block"], op["kind"], op["qubits"], op["op_indices"]) for op in logical_ops] == [
        ("reference", "x", (0,), (0,)),
        ("reference", "x", (2,), (1,)),
        ("orbital_rotation_dagger", "orbital_givens", (0, 1), (2,)),
        ("orbital_rotation_dagger", "orbital_givens", (2, 3), (3,)),
        ("diag_coulomb", "same_spin_cphase", (0, 1), (4, 5, 6)),
        ("diag_coulomb", "same_spin_cphase", (2, 3), (7, 8, 9)),
        ("diag_coulomb", "opposite_spin_cphase", (0, 2), (10, 11, 12)),
        ("orbital_rotation", "orbital_givens", (0, 1), (13,)),
        ("orbital_rotation", "orbital_givens", (2, 3), (14,)),
    ]


def test_invalid_parameter_shape_raises_clear_error():
    params = _params_for(n_orbitals=4, layers=1, topology="square")
    params["orbital_rotations"] = np.zeros((1, 3, 3), dtype=complex)

    with pytest.raises(ValueError, match="orbital_rotations"):
        build_lucj_circuit(4, 4, 1, "square", params)


@pytest.mark.parametrize("n_electrons", [0, 3, 10])
def test_invalid_closed_shell_electrons_raise(n_electrons):
    with pytest.raises(ValueError, match="n_electrons"):
        LUCJ(4, n_electrons, 1, "square")


@pytest.mark.parametrize("n_electrons", [(0, 0), (5, 1), (1,), (1, 2, 3)])
def test_invalid_open_shell_electrons_raise(n_electrons):
    with pytest.raises(ValueError, match="n_electrons|electron count"):
        LUCJ(4, n_electrons, 1, "square")


def test_excluded_orbitals_cannot_overlap_reference():
    with pytest.raises(ValueError, match="overlap occupied alpha"):
        LUCJ(3, (2, 1), 1, excluded_orbitals=((1,), ()))


@pytest.mark.parametrize("nelec", [(1, 1), (2, 2)])
def test_explicit_pairs_match_ffsim_state(nelec):
    """以相同矩阵比较态，覆盖非对角 ab、非相邻 aa 及位序转换。"""
    ffsim = pytest.importorskip("ffsim")
    n = 3
    pairs = ([(0, 2)], [(0, 0), (0, 2)])
    params = _random_params(n_orbitals=n, layers=2, spin_unbalanced=False, seed=27)
    original_mats = params["diag_coulomb_mats"].copy()
    normalized = normalize_lucj_params(params, n, 2, interaction_pairs=pairs)
    circuit = LUCJ(n, sum(nelec), 2, interaction_pairs=pairs).get_circuit(params)
    np.testing.assert_array_equal(params["diag_coulomb_mats"], original_mats)
    assert not np.shares_memory(normalized["diag_coulomb_mats"], params["diag_coulomb_mats"])
    op = ffsim.UCJOpSpinBalanced(**normalized)
    reference = ffsim.apply_unitary(ffsim.hartree_fock_state(n, nelec), op, n, nelec)
    # ffsim 的全空间转换遵循 Qiskit 小端位序；TyxonQ state 的 q0 在最高位。
    reference = ffsim.qiskit.ffsim_vec_to_qiskit_vec(reference, n, nelec)
    reference = reference.reshape((2,) * (2 * n)).transpose(tuple(range(2 * n - 1, -1, -1))).ravel()
    _assert_states_equal_up_to_global_phase(reference, circuit.state(form="numpy"))
    assert lucj_parameter_count(n, 2, interaction_pairs=pairs) == 2 * (n**2 + 3)


def test_paper_pairs_override_topology_and_exclusions():
    """论文四条异自旋耦合覆盖 linear 默认；dummy 轨道仍被剔除。"""
    n = 13
    pairs = ([(p, p + 1) for p in range(n - 1)], [(p, p) for p in (0, 4, 8, 12)])
    params = _params_for(n_orbitals=n, topology="square")
    circuit = LUCJ(n, 2, 1, interaction_pairs=pairs, excluded_orbitals=[12]).get_circuit(params)
    operations = circuit.metadata["lucj"]["logical_ops"]
    assert {op["orbitals"] for op in operations if op["kind"] == "opposite_spin_cphase"} == {
        (0, 0), (4, 4), (8, 8)
    }
    assert circuit.metadata["lucj"]["interaction_pairs"] == pairs


@pytest.mark.parametrize("pairs", [([(1, 0)], []), ([(0, 0)], []), ([], [(0, 3)]), ([], [(0, 0), (0, 0)])])
def test_explicit_pairs_reject_invalid_indices(pairs):
    with pytest.raises(ValueError):
        LUCJ(3, 2, 1, interaction_pairs=pairs)


def test_explicit_open_shell_ab_is_ordered():
    """独立自旋轨道下 ab 不隐含反向耦合。"""
    params = _open_shell_params()
    params["diag_coulomb_mats"][0, 1, 2, 0] = 0.2
    circuit = LUCJ(3, (2, 1), 1, interaction_pairs=([], [(2, 0)])).get_circuit(params)
    pairs = [op["orbitals"] for op in circuit.metadata["lucj"]["logical_ops"] if op["kind"] == "opposite_spin_cphase"]
    assert pairs == [(2, 0)]

# Source: test_lucj_initialization.py
def _small_t2(nocc=2, nvir=2):
    """生成一个稳定的实数 t2 测试张量。"""
    rng = np.random.default_rng(1234)
    return 0.01 * rng.normal(size=(nocc, nocc, nvir, nvir))


def _small_unrestricted_t2():
    """生成 `norb=3, nalpha=2, nbeta=1` 的 UCCSD block。"""
    rng = np.random.default_rng(5678)
    return (
        0.01 * rng.normal(size=(2, 2, 1, 1)),
        0.01 * rng.normal(size=(2, 1, 1, 2)),
        0.01 * rng.normal(size=(1, 1, 2, 2)),
    )


@pytest.mark.parametrize(
    ("topology", "opposite_count"),
    [
        ("square", 4),
        ("hex", 2),
        ("linear", 1),
        ("paired7", 4),
        ("paired9", 4),
        ("paired10", 4),
        ("paired12", 4),
    ],
)
def test_initialize_lucj_parameters_from_ccsd_shapes(topology, opposite_count):
    params = initialize_lucj_parameters_from_ccsd(
        _small_t2(),
        n_spatial_orbitals=4,
        n_layers=2,
        topology=topology,
        optimize=False,
    )
    normalized = normalize_lucj_params(params, 4, 2, topology)

    assert normalized["orbital_rotations"].shape == (2, 4, 4)
    assert normalized["diag_coulomb_mats"].shape == (2, 2, 4, 4)
    assert normalized["final_orbital_rotation"] is None
    jab = normalized["diag_coulomb_mats"][:, 1]
    assert np.count_nonzero(np.any(np.abs(jab) > 0, axis=0)) <= opposite_count


def test_initialize_lucj_parameters_defaults_to_linear():
    params = initialize_lucj_parameters_from_ccsd(
        _small_t2(),
        n_spatial_orbitals=4,
        n_layers=1,
        optimize=False,
    )
    circuit = LUCJ(4, 4, 1).get_circuit(params)

    assert circuit.metadata["lucj"]["topology"] == "linear"
    opposite_ops = [
        op
        for op in circuit.metadata["lucj"]["logical_ops"]
        if op["kind"] == "opposite_spin_cphase"
    ]
    assert all(op["orbitals"] == (0, 0) for op in opposite_ops)


def test_initialize_lucj_parameters_from_uccsd_shapes_and_final_rotation():
    params = initialize_lucj_parameters_from_ccsd(
        _small_unrestricted_t2(),
        t1=(np.zeros((2, 1)), np.zeros((1, 2))),
        n_spatial_orbitals=3,
        n_layers=2,
        topology="linear",
        optimize=False,
    )

    assert params["orbital_rotations"].shape == (2, 2, 3, 3)
    assert params["diag_coulomb_mats"].shape == (2, 3, 3, 3)
    assert params["final_orbital_rotation"].shape == (2, 3, 3)
    assert np.allclose(
        params["final_orbital_rotation"].conj().transpose(0, 2, 1)
        @ params["final_orbital_rotation"],
        np.tile(np.eye(3), (2, 1, 1)),
    )


def test_uccsd_initialization_excludes_dummy_orbitals():
    params = initialize_lucj_parameters_from_ccsd(
        _small_unrestricted_t2(),
        n_spatial_orbitals=3,
        n_layers=1,
        topology="linear",
        optimize=False,
        excluded_orbitals=((), (2,)),
    )
    rotations_beta = params["orbital_rotations"][:, 1]
    expected_row = np.array([0.0, 0.0, 1.0])

    assert np.allclose(rotations_beta[:, 2, :], expected_row)
    assert np.allclose(rotations_beta[:, :, 2], expected_row)
    assert np.allclose(params["diag_coulomb_mats"][:, 1, :, 2], 0.0)
    assert np.allclose(params["diag_coulomb_mats"][:, 2, 2, :], 0.0)


def test_alpha_beta_explicit_factorization_reconstructs_t2():
    t2ab = _small_unrestricted_t2()[1]
    diag, rotations = double_factorized_t2_alpha_beta(t2ab)
    reconstructed = reconstruct_t2_alpha_beta_from_factors(rotations, diag, 2, 1)

    assert np.allclose(reconstructed, t2ab, atol=1e-10)


def test_alpha_beta_pair_validation_checks_pairs_ab_not_pairs_bb_twice():
    t2ab = _small_unrestricted_t2()[1]
    duplicate_pairs_ab = [(0, 0), (0, 0)]

    with pytest.raises(ValueError, match="Duplicate interaction pairs"):
        double_factorized_t2_alpha_beta(
            t2ab,
            diag_coulomb_indices=(None, duplicate_pairs_ab, None),
        )


def test_double_factorized_t2_reconstruction_loss_is_finite():
    t2 = _small_t2()
    result = double_factorize_t2(
        t2,
        n_spatial_orbitals=4,
        n_layers=2,
        topology="hex",
        optimize=False,
    )
    reconstructed = reconstruct_t2_from_factors(
        result.orbital_rotations,
        result.diagonal_coulomb_matrices,
        result.nocc,
        result.nvir,
    )
    loss = t2_reconstruction_loss(t2, result.orbital_rotations, result.diagonal_coulomb_matrices)

    assert reconstructed.shape == t2.shape
    assert np.isfinite(loss)


def test_optimized_factorization_does_not_increase_loss():
    pytest.importorskip("torch")
    t2 = _small_t2(nocc=1, nvir=2)
    unoptimized = double_factorize_t2(
        t2,
        n_spatial_orbitals=3,
        n_layers=1,
        topology="square",
        optimize=False,
    )
    optimized = double_factorize_t2(
        t2,
        n_spatial_orbitals=3,
        n_layers=1,
        topology="square",
        optimize=True,
        maxiter=5,
    )

    assert optimized.loss <= unoptimized.loss + 1e-12


def test_compressed_optimization_reuses_initial_objective(monkeypatch):
    pytest.importorskip("torch")
    original_restricted = df_module._torch_reconstruct_from_params
    original_unrestricted = df_module._torch_reconstruct_alpha_beta_from_params
    calls = {"restricted": 0, "unrestricted": 0}

    def counted_restricted(*args, **kwargs):
        calls["restricted"] += 1
        return original_restricted(*args, **kwargs)

    def counted_unrestricted(*args, **kwargs):
        calls["unrestricted"] += 1
        return original_unrestricted(*args, **kwargs)

    monkeypatch.setattr(df_module, "_torch_reconstruct_from_params", counted_restricted)
    monkeypatch.setattr(
        df_module, "_torch_reconstruct_alpha_beta_from_params", counted_unrestricted
    )
    _, _, restricted = df_module.double_factorized_t2(
        _small_t2(nocc=1, nvir=2),
        max_terms=1,
        optimize=True,
        options={"maxiter": 2},
        return_optimize_result=True,
    )
    _, _, unrestricted = df_module.double_factorized_t2_alpha_beta(
        _small_unrestricted_t2()[1],
        max_terms=1,
        optimize=True,
        options={"maxiter": 2},
        return_optimize_result=True,
    )

    assert calls["restricted"] == restricted.nfev
    assert calls["unrestricted"] == unrestricted.nfev
    assert len(restricted.loss_history) == restricted.nit + 1
    assert len(unrestricted.loss_history) == unrestricted.nit + 1


def test_optimized_alpha_beta_factorization_returns_trace_and_lowers_loss():
    pytest.importorskip("torch")
    t2ab = _small_unrestricted_t2()[1]
    unoptimized_diag, unoptimized_rotations = double_factorized_t2_alpha_beta(
        t2ab,
        max_terms=1,
        optimize=False,
    )
    unoptimized_reconstruction = reconstruct_t2_alpha_beta_from_factors(
        unoptimized_rotations,
        unoptimized_diag,
        nocc_a=2,
        nocc_b=1,
    )
    unoptimized_loss = 0.5 * float(
        np.vdot(unoptimized_reconstruction - t2ab, unoptimized_reconstruction - t2ab).real
    )

    loss_trace = []

    def record_loss(intermediate_result):
        loss_trace.append(float(intermediate_result.fun))

    optimized_diag, optimized_rotations, optimize_result = double_factorized_t2_alpha_beta(
        t2ab,
        max_terms=1,
        optimize=True,
        options={"maxiter": 3},
        callback=record_loss,
        return_optimize_result=True,
    )
    optimized_reconstruction = reconstruct_t2_alpha_beta_from_factors(
        optimized_rotations,
        optimized_diag,
        nocc_a=2,
        nocc_b=1,
    )
    optimized_loss = 0.5 * float(
        np.vdot(optimized_reconstruction - t2ab, optimized_reconstruction - t2ab).real
    )

    assert isinstance(optimize_result, OptimizeResult)
    assert 0 < optimize_result.nit <= 3
    assert len(loss_trace) == optimize_result.nit
    assert len(optimize_result.loss_history) == optimize_result.nit + 1
    np.testing.assert_allclose(
        optimize_result.loss_history[1:], loss_trace, atol=1e-12, rtol=0
    )
    np.testing.assert_allclose(loss_trace[-1], optimize_result.fun, atol=1e-12, rtol=0)
    np.testing.assert_allclose(optimized_loss, optimize_result.fun, atol=1e-12, rtol=0)
    assert optimized_loss < unoptimized_loss


def test_unrestricted_factorization_keeps_alpha_beta_optimize_result():
    pytest.importorskip("torch")
    result = double_factorize_t2(
        _small_unrestricted_t2(),
        n_spatial_orbitals=3,
        n_layers=1,
        topology="square",
        optimize=True,
        maxiter=2,
    )

    assert isinstance(result.optimize_result, tuple)
    assert len(result.optimize_result) == 1
    assert isinstance(result.optimize_result[0], OptimizeResult)
    assert 0 < result.optimize_result[0].nit <= 2


def test_public_double_factorization_forwards_optimizer_options(monkeypatch):
    """maxiter 由公共参数固定，gtol/ftol 原样进入 SciPy options。"""

    captured = {}

    def fake_factorization(amplitudes, **kwargs):
        captured.update(kwargs["options"])
        norb = amplitudes.shape[0] + amplitudes.shape[2]
        diagonal = np.zeros((1, norb, norb))
        rotations = np.eye(norb, dtype=complex)[None, :, :]
        result = OptimizeResult(
            success=True,
            status=0,
            message="test",
            nit=0,
            nfev=1,
            fun=0.0,
            jac=np.zeros(1),
        )
        result.loss_history = np.array([0.0])
        return diagonal, rotations, result

    monkeypatch.setattr(df_module, "double_factorized_t2", fake_factorization)
    df_module.double_factorize_t2(
        _small_t2(nocc=1, nvir=2),
        n_spatial_orbitals=3,
        n_layers=1,
        optimize=True,
        maxiter=5000,
        optimizer_options={"gtol": 1e-5, "ftol": 2.220446049250313e-9},
    )

    assert captured == {
        "gtol": 1e-5,
        "ftol": 2.220446049250313e-9,
        "maxiter": 5000,
    }


def test_public_initializer_can_return_factorization_audit_result():
    pytest.importorskip("torch")
    params, factors = initialize_lucj_parameters_from_ccsd(
        _small_unrestricted_t2(),
        n_spatial_orbitals=3,
        n_layers=1,
        topology="paired10",
        optimize=True,
        maxiter=2,
        return_factorization_result=True,
    )

    assert params["orbital_rotations"].shape == (1, 2, 3, 3)
    assert isinstance(factors, DoubleFactorizationResult)
    assert isinstance(factors.optimize_result, tuple)
    assert factors.optimize_result[0].loss_history.shape == (
        factors.optimize_result[0].nit + 1,
    )


def test_optimized_alpha_beta_factorization_has_no_ffsim_runtime_import(monkeypatch):
    pytest.importorskip("torch")
    original_import = builtins.__import__

    def reject_ffsim(name, *args, **kwargs):
        if name == "ffsim" or name.startswith("ffsim."):
            raise AssertionError("LUCJ initialization must not import vendored ffsim at runtime")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", reject_ffsim)
    _, _, result = double_factorized_t2_alpha_beta(
        _small_unrestricted_t2()[1],
        max_terms=1,
        optimize=True,
        options={"maxiter": 1},
        return_optimize_result=True,
    )

    assert isinstance(result, OptimizeResult)


def test_topology_mask_is_applied_to_diag_coulomb_mats():
    result = double_factorize_t2(
        _small_t2(),
        n_spatial_orbitals=4,
        n_layers=1,
        topology="linear",
        optimize=False,
    )
    jaa = result.diag_coulomb_mats[0, 0]
    jab = result.diag_coulomb_mats[0, 1]

    assert np.count_nonzero(np.abs(jaa) > 0) <= 6
    assert np.count_nonzero(np.abs(jab) > 0) <= 1
    assert np.allclose(jab[1:, 1:], 0.0)


def test_final_orbital_rotation_from_t1_is_unitary():
    t1 = np.array([[0.01, -0.02], [0.03, 0.04]])
    final = orbital_rotation_from_t1_amplitudes(t1)

    assert final.shape == (4, 4)
    assert np.allclose(final.conj().T @ final, np.eye(4), atol=1e-10)


def test_conversion_preserves_factor_arrays():
    rotations = np.tile(np.eye(4, dtype=complex), (1, 1, 1))
    diag = np.zeros((1, 2, 4, 4), dtype=float)
    diag[0, 0, 0, 1] = diag[0, 0, 1, 0] = 0.2
    diag[0, 1, 0, 0] = 0.3
    factors = DoubleFactorizationResult(
        orbital_rotations=rotations,
        diagonal_coulomb_matrices=diag[:, 0],
        diag_coulomb_mats=diag,
        final_orbital_rotation=None,
        nocc=2,
        nvir=2,
        n_spatial_orbitals=4,
        topology="square",
        loss=0.0,
    )

    params = factors_to_lucj_parameters(factors, 4, 1, "square")

    assert np.allclose(params["orbital_rotations"], rotations)
    assert np.allclose(params["diag_coulomb_mats"], diag)


@pytest.mark.parametrize(
    "topology",
    ["square", "hex", "linear", "paired7", "paired9", "paired10", "paired12"],
)
def test_initialized_parameters_build_lucj_circuit(topology):
    params = initialize_lucj_parameters_from_ccsd(
        _small_t2(),
        n_spatial_orbitals=4,
        n_layers=2,
        topology=topology,
        optimize=False,
    )
    circuit = LUCJ(4, 4, 2, topology).get_circuit(params)

    assert circuit.num_qubits == 8
    assert circuit.metadata["lucj"]["n_orbitals"] == 4
    assert circuit.metadata["lucj"]["n_electrons"] == 4


def test_double_factorized_t2_no_ffsim_runtime_import_path():
    diag, rotations = double_factorized_t2(_small_t2(nocc=1, nvir=1), max_terms=1)

    assert diag.shape == (1, 2, 2)
    assert rotations.shape == (1, 2, 2)


def test_explicit_interaction_pairs_propagate_through_initialization():
    """压缩拟合、参数转换和线路共用同一掩码。"""
    from tyxonq.applications.chem.algorithms.lucj import LUCJ
    from tyxonq.applications.chem.algorithms.lucj.conversion import factors_to_lucj_parameters

    t2 = np.array([[[[0.1, 0.03], [0.03, -0.04]]]])
    pairs = ([(0, 2)], [(1, 1)])
    params, factors = initialize_lucj_parameters_from_ccsd(
        t2, n_spatial_orbitals=3, n_layers=1,
        interaction_pairs=pairs, maxiter=3, return_factorization_result=True,
    )
    assert factors.interaction_pairs == pairs
    original_mats = factors.diag_coulomb_mats.copy()
    restored = factors_to_lucj_parameters(factors, 3, 1)
    np.testing.assert_array_equal(factors.diag_coulomb_mats, original_mats)
    assert not np.shares_memory(restored["diag_coulomb_mats"], factors.diag_coulomb_mats)
    np.testing.assert_allclose(restored["diag_coulomb_mats"], params["diag_coulomb_mats"])
    aa, ab = params["diag_coulomb_mats"][0]
    assert np.allclose(aa[np.array([[True, True, False], [True, True, True], [False, True, True]])], 0)
    ab_without_pair = ab.copy()
    ab_without_pair[1, 1] = 0
    assert np.allclose(ab_without_pair, 0)
    circuit = LUCJ(3, 2, 1, interaction_pairs=pairs).get_circuit(params)
    assert {op["orbitals"] for op in circuit.metadata["lucj"]["logical_ops"] if op["kind"] == "opposite_spin_cphase"} <= {(1, 1)}


@pytest.mark.parametrize("unrestricted", [False, True])
def test_empty_explicit_interactions_are_noop(unrestricted):
    """空耦合集合表示无 Jastrow 相互作用，不应在参数打包时失败。"""
    t2 = np.ones((1, 1, 1, 1)) * 0.1
    if unrestricted:
        t2 = (np.zeros_like(t2), t2, np.zeros_like(t2))
    params = initialize_lucj_parameters_from_ccsd(
        t2, n_spatial_orbitals=2, n_layers=1, interaction_pairs=([], []), maxiter=1
    )
    np.testing.assert_array_equal(params["diag_coulomb_mats"], 0)


@pytest.mark.parametrize("topology", ["linear", "square"])
def test_explicit_topology_pairs_preserve_default_initialization(topology):
    """把既有 topology 展开成显式 pair 后，初始化参数保持相同。"""
    from tyxonq.applications.chem.algorithms.lucj.topology import interaction_pairs_spin_balanced

    t2 = np.array([[[[0.1, 0.03], [0.03, -0.04]]]])
    options = dict(n_spatial_orbitals=3, n_layers=1, topology=topology, optimize=False)
    default = initialize_lucj_parameters_from_ccsd(t2, **options)
    explicit = initialize_lucj_parameters_from_ccsd(
        t2, interaction_pairs=interaction_pairs_spin_balanced(3, topology), **options
    )
    np.testing.assert_allclose(explicit["orbital_rotations"], default["orbital_rotations"])
    np.testing.assert_allclose(explicit["diag_coulomb_mats"], default["diag_coulomb_mats"])

# Source: test_open_shell_gaps.py
# ---------------------------------------------------------------------------
# 辅助函数: 构造不对称 physical_norb 的 UHF cluster
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def oh_uhf_631g():
    """OH 自由基 UHF/6-31G — 用 mp2 bath 产生 physical_norb=(9,8) 的不对称 cluster。"""
    mol = gto.M(
        atom="O 0 0 0; H 0 0 1.0",
        basis="6-31g",
        spin=1,
        verbose=0,
    )
    return scf.UHF(mol).run()


@pytest.fixture(scope="module")
def asymmetric_cluster(oh_uhf_631g):
    """返回 physical_norb=(9,8), dummy_orbitals=((), (8,)) 的 cluster。"""
    mf = oh_uhf_631g
    emb = EWF(mf, solver="CCSD")
    with emb.iao_fragmentation() as fragmentation:
        oxygen = fragmentation.add_atomic_fragment(0)
    bath = build_bath(oxygen, bathtype="mp2", threshold=1e-3)
    cluster = build_cluster(mf, bath)
    assert cluster.physical_norb == (9, 8)
    assert cluster.norb == 9
    assert cluster.dummy_orbitals == ((), (8,))
    return cluster


# ---------------------------------------------------------------------------
# 测试 1: _pad_uccsd_amplitudes 维度与 dummy 零值验证
# ---------------------------------------------------------------------------

def test_pad_uccsd_amplitudes_dimensions_with_dummy(asymmetric_cluster, oh_uhf_631g):
    """验证 UCCSD 求解后振幅补齐到公共 norb 且 dummy 维度的值为零。"""
    cluster = asymmetric_cluster
    mf = oh_uhf_631g

    # 用 CCSD 求解
    result = solve_cluster(cluster, mf, method="CCSD", options={"conv_tol": 1e-8})
    assert result.converged
    assert result.t1 is not None
    assert result.t2 is not None

    # 验证 t1 形状
    t1a, t1b = result.t1
    nocca, noccb = cluster.nocc
    assert t1a.shape == (nocca, cluster.norb - nocca), (
        f"t1a shape {t1a.shape} != ({nocca}, {cluster.norb - nocca})"
    )
    assert t1b.shape == (noccb, cluster.norb - noccb), (
        f"t1b shape {t1b.shape} != ({noccb}, {cluster.norb - noccb})"
    )

    # 验证 t2 形状
    t2aa, t2ab, t2bb = result.t2
    assert t2aa.shape == (nocca, nocca, cluster.norb - nocca, cluster.norb - nocca)
    assert t2ab.shape == (nocca, noccb, cluster.norb - nocca, cluster.norb - noccb)
    assert t2bb.shape == (noccb, noccb, cluster.norb - noccb, cluster.norb - noccb)

    # 验证 dummy beta 轨道 (index 8) 上的振幅为零
    dummy_b = list(cluster.dummy_orbitals[1])  # (8,)
    assert dummy_b == [8]
    # t1b: dummy 是 virtual index = 8 - noccb (物理 virtual 末尾之后)
    # 在补齐后的 t1b 中，dummy virtual 对应的列应该全部为零
    # 由于 noccb=4, norb=9, nvirb=5, 物理 nvirb=4, dummy 占 index 4 (即第5列)
    dummy_vir_col_b = cluster.norb - noccb - 1  # 最后一列
    np.testing.assert_allclose(t1b[:, dummy_vir_col_b], 0.0, atol=1e-15, rtol=0,
                               err_msg="t1b dummy virtual column must be zero")
    np.testing.assert_allclose(t2ab[:, :, :, dummy_vir_col_b], 0.0, atol=1e-15, rtol=0,
                               err_msg="t2ab dummy beta virtual column must be zero")
    np.testing.assert_allclose(t2bb[:, :, :, dummy_vir_col_b], 0.0, atol=1e-15, rtol=0,
                               err_msg="t2bb dummy beta virtual column must be zero")
    np.testing.assert_allclose(t2bb[:, :, dummy_vir_col_b, :], 0.0, atol=1e-15, rtol=0,
                               err_msg="t2bb dummy beta virtual row must be zero")

    # 验证 l1/l2 同样补齐正确
    assert result.l1 is not None
    l1a, l1b = result.l1
    assert l1a.shape == t1a.shape
    assert l1b.shape == t1b.shape

    # 验证 RDM1 在 dummy 轨道上为零
    np.testing.assert_allclose(result.rdm1[1][8], 0.0, atol=1e-12, rtol=0)
    np.testing.assert_allclose(result.rdm1[1][:, 8], 0.0, atol=1e-12, rtol=0)


def test_pad_matrix_unit():
    """直接测试 _pad_matrix 在典型不对称场景下的行为。"""
    # 模拟 alpha 有 3 物理 virtual + 2 dummy virtual 的情况
    # 物理 t1a 形状: (nocc, 3), 补齐到 (nocc, 5)
    t1_physical = np.ones((2, 3))
    result = _pad_matrix(t1_physical, (2, 5))
    assert result.shape == (2, 5)
    np.testing.assert_array_equal(result[:, :3], t1_physical)
    np.testing.assert_array_equal(result[:, 3:], np.zeros((2, 2)))

    # t2 测试: 物理 (2,2,3,3) → (2,2,5,5)
    t2_physical = np.ones((2, 2, 3, 3))
    result = _pad_matrix(t2_physical, (2, 2, 5, 5))
    assert result.shape == (2, 2, 5, 5)
    np.testing.assert_array_equal(result[:, :, :3, :3], t2_physical)
    np.testing.assert_array_equal(result[:, :, 3:, :], np.zeros((2, 2, 2, 5)))
    np.testing.assert_array_equal(result[:, :, :, 3:], np.zeros((2, 2, 5, 2)))


def test_pad_uccsd_amplitudes_preserves_physical_block():
    """验证补齐不改变原始物理块的数值。"""
    # 模拟 UCCSD 返回的物理空间振幅
    physical_t1 = (np.full((2, 3), 1.5), np.full((3, 4), 2.5))
    physical_t2 = (
        np.full((2, 2, 3, 3), 0.1),
        np.full((2, 3, 3, 4), 0.2),
        np.full((3, 3, 4, 4), 0.3),
    )

    # 模拟 cluster: nocc=(2,3), norb=6
    # 物理: alpha (2+3=5), beta (3+4=7) — 但 norb=max=7...
    # 等等，physical_t2[2] 是 (3,3,4,4) 对应 bb: nocc=3, nvir=4, norb_b=7
    # 但是我们传入 norb=7，所以 nvira = 7-2 = 5, nvirb = 7-3 = 4
    # t1a: (2, 3) → (2, 5) 补 2 列
    # t1b: (3, 4) → (3, 4) 不需要补
    # t2aa: (2,2,3,3) → (2,2,5,5) 补行列
    # t2ab: (2,3,3,4) → (2,3,5,4) 补 alpha virtual 列
    # t2bb: (3,3,4,4) → (3,3,4,4) 不需要补

    class MockCluster:
        nocc = (2, 3)
        norb = 7

    t1_padded, t2_padded = _pad_uccsd_amplitudes(MockCluster, physical_t1, physical_t2)

    # t1a: physical 部分不变
    np.testing.assert_array_equal(t1_padded[0][:, :3], physical_t1[0])
    np.testing.assert_array_equal(t1_padded[1], physical_t1[1])

    # t2aa: physical 部分不变
    np.testing.assert_array_equal(t2_padded[0][:, :, :3, :3], physical_t2[0])
    # t2ab: physical 部分不变
    np.testing.assert_array_equal(t2_padded[1][:, :, :3, :4], physical_t2[1])
    # t2bb: 不变
    np.testing.assert_array_equal(t2_padded[2], physical_t2[2])


# ---------------------------------------------------------------------------
# 测试 2: MP2 bath 触发 dummy 的完整 EWF→LUCJ→SQD 流程
# ---------------------------------------------------------------------------

def test_mp2_bath_dummy_ewf_lucj_sqd_end_to_end(oh_uhf_631g):
    """OH/6-31G + mp2 bath → asymmetric cluster → LUCJ → SQD → compare FCI。"""
    mf = oh_uhf_631g

    emb = EWF(
        mf,
        solver="CCSD",
        bath_options={"bathtype": "mp2", "threshold": 1e-3},
        solver_options={"conv_tol": 1e-8},
    )
    with emb.iao_fragmentation() as fragmentation:
        fragmentation.add_atomic_fragment(0, name="O")  # 仅氧原子，触发不对称 physical_norb
    emb.kernel()

    fragment = emb.result.fragments[0]
    cluster = fragment.cluster
    solver = fragment.solver

    # 确认不对称场景已触发
    assert cluster.physical_norb[0] != cluster.physical_norb[1], (
        f"Expected unequal physical_norb, got {cluster.physical_norb}"
    )
    assert any(len(d) > 0 for d in cluster.dummy_orbitals), (
        f"Expected non-empty dummy orbitals, got {cluster.dummy_orbitals}"
    )
    assert cluster.norb == max(cluster.physical_norb)
    assert solver.converged

    # 验证补齐后的振幅形状
    t1a, t1b = solver.t1
    nocca, noccb = cluster.nocc
    assert t1a.shape == (nocca, cluster.norb - nocca)
    assert t1b.shape == (noccb, cluster.norb - noccb)

    # LUCJ 参数初始化（排除 dummy）
    params = initialize_lucj_parameters_from_ccsd(
        solver.t2,
        t1=solver.t1,
        n_spatial_orbitals=cluster.norb,
        n_layers=1,
        topology="linear",
        optimize=False,
        excluded_orbitals=cluster.dummy_orbitals,
    )

    # 验证参数形状
    assert params["orbital_rotations"].shape == (1, 2, cluster.norb, cluster.norb)
    assert params["diag_coulomb_mats"].shape == (1, 3, cluster.norb, cluster.norb)

    # 验证 dummy 轨道上的库仑耦合已清零
    # 对于 aa 矩阵 (mat=0): 仅 alpha dummy 的行/列需清零
    # 对于 ab 矩阵 (mat=1): alpha dummy 清行, beta dummy 清列
    # 对于 bb 矩阵 (mat=2): 仅 beta dummy 的行/列需清零
    dummy_a, dummy_b = cluster.dummy_orbitals
    diag = params["diag_coulomb_mats"]
    for orb in dummy_a:
        # aa: alpha-alpha, both indices are alpha spatial
        np.testing.assert_allclose(diag[0, 0, orb, :], 0.0, atol=1e-15, rtol=0)
        np.testing.assert_allclose(diag[0, 0, :, orb], 0.0, atol=1e-15, rtol=0)
        # ab: alpha rows (p index is alpha)
        np.testing.assert_allclose(diag[0, 1, orb, :], 0.0, atol=1e-15, rtol=0)
    for orb in dummy_b:
        # ab: beta cols (q index is beta)
        np.testing.assert_allclose(diag[0, 1, :, orb], 0.0, atol=1e-15, rtol=0)
        # bb: beta-beta, both indices are beta spatial
        np.testing.assert_allclose(diag[0, 2, orb, :], 0.0, atol=1e-15, rtol=0)
        np.testing.assert_allclose(diag[0, 2, :, orb], 0.0, atol=1e-15, rtol=0)

    # LUCJ 线路
    circuit = LUCJ(
        cluster.norb,
        cluster.nelec,
        1,
        "linear",
        excluded_orbitals=cluster.dummy_orbitals,
    ).get_circuit(params, with_final_orbital_rotation=True)

    # 状态向量采样
    probs = np.asarray(StatevectorEngine().probability(circuit), dtype=float).reshape(-1)
    sample_idx = int(np.argmax(probs))
    raw = "".join(
        "1" if (sample_idx >> (circuit.num_qubits - 1 - qb)) & 1 else "0"
        for qb in range(circuit.num_qubits)
    )
    sqd_sample = reverse_bitstring_halves(raw)

    # 验证 dominant 样本的粒子数和 dummy 占据
    assert sqd_sample[:cluster.norb].count("1") == cluster.nelec[0]
    assert sqd_sample[cluster.norb:].count("1") == cluster.nelec[1]
    for spin_idx, excluded in enumerate(cluster.dummy_orbitals):
        offset = spin_idx * cluster.norb
        for orb in excluded:
            assert sqd_sample[offset + cluster.norb - 1 - orb] == "0", (
                f"Dummy orbital {orb} (spin {spin_idx}) is occupied in dominant sample"
            )

    # SQD: 完整 determinant 池对角化，对比 direct_uhf FCI
    full_strings = tuple(
        [int(v) for v in cistring.make_strings(range(cluster.norb), ec)]
        for ec in cluster.nelec
    )

    result = run_sqd_fermion(
        cluster.h_eff,
        cluster.eri,
        {sqd_sample: 1},
        samples_per_batch=1,
        norb=cluster.norb,
        nelec=cluster.nelec,
        num_batches=1,
        max_iterations=1,
        symmetrize_spin=False,
        include_configurations=full_strings,
        excluded_orbitals=cluster.dummy_orbitals,
        seed=7,
    )

    # 基准: direct_uhf FCI
    direct_energy, _ = fci.direct_uhf.kernel(
        cluster.h_eff,
        cluster.eri,
        cluster.norb,
        cluster.nelec,
        tol=1e-12,
    )

    np.testing.assert_allclose(result.energy, direct_energy, atol=1e-8, rtol=0,
                               err_msg="SQD energy with dummy orbitals must match direct FCI")

    # RDM 迹检查
    assert result.rdm1s is not None
    for spin_idx, (dm1, ne) in enumerate(zip(result.rdm1s, cluster.nelec)):
        np.testing.assert_allclose(np.trace(dm1), ne, atol=1e-9, rtol=0,
                                   err_msg=f"RDM1 trace spin {spin_idx} incorrect")

    # Dummy 占据必须严格为零
    for spin_idx, excluded in enumerate(cluster.dummy_orbitals):
        if excluded:
            dm_block = result.rdm1s[spin_idx][np.ix_(list(excluded), list(excluded))]
            np.testing.assert_allclose(dm_block, 0.0, atol=1e-12, rtol=0,
                                       err_msg=f"Dummy occupation spin {spin_idx} not zero")

    # 自旋平方 — 预期接近 pure doublet，但因单原子 UHF fragment 的自旋
    # 污染 (IAO 分片不完整，见 RuntimeWarning)，允许 0.01 的容差。
    s2 = result.sci_state.spin_square(cluster.spin_orbital_overlap)
    expected_s2 = 0.75  # doublet
    np.testing.assert_allclose(s2, expected_s2, atol=1e-2, rtol=0,
                               err_msg=f"<S^2>={s2} deviates too far from expected {expected_s2}")


# ---------------------------------------------------------------------------
# 测试 3: 非对称 cluster + FCI solver 的 dummy 处理
# ---------------------------------------------------------------------------

def test_fci_solver_with_dummy_orbitals(asymmetric_cluster, oh_uhf_631g):
    """FCI 求解器在存在 dummy 轨道时应给出正确的能量和 RDM。"""
    cluster = asymmetric_cluster
    mf = oh_uhf_631g

    result = solve_cluster(cluster, mf, method="FCI")
    assert result.converged
    assert result.rdm1 is not None

    # RDM1 迹
    traces = tuple(np.trace(np.asarray(dm)) for dm in result.rdm1)
    np.testing.assert_allclose(traces, cluster.nelec, atol=1e-9, rtol=0)

    # dummy 轨道占据为零
    np.testing.assert_allclose(np.asarray(result.rdm1[1])[8], 0.0, atol=1e-12, rtol=0)
    np.testing.assert_allclose(np.asarray(result.rdm1[1])[:, 8], 0.0, atol=1e-12, rtol=0)

    # 与 direct_uhf 对比
    direct_energy, _ = fci.direct_uhf.kernel(
        cluster.h_eff,
        cluster.eri,
        cluster.norb,
        cluster.nelec,
        tol=1e-12,
    )
    np.testing.assert_allclose(result.energy, direct_energy, atol=1e-10, rtol=0)


# ---------------------------------------------------------------------------
# 测试 4: ext-SQD 开壳层验证
# ---------------------------------------------------------------------------

def test_ext_sqd_open_shell_energy_with_dummy(oh_uhf_631g):
    """ext-SQD 在开壳层 + dummy 的场景下，不破坏粒子数并保持 dummy 为零占据。"""
    mf = oh_uhf_631g

    emb = EWF(
        mf,
        solver="CCSD",
        bath_options={"bathtype": "mp2", "threshold": 1e-3},
        solver_options={"conv_tol": 1e-8},
    )
    with emb.iao_fragmentation() as fragmentation:
        fragmentation.add_atomic_fragment(0, name="O")
    emb.kernel()

    fragment = emb.result.fragments[0]
    cluster = fragment.cluster

    # 生成 LUCJ 样本
    params = initialize_lucj_parameters_from_ccsd(
        fragment.solver.t2,
        t1=fragment.solver.t1,
        n_spatial_orbitals=cluster.norb,
        n_layers=1,
        topology="linear",
        optimize=False,
        excluded_orbitals=cluster.dummy_orbitals,
    )
    circuit = LUCJ(
        cluster.norb,
        cluster.nelec,
        1,
        "linear",
        excluded_orbitals=cluster.dummy_orbitals,
    ).get_circuit(params, with_final_orbital_rotation=True)

    probs = np.asarray(StatevectorEngine().probability(circuit), dtype=float).reshape(-1)

    # 取所有非零概率样本作为 counts
    counts = {}
    for idx in np.flatnonzero(probs > 1e-14):
        raw = "".join(
            "1" if (idx >> (circuit.num_qubits - 1 - qb)) & 1 else "0"
            for qb in range(circuit.num_qubits)
        )
        counts[reverse_bitstring_halves(raw)] = float(probs[idx])

    # FCI 基准
    full_strings = tuple(
        [int(v) for v in cistring.make_strings(range(cluster.norb), ec)]
        for ec in cluster.nelec
    )

    # 运行普通 SQD
    result_sqd = run_sqd_fermion(
        cluster.h_eff,
        cluster.eri,
        counts,
        samples_per_batch=300,
        norb=cluster.norb,
        nelec=cluster.nelec,
        num_batches=1,
        max_iterations=5,
        symmetrize_spin=False,
        max_dim=20,
        include_configurations=full_strings,
        excluded_orbitals=cluster.dummy_orbitals,
        seed=42,
        ext_sqd=False,
    )

    # 运行 ext-SQD
    result_ext = run_sqd_fermion(
        cluster.h_eff,
        cluster.eri,
        counts,
        samples_per_batch=300,
        norb=cluster.norb,
        nelec=cluster.nelec,
        num_batches=1,
        max_iterations=5,
        symmetrize_spin=False,
        max_dim=20,
        include_configurations=full_strings,
        excluded_orbitals=cluster.dummy_orbitals,
        seed=42,
        ext_sqd=True,
    )

    # ext-SQD 能量应该不差于普通 SQD
    assert result_ext.energy <= result_sqd.energy + 1e-10, (
        f"ext-SQD energy {result_ext.energy} should not be worse than SQD {result_sqd.energy}"
    )

    # RDM 迹检查
    for spin_idx, (dm1, ne) in enumerate(
        zip(result_ext.rdm1s, cluster.nelec, strict=True)
    ):
        np.testing.assert_allclose(np.trace(dm1), ne, atol=1e-9, rtol=0,
                                   err_msg=f"ext-SQD RDM1 trace spin {spin_idx} incorrect")

    # ext-SQD 不应占据 dummy 轨道
    for spin_idx, excluded in enumerate(cluster.dummy_orbitals):
        if excluded:
            dm_block = result_ext.rdm1s[spin_idx][np.ix_(list(excluded), list(excluded))]
            np.testing.assert_allclose(dm_block, 0.0, atol=1e-12, rtol=0,
                                       err_msg=f"ext-SQD dummy occupation spin {spin_idx} not zero")

    # ext-SQD 扩展后的 CI 空间应至少包含原始空间
    assert len(result_ext.sci_state.ci_strs_a) >= len(result_sqd.sci_state.ci_strs_a), (
        "ext-SQD should have at least as many alpha strings as SQD"
    )


# ---------------------------------------------------------------------------
# 测试 5: ROHF→UHF → MP2 bath → SQD 完整链路
# ---------------------------------------------------------------------------

def test_rohf_to_uhf_mp2_bath_sqd_end_to_end():
    """ROHF→UHF 转换后，经过 mp2 bath → SQD 仍应与 FCI 一致。"""
    mol = gto.M(
        atom="O 0 0 0; H 0 0 1.0",
        basis="sto-3g",
        spin=1,
        verbose=0,
    )
    mf_rohf = scf.ROHF(mol).run()

    import warnings
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        emb = EWF(
            mf_rohf,
            solver="CCSD",
            bath_options={"bathtype": "mp2", "threshold": 1e-3},
            solver_options={"conv_tol": 1e-8},
        )
        with emb.iao_fragmentation() as fragmentation:
            fragmentation.add_atomic_fragment([0, 1], name="OH")
        emb.kernel()

    # 确认 ROHF 转换警告已发出
    rohf_warnings = [x for x in w if "ROHF" in str(x.message)]
    assert len(rohf_warnings) >= 1, "ROHF→UHF conversion warning must be emitted"

    fragment = emb.result.fragments[0]
    cluster = fragment.cluster
    solver = fragment.solver
    assert cluster.is_unrestricted
    assert solver.converged

    # LUCJ + SQD
    params = initialize_lucj_parameters_from_ccsd(
        solver.t2,
        t1=solver.t1,
        n_spatial_orbitals=cluster.norb,
        n_layers=1,
        topology="linear",
        optimize=False,
        excluded_orbitals=cluster.dummy_orbitals,
    )
    circuit = LUCJ(
        cluster.norb,
        cluster.nelec,
        1,
        "linear",
        excluded_orbitals=cluster.dummy_orbitals,
    ).get_circuit(params, with_final_orbital_rotation=True)

    probs = np.asarray(StatevectorEngine().probability(circuit), dtype=float).reshape(-1)
    idx = int(np.argmax(probs))
    raw = "".join(
        "1" if (idx >> (circuit.num_qubits - 1 - qb)) & 1 else "0"
        for qb in range(circuit.num_qubits)
    )
    sqd_sample = reverse_bitstring_halves(raw)

    full_strings = tuple(
        [int(v) for v in cistring.make_strings(range(cluster.norb), ec)]
        for ec in cluster.nelec
    )
    result = run_sqd_fermion(
        cluster.h_eff,
        cluster.eri,
        {sqd_sample: 1},
        samples_per_batch=1,
        norb=cluster.norb,
        nelec=cluster.nelec,
        num_batches=1,
        max_iterations=1,
        symmetrize_spin=False,
        include_configurations=full_strings,
        excluded_orbitals=cluster.dummy_orbitals,
        seed=7,
    )

    direct_energy, _ = fci.direct_uhf.kernel(
        cluster.h_eff,
        cluster.eri,
        cluster.norb,
        cluster.nelec,
        tol=1e-12,
    )
    np.testing.assert_allclose(result.energy, direct_energy, atol=1e-8, rtol=0,
                               err_msg="ROHF→UHF→EWF→LUCJ→SQD energy must match FCI")
    np.testing.assert_allclose(
        result.sci_state.spin_square(cluster.spin_orbital_overlap),
        0.75, atol=1e-4, rtol=0,
        err_msg="ROHF→UHF <S^2> must be 0.75 (pure doublet)"
    )
