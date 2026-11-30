"""IR ↔ Qiskit 互操作适配器（provider-scoped）。

这些适配器把 TyxonQ IR ``Circuit`` 与 qiskit ``QuantumCircuit`` 双向转换，供以下**调用点**
共享使用（qiskit 只是第三方库、并非硬件平台，故不再放在 ``platforms/`` 下）：

- 路由引擎：``stages/layout/routing.py`` 借 ``qiskit.transpile``（SABRE）做布局布线；
- 电路工具：``core/ir/circuit.py`` 的 ``draw()``/``depth()``；
- qcos 提交：WuYueSDK 的 ``wuyue.plugin.runner.Runner`` 接收 qiskit ``QuantumCircuit``，内部转 QASM2；
- 模拟器驱动：``devices/simulators/driver.py`` 解析 QASM2 字符串回 IR。

其中 ``ir_to_qasm`` 已改为委托**纯 QASM2 exporter**（零 qiskit 依赖），仅 ``qasm_to_ir``
（QASM2 文本 → IR）仍借 qiskit 解析器。
"""

from __future__ import annotations

import re
from typing import Any, Dict, List

try:
    # Optional import: only required when user chooses qiskit interop
    from qiskit import QuantumCircuit, ClassicalRegister  # type: ignore
except Exception:  # pragma: no cover - keep import optional
    QuantumCircuit = None  # type: ignore
    ClassicalRegister = None  # type: ignore

from ....core.ir import Circuit

OP_MAPPING: Dict[str, str] = {
    "h": "h",
    "x": "x",
    "y": "y",
    "z": "z",
    "s": "s",
    "sdg": "sdg",
    "t": "t",
    "tdg": "tdg",
    "rx": "rx",
    "ry": "ry",
    "rz": "rz",
    "cx": "cx",
    "cy": "cy",
    "cz": "cz",
    "swap": "swap",
    "iswap": "iswap",
    "rxx": "rxx",
    "ryy": "ryy",
    "rzz": "rzz",
}


DEFAULT_BASIS_GATES: List[str] = ["cx", "h", "rz", "rx", "cz"]
DEFAULT_OPT_LEVEL: int = 2


def normalize_transpile_options(options: Dict[str, Any] | None) -> Dict[str, Any]:
    norm: Dict[str, Any] = {}
    options = options or {}
    norm.update(options)
    if "opt_level" in norm and "optimization_level" not in norm:
        try:
            norm["optimization_level"] = int(norm.pop("opt_level"))
        except Exception:
            norm.pop("opt_level", None)
    # Fill default basis_gates when missing or empty
    if not norm.get("basis_gates"):
        norm["basis_gates"] = list(DEFAULT_BASIS_GATES)
    norm.setdefault("optimization_level", DEFAULT_OPT_LEVEL)
    return norm


def free_pi(s: str) -> str:
    rs: List[str] = []
    pistr = "3.141592653589793"
    s = s.replace("pi", pistr)
    for r in s.split("\n"):
        inc = re.search(r"\(.*\)", r)
        if inc is None:
            rs.append(r)
        else:
            v = r[inc.start() : inc.end()]
            v = eval(v)  # nosec
            if not isinstance(v, tuple):
                r = r[: inc.start()] + "(" + str(v) + ")" + r[inc.end() :]
            else:
                r = r[: inc.start()] + str(v) + r[inc.end() :]
            rs.append(r)
    return "\n".join(rs)


def comment_qasm(s: str) -> str:
    nslist: List[str] = []
    nslist.append("//circuit begins")
    for line in s.split("\n"):
        nslist.append("//" + line)
    nslist.append("//circuit ends")
    return "\n".join(nslist)


def comment_dict(d: Dict[int, int], name: str = "logical_physical_mapping") -> str:
    nslist: List[str] = []
    nslist.append(f"//{name} begins")
    for k, v in d.items():
        nslist.append("// " + str(k) + " : " + str(v))
    nslist.append(f"//{name} ends")
    return "\n".join(nslist)


def _get_positional_logical_mapping_from_qiskit(qc: Any) -> Dict[int, int]:
    i = 0
    positional_logical_mapping: Dict[int, int] = {}
    for inst in qc.data:
        # Use modern attributes if available to avoid deprecation warnings
        op = getattr(inst, "operation", None)
        qubits = getattr(inst, "qubits", None)
        if op is not None and getattr(op, "name", "") == "measure" and qubits:
            positional_logical_mapping[i] = qc.find_bit(qubits[0]).index
            i += 1
        elif isinstance(inst, (list, tuple)) and inst and getattr(inst[0], "name", "") == "measure":  # fallback
            positional_logical_mapping[i] = qc.find_bit(inst[1][0]).index
            i += 1
    return positional_logical_mapping


def _get_logical_physical_mapping_from_qiskit(qc_after: Any, qc_before: Any | None = None) -> Dict[int, int]:
    logical_physical_mapping: Dict[int, int] = {}
    for inst in qc_after.data:
        op_after = getattr(inst, "operation", None)
        qubits_after = getattr(inst, "qubits", None)
        clbits_after = getattr(inst, "clbits", None)
        is_measure_after = (getattr(op_after, "name", "") == "measure") if op_after is not None else False
        if is_measure_after or (isinstance(inst, (list, tuple)) and getattr(inst[0], "name", "") == "measure"):
            if qc_before is None:
                cbit = clbits_after[0] if clbits_after else inst[2][0]
                logical_q = qc_after.find_bit(cbit).index
            else:
                for instb in qc_before.data:
                    op_before = getattr(instb, "operation", None)
                    qubits_before = getattr(instb, "qubits", None)
                    clbits_before = getattr(instb, "clbits", None)
                    is_measure_before = (getattr(op_before, "name", "") == "measure") if op_before is not None else False
                    if is_measure_before or (isinstance(instb, (list, tuple)) and getattr(instb[0], "name", "") == "measure"):
                        c_before = clbits_before[0] if clbits_before else instb[2][0]
                        c_after = clbits_after[0] if clbits_after else inst[2][0]
                        if qc_before.find_bit(c_before).index == qc_after.find_bit(c_after).index:
                            q_before = qubits_before[0] if qubits_before else instb[1][0]
                            logical_q = qc_before.find_bit(q_before).index
                            break
            q_after = qubits_after[0] if qubits_after else inst[1][0]
            logical_physical_mapping[logical_q] = qc_after.find_bit(q_after).index
    return logical_physical_mapping


def _add_measure_all_if_none(qc: Any) -> Any:
    for inst in qc.data:
        if inst[0].name == "measure":
            break
    else:
        qc.measure_all()
    return qc


# -------- IR <-> Qiskit adapters (provider-scoped) --------

def to_qiskit(circuit: Circuit, *, add_measures: bool = True) -> Any:
    """Convert IR `Circuit` to a Qiskit `QuantumCircuit`.

    Supports ops: h, x, y, z, s, sdg, t, tdg, rx(theta), ry(theta), rz(theta),
    cx, cy, cz, swap, iswap, rxx(theta), ryy(theta), rzz(theta),
    crx(theta), cry(theta), crz(theta), barrier, measure_z.
    """
    if QuantumCircuit is None:
        raise RuntimeError("qiskit is not available; please install qiskit to use this provider")
    qc = QuantumCircuit(circuit.num_qubits)

    measure_indices: List[int] = []
    for op in circuit.ops:
        name = op[0]
        if name == "h":
            qc.h(int(op[1]))
        elif name == "x":
            qc.x(int(op[1]))
        elif name == "y":
            qc.y(int(op[1]))
        elif name == "z":
            qc.z(int(op[1]))
        elif name == "s":
            qc.s(int(op[1]))
        elif name == "sdg":
            qc.sdg(int(op[1]))
        elif name == "t":
            qc.t(int(op[1]))
        elif name == "tdg":
            qc.tdg(int(op[1]))
        elif name == "rx":
            qc.rx(float(op[2]), int(op[1]))
        elif name == "ry":
            qc.ry(float(op[2]), int(op[1]))
        elif name == "rz":
            qc.rz(float(op[2]), int(op[1]))
        elif name in ("cx", "cnot"):
            qc.cx(int(op[1]), int(op[2]))
        elif name == "cy":
            qc.cy(int(op[1]), int(op[2]))
        elif name == "cz":
            qc.cz(int(op[1]), int(op[2]))
        elif name == "swap":
            qc.swap(int(op[1]), int(op[2]))
        elif name == "iswap":
            qc.iswap(int(op[1]), int(op[2]))
        elif name == "rxx":
            qc.rxx(float(op[3]), int(op[1]), int(op[2]))
        elif name == "ryy":
            qc.ryy(float(op[3]), int(op[1]), int(op[2]))
        elif name == "rzz":
            qc.rzz(float(op[3]), int(op[1]), int(op[2]))
        elif name in ("crx", "cry", "crz"):
            # 受控旋转：TyxonQ op = (name, control, target, theta)，qiskit 签名 cr?(theta, control, target)。
            # 这些是核心不分解的具名双比特门（对齐 routing._TWO_QUBIT_OPS 与 to_lqcloud 的支持集），
            # qiskit 原生就有 crx/cry/crz，故适配器必须原生承接；否则真机路由（to_qiskit）会在此 raise，
            # 而离线路径（route=False）不经本适配器，导致 UCCSD 的 cry 只在真机暴露。
            getattr(qc, name)(float(op[3]), int(op[1]), int(op[2]))
        elif name == "barrier":
            qubits = [int(q) for q in op[1:]] if len(op) > 1 else list(range(circuit.num_qubits))
            qc.barrier(*qubits)
        elif name == "measure_z":
            measure_indices.append(int(op[1]))
        else:
            raise NotImplementedError(f"Unsupported op for qiskit adapter: {name}")

    if add_measures:
        if measure_indices:
            if ClassicalRegister is None:
                raise RuntimeError("qiskit classical register not available")
            creg = ClassicalRegister(len(measure_indices), 'c')
            qc.add_register(creg)
            for i, q in enumerate(measure_indices):
                qc.measure(q, creg[i])
        else:
            # No explicit measure ops in IR: measure all for execution outputs
            qc.measure_all()
    return qc


def from_qiskit(qc: Any) -> Circuit:
    """Convert a Qiskit `QuantumCircuit` to IR `Circuit`.

    Recognizes: h, x, y, z, s, sdg, t, tdg, rx, ry, rz, cx, cy, cz, swap, iswap,
    rxx, ryy, rzz, crx, cry, crz, measure, barrier.
    """
    _SINGLE_NOPARAM = {"h", "x", "y", "z", "s", "sdg", "t", "tdg"}
    _SINGLE_THETA = {"rx", "ry", "rz"}
    _TWO_NOPARAM = {"cx", "cy", "cz", "swap", "iswap"}
    _TWO_THETA = {"rxx", "ryy", "rzz", "crx", "cry", "crz"}

    ops: List[Any] = []
    for inst in getattr(qc, "data", []):
        op = getattr(inst, "operation", None)
        qubits = getattr(inst, "qubits", None)
        params = getattr(op, "params", []) if op is not None else []
        name = getattr(op, "name", None) if op is not None else None

        # fallback older tuple format
        if op is None and isinstance(inst, (list, tuple)) and inst:
            op = inst[0]
            name = getattr(op, "name", None)
            qubits = inst[1]
            params = getattr(op, "params", [])

        if name in _SINGLE_NOPARAM:
            ops.append((name, int(qc.find_bit(qubits[0]).index)))
        elif name in _SINGLE_THETA:
            theta = float(params[0]) if params else 0.0
            ops.append((name, int(qc.find_bit(qubits[0]).index), theta))
        elif name in _TWO_NOPARAM:
            c = int(qc.find_bit(qubits[0]).index)
            t = int(qc.find_bit(qubits[1]).index)
            ops.append((name, c, t))
        elif name in _TWO_THETA:
            theta = float(params[0]) if params else 0.0
            c = int(qc.find_bit(qubits[0]).index)
            t = int(qc.find_bit(qubits[1]).index)
            ops.append((name, c, t, theta))
        elif name == "measure":
            q = int(qc.find_bit(qubits[0]).index)
            ops.append(("measure_z", q))
        elif name == "barrier":
            # Non-unitary barrier: ignore for IR ops; layout/scheduling info not preserved here
            continue
        else:
            raise NotImplementedError(f"Unsupported qiskit op in adapter: {name}")

    return Circuit(num_qubits=qc.num_qubits, ops=ops)


# -------- OpenQASM adapters --------

def qasm_to_ir(qasm_str: str) -> Circuit:
    """Parse OpenQASM 2 string to IR `Circuit` using Qiskit if available."""
    if QuantumCircuit is None:
        raise RuntimeError("qiskit is not available; please install qiskit to use this provider")
    try:
        from qiskit.qasm2 import loads  # type: ignore

        qc = loads(qasm_str)
    except Exception:
        qc = QuantumCircuit.from_qasm_str(qasm_str)  # type: ignore[attr-defined]
    return from_qiskit(qc)


def ir_to_qasm(circuit: Circuit) -> str:
    """Serialize IR `Circuit` to OpenQASM 2 string.

    直接委托纯 ``GateQASM2Exporter``（零 qiskit 依赖），不再经 qiskit 对象中转。
    """
    from ..exporters.gate_qasm2_exporter import GateQASM2Exporter

    return GateQASM2Exporter().export(circuit)


# -------- 兼容别名（历史命名） --------

ir_to_qiskit = to_qiskit
qiskit_to_ir = from_qiskit


__all__ = [
    "OP_MAPPING",
    "DEFAULT_BASIS_GATES",
    "DEFAULT_OPT_LEVEL",
    "normalize_transpile_options",
    "free_pi",
    "comment_qasm",
    "comment_dict",
    "to_qiskit",
    "from_qiskit",
    "ir_to_qiskit",
    "qiskit_to_ir",
    "qasm_to_ir",
    "ir_to_qasm",
]
