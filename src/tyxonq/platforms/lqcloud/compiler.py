"""把 TyxonQ 门线路离线编译为官方 LQCloud QuantumCircuit 对象。

与 guodun 的一等 compile_engine 对称：源方言是 TyxonQ IR，目标方言是 lqcloud SDK 的
QuantumCircuit **对象**（纯对象方言，无 qasm/文本中间层，故 compiled_source 是对象而非字符串）。

R1 起本编译器 **委托 gate_compiler 公用核心**：先由核心完成设备无关的分解
（matchgate/rotations）与路由，得到编译后的 IR，再 1:1 直译为 lqcloud SDK 对象。
如此 matchgate 分解只在核心实现一次（消除交接手册 §4.7“两处重复 matchgate”坑），
lowering 退化为纯翻译（不再自带 2-qubit unitary 分解）。

注意 physical_qubits 的语义差异：
  - guodun 把 physical_qubits 烘焙进 QCIS 文本（Q21/Q28），是编译期参数；
  - lqcloud 的 physical_qubits 是运行期 backend 参数（映射到 SDK 的 initial_layout），
    不烘焙进对象，因此本编译器**不消费** physical_qubits——它继续随 Circuit.run() 流向驱动。
"""

from __future__ import annotations

from collections import Counter
from typing import Any, Dict, TYPE_CHECKING, cast

from ..compilation import CompiledProgram, LayoutSpec, MeasurementSpec
from .lowering import to_lqcloud

if TYPE_CHECKING:
    from ...core.ir import Circuit
    from ...devices import DeviceRule
    from ...compiler.gate_compiler import DecomposeSpec, RoutingSpec


# compiled_source 是 SDK 对象；output 只用于语义标注，接受若干等价别名。
_SUPPORTED_OUTPUTS = ("lqcloud", "lqcloud_circuit", "object")


def _gate_stats(qc: Any) -> Dict[str, int]:
    """统计官方线路对象中的指令名。

    SDK 对象（以及测试替身）都暴露 ``.data``，每项形如 ``(instruction, qubits, clbits)``，
    ``instruction.name`` 即门名。任何异常都退化为空统计，绝不因统计失败阻塞编译。
    """
    data = getattr(qc, "data", None)
    if not data:
        return {}
    try:
        return dict(Counter(str(item[0].name) for item in data))
    except Exception:
        return {}


class LQCloudCompiler:
    """TyxonQ Circuit -> lqcloud.QuantumCircuit 对象（先委托 gate_compiler 核心，再 IR 直译）。"""

    name = "lqcloud"
    default_output = "lqcloud"

    def prepare(
        self,
        circuit: "Circuit",
        *,
        device: str,
        options: Dict[str, Any],
        runtime_options: Dict[str, Any] | None,
        route: Any,
        device_rule: "DeviceRule | None",
    ) -> Dict[str, Any]:
        """Discover target topology and preserve LQCloud's runtime initial_layout."""

        import warnings

        opts = dict(options)
        option_rule = opts.pop("device_rule", None)
        rule = device_rule if device_rule is not None else option_rule
        rule = {} if rule is None else rule
        route = opts.pop("route", route)
        opts.pop("physical_qubits", None)
        runtime = runtime_options if isinstance(runtime_options, dict) else {}
        if device and not rule.get("coupling_map"):
            from ...devices.hardware.topology import get_device_rule

            try:
                discovered = get_device_rule(self.name, device, token=runtime.get("token"))
            except Exception as exc:
                warnings.warn(
                    f"lqcloud::{device} 拓扑发现失败（{exc}）；跳过路由，按直译提交。",
                    RuntimeWarning,
                    stacklevel=2,
                )
                discovered = {}
            if discovered:
                rule.update(discovered)
                route = bool(rule.get("coupling_map"))
        user_layout = runtime.get("physical_qubits")
        if user_layout is not None and not rule.get("initial_layout"):
            rule["initial_layout"] = [int(q) for q in user_layout]
        return {
            "options": opts,
            "route": route,
            "device_rule": rule or None,
            "output": self.default_output,
        }

    def compile(
        self,
        circuit: "Circuit",
        *,
        decompose: "bool | DecomposeSpec" = True,
        route: "bool | RoutingSpec" = False,
        device_rule: "DeviceRule | None" = None,
        options: Dict[str, Any] | None = None,
    ) -> CompiledProgram:
        opts = dict(options or {})
        output = str(opts.get("output", "lqcloud")).lower()
        if output not in _SUPPORTED_OUTPUTS:
            raise ValueError(
                "LQCloud 编译器当前只支持 output='lqcloud'（产物为 SDK 对象）"
            )

        # physical_qubits 是运行期 initial_layout，不烘焙进 SDK 对象。
        opts.pop("physical_qubits", None)
        from ...compiler.gate_compiler import GateCompiler

        core_opts = dict(opts)
        core_opts["output"] = "ir"
        core_result = GateCompiler().compile(
            circuit,
            decompose=decompose,
            route=route,
            device_rule=device_rule,
            options=core_opts,
        )
        compiled_ir = cast("Circuit", cast(object, core_result["compiled_source"]))
        qc = to_lqcloud(compiled_ir)

        core_meta = core_result.get("metadata", {}) or {}
        routing = getattr(compiled_ir, "metadata", {}).get("routing") or {}
        metadata = {
            "output": "lqcloud",
            "target": "lqcloud.QuantumCircuit",
            "num_qubits": int(compiled_ir.num_qubits),
            "gate_stats": _gate_stats(qc),
            "conversion": "core_compile_then_ir_to_lqcloud_object",
            "core_steps": core_meta.get("steps"),
            "dialect_steps": ["lqcloud_object_lowering"],
            "core": core_meta,
            "routing": routing or None,
        }
        initial_layout = tuple((device_rule or {}).get("initial_layout") or ())
        measured = tuple(
            int(op[1]) for op in compiled_ir.ops
            if isinstance(op, (list, tuple)) and op and op[0] in ("measure", "measure_z")
        )
        return CompiledProgram(
            native=qc,
            provider="lqcloud",
            device=str((device_rule or {}).get("device", "")),
            device_rule=dict(device_rule or {}),
            layout=LayoutSpec(
                stage="runtime" if initial_layout else "none",
                logical_to_physical=initial_layout,
                runtime_layout=initial_layout,
            ),
            measurements=MeasurementSpec(qubits=measured),
            runtime_options={"physical_qubits": list(initial_layout)} if initial_layout else {},
            extensions={"routing": routing or {}},
            metadata=metadata,
        )

    def validate(self, program: CompiledProgram) -> None:
        if program.provider != self.name:
            raise ValueError(f"LQCloud 编译器不能校验 {program.provider!r} 程序")
        if program.metadata.get("target") != "lqcloud.QuantumCircuit":
            raise ValueError("LQCloud 提交需要官方 QuantumCircuit 对象")


__all__ = ["LQCloudCompiler"]
