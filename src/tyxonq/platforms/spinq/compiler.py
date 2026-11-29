"""SpinQ 平台编译器：核心 IR 编译后直译为 SpinQit native 可执行对象。"""

from __future__ import annotations

from typing import Any, Dict, TYPE_CHECKING, cast

from ..compilation import CompiledProgram, LayoutSpec, MeasurementSpec
from .lowering import to_spinq_exe

if TYPE_CHECKING:
    from ...core.ir import Circuit
    from ...devices import DeviceRule
    from ...compiler.gate_compiler import DecomposeSpec, RoutingSpec

_SUPPORTED_OUTPUTS = ("spinq", "spinq_exe", "native", "object")


class SpinQCompiler:
    """TyxonQ IR → 核心编译 IR → SpinQit native executable。"""

    name = "spinq"
    default_output = "spinq"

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
        """Resolve topology and layout without leaking credentials into the program."""

        import warnings

        opts = dict(options)
        option_rule = opts.pop("device_rule", None)
        rule = device_rule if device_rule is not None else option_rule
        rule = {} if rule is None else rule
        opts.pop("route", None)
        runtime = runtime_options if isinstance(runtime_options, dict) else {}
        if device and not rule.get("coupling_map"):
            from ...devices.hardware.topology import get_device_rule

            topology_opts = {
                key: runtime[key] for key in ("username", "keyfile", "host")
                if runtime.get(key) is not None
            }
            try:
                discovered = get_device_rule(
                    self.name, device, token=runtime.get("token"), **topology_opts
                )
            except Exception as exc:
                warnings.warn(
                    f"spinq::{device} 拓扑发现失败（{exc}）；跳过路由，按原生直译提交。",
                    RuntimeWarning,
                    stacklevel=2,
                )
                discovered = {}
            if discovered:
                rule.update(discovered)
        route = bool(rule.get("coupling_map"))
        optimization = opts.pop("spinq_optimization_level", None)
        if optimization is None:
            optimization = runtime.pop("spinq_optimization_level", None)
        if optimization is not None:
            opts["spinq_optimization_level"] = optimization
        physical = opts.pop("physical_qubits", None)
        runtime_physical = runtime.pop("physical_qubits", None)
        if physical is None:
            physical = runtime_physical
        if physical is not None:
            opts["physical_qubits"] = [int(q) for q in physical]
            rule.setdefault("initial_layout", [int(q) for q in physical])
        from .topology import supports_runtime_layout

        opts.setdefault("spinq_runtime_layout", supports_runtime_layout(device))
        return {"options": opts, "route": route, "device_rule": rule, "output": self.default_output}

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
        output = str(opts.pop("output", "spinq")).lower()
        if output not in _SUPPORTED_OUTPUTS:
            raise ValueError("SpinQ 编译器只支持 output='spinq'（native 可执行对象）。")
        physical_qubits = opts.pop("physical_qubits", None)
        runtime_layout = bool(opts.pop("spinq_runtime_layout", False))
        native_optimization_level = int(opts.pop("spinq_optimization_level", 0))

        # 第一层公共 IR 编译与第二层硬件感知 pass 统一由设备无关核心提供；
        # 本平台只选择目标参数、消费路由结果并完成原生 lowering。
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

        mapping = physical_qubits
        if mapping is None and isinstance(device_rule, dict):
            mapping = device_rule.get("initial_layout")
        routing = getattr(compiled_ir, "metadata", {}).get("routing") or {}
        executable, native_meta = to_spinq_exe(
            compiled_ir,
            physical_qubits=mapping,
            logical_qubit_map=routing.get("final_layout"),
            apply_physical_mapping=not runtime_layout,
            optimization_level=native_optimization_level,
        )

        core_meta = core_result.get("metadata", {}) or {}
        metadata = {
            "output": "spinq",
            "conversion": "core_compile_then_ir_to_spinqit_native",
            "core_steps": core_meta.get("steps"),
            "dialect_steps": ["spinq_native_lowering"],
            "core": core_meta,
            "routing": routing or None,
            **native_meta,
        }
        final_layout = routing.get("final_layout") or ()
        if not isinstance(final_layout, (list, tuple)) or any(not isinstance(q, int) for q in final_layout):
            final_layout = ()
        measurement_map = tuple(
            (int(item["logical_qubit"]), int(item["classical_bit"]))
            for item in native_meta.get("measurement_map", [])
        )
        keep_layout = native_meta.get("runtime_keep_layout") or ()
        return CompiledProgram(
            native=executable,
            provider="spinq",
            device=str((device_rule or {}).get("device", "")),
            device_rule=dict(device_rule or {}),
            layout=LayoutSpec(
                stage="runtime" if runtime_layout else "embedded",
                logical_to_physical=tuple(native_meta.get("physical_qubits") or ()),
                runtime_layout=tuple(keep_layout),
                final_layout=tuple(final_layout),
            ),
            measurements=MeasurementSpec(
                qubits=tuple(native_meta.get("measured_logical_qubits") or ()),
                mapping=measurement_map,
                mode="cloud_automatic",
                options={"cloud_measure_qubits": list(native_meta.get("cloud_measure_qubits") or ())},
            ),
            runtime_options={"compile_metadata": dict(metadata)},
            extensions={"routing": routing or {}},
            metadata=metadata,
        )

    def validate(self, program: CompiledProgram) -> None:
        if program.provider != self.name:
            raise ValueError(f"SpinQ 编译器不能校验 {program.provider!r} 程序")
        if program.metadata.get("target") != "spinqit.native.executable":
            raise ValueError("SpinQ 提交需要 SpinQit native executable")


__all__ = ["SpinQCompiler"]
