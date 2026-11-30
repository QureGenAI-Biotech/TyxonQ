"""TyxonQ 原生方言：公共 IR 编译与原生输出格式，不包含独立算法实现。"""

from __future__ import annotations

from typing import Any

from ..compilation import CompiledProgram, MeasurementSpec
from ...compiler.gate_compiler import GateCompiler


class TyxonQCompiler(GateCompiler):
    """Delegate common compilation to GateCompiler and package its native output."""

    name = "tyxonq"

    def compile(self, circuit: Any, **options: Any) -> CompiledProgram:
        result = super().compile(circuit, **options)
        native = result["compiled_source"]
        metadata = dict(result.get("metadata") or {})
        metadata["dialect_steps"] = ["tyxonq_native_output"]
        measured = tuple(
            int(op[1]) for op in getattr(native, "ops", ())
            if isinstance(op, (list, tuple)) and op and op[0] in ("measure", "measure_z")
        )
        device_rule = dict(options.get("device_rule") or {})
        return CompiledProgram(
            native=native,
            provider=self.name,
            device=str(device_rule.get("device", "")),
            device_rule=device_rule,
            measurements=MeasurementSpec(qubits=measured),
            extensions={"public_circuit": result.get("circuit", circuit)},
            metadata=metadata,
        )

    def validate(self, program: CompiledProgram) -> None:
        if program.provider != self.name:
            raise ValueError(f"TyxonQ 编译器不能校验 {program.provider!r} 程序")


__all__ = ["TyxonQCompiler", "GateCompiler"]
