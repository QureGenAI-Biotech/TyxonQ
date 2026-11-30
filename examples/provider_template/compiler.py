"""Minimal dialect compiler; common algorithms remain in GateCompiler."""

from __future__ import annotations

from typing import Any

from tyxonq.compiler.gate_compiler import GateCompiler
from tyxonq.platforms.compilation import CompiledProgram, MeasurementSpec


class TemplateCompiler:
    name = "template"
    default_output = "template"

    def compile(self, circuit, **options: Any) -> CompiledProgram:
        core_options = dict(options.get("options") or {})
        core_options["output"] = "ir"
        core = GateCompiler().compile(
            circuit,
            decompose=options.get("decompose"),
            route=options.get("route", False),
            device_rule=options.get("device_rule"),
            options=core_options,
        )
        compiled_ir = core["compiled_source"]
        metadata = dict(core.get("metadata") or {})
        metadata.update({
            "target": "template.native",
            "core_steps": list(metadata.get("steps") or []),
            "dialect_steps": ["template_lowering"],
        })
        measured = tuple(
            int(op[1]) for op in compiled_ir.ops
            if isinstance(op, (list, tuple)) and op and op[0] in ("measure", "measure_z")
        )
        return CompiledProgram(
            native={"num_qubits": compiled_ir.num_qubits, "ops": list(compiled_ir.ops)},
            provider=self.name,
            device=str((options.get("device_rule") or {}).get("device", "")),
            device_rule=dict(options.get("device_rule") or {}),
            measurements=MeasurementSpec(qubits=measured),
            metadata=metadata,
        )

    def validate(self, program: CompiledProgram) -> None:
        if program.provider != self.name:
            raise ValueError(f"template compiler cannot validate {program.provider!r}")
        if program.metadata.get("target") != "template.native":
            raise ValueError("template native program required")
