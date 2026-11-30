"""Merged subsystem tests; test cases and assertions retain their original semantics."""

import pytest
from tyxonq.platforms.compilation import CompiledProgram, LayoutSpec, LayoutStage, MeasurementSpec
import sys
import types
from tyxonq.platforms.capabilities import ProviderManifest
from tyxonq.platforms import registry
from tyxonq.platforms.compilation import CompiledProgram
from tyxonq.platforms import execution
from tyxonq.devices import base as device_base
from typing import cast
from tyxonq.compiler.gate_compiler import GateCompiler
from tyxonq.core.ir import Circuit
from tyxonq.platforms.capabilities import ProviderCapabilities, ProviderManifest

# Source: test_provider_compilation.py
def test_compiled_program_normalizes_provider_and_metadata():
    program = CompiledProgram(
        native="native",
        provider=" Demo ",
        device="demo::one",
        layout=LayoutSpec(LayoutStage.EMBEDDED, logical_to_physical=(2, 0)),
        measurements=MeasurementSpec(qubits=(0, 1), mode="provider"),
        metadata={"steps": ["dialect"]},
    )

    assert program.provider == "demo"
    assert program.layout.stage is LayoutStage.EMBEDDED
    program.validate()
    with pytest.raises(TypeError):
        program.metadata["steps"] = []


def test_layout_and_measurement_invariants():
    with pytest.raises(ValueError, match="layout mappings"):
        LayoutSpec("none", logical_to_physical=(0,))
    with pytest.raises(ValueError, match="duplicates"):
        LayoutSpec("embedded", logical_to_physical=(1, 1))
    with pytest.raises(ValueError, match="runtime layout"):
        LayoutSpec("runtime")
    with pytest.raises(ValueError, match="non-negative"):
        MeasurementSpec(qubits=(-1,))


def test_provider_measurement_requires_qubits():
    program = CompiledProgram(
        native=object(),
        provider="demo",
        measurements=MeasurementSpec(mode="provider"),
    )
    with pytest.raises(ValueError, match="measurement qubits"):
        program.validate()

# Source: test_provider_registry.py
def test_registry_alias_lazy_load_and_unregister():
    name = "registry_demo"
    module_name = "tests_registry_demo"
    manifest = ProviderManifest(
        name=name,
        module=module_name,
        compiler="Compiler",
        aliases=("registry-alias",),
    )
    registry.register(manifest)
    try:
        assert registry.canonical_name("registry-alias") == name
        assert name not in registry._COMPILERS

        module = types.ModuleType(module_name)

        class Compiler:
            pass

        module.Compiler = Compiler
        sys.modules[module_name] = module
        compiler = registry.get_compiler("registry-alias")
        assert isinstance(compiler, Compiler)
        assert registry.get_compiler(name) is compiler
    finally:
        registry.unregister(name)
        sys.modules.pop(module_name, None)


def test_registry_reports_missing_provider_and_dependency():
    with pytest.raises(ValueError, match="Unsupported provider"):
        registry.get_manifest("does-not-exist")

    name = "missing_dependency_demo"
    registry.register(ProviderManifest(name=name, module="absent_demo_module", compiler="Compiler"))
    try:
        with pytest.raises(ImportError, match=name):
            registry.get_compiler(name)
    finally:
        registry.unregister(name)


def test_registry_rejects_duplicate_registration():
    manifest = next(item for item in registry.manifests() if item.name == "spinq")
    with pytest.raises(ValueError, match="already registered"):
        registry.register(manifest)

# Source: test_provider_execution.py
def test_execution_validates_and_submits_compiled_program(monkeypatch):
    name = "execution_demo"
    module_name = "tests_execution_demo"
    module = types.ModuleType(module_name)

    class Compiler:
        def __init__(self):
            self.validated = False

        def validate(self, program):
            self.validated = True
            program.extensions["validated"]

    module.Compiler = Compiler
    sys.modules[module_name] = module
    registry.register(ProviderManifest(name=name, module=module_name, compiler="Compiler"))
    calls = []

    def fake_run(**options):
        calls.append(options)
        return ["task"]

    monkeypatch.setattr(device_base, "run", fake_run)
    try:
        program = CompiledProgram(
            native="native",
            provider=name,
            device="device",
            runtime_options={"compile_metadata": {"mode": "test"}},
            extensions={"validated": True},
        )
        assert execution.execute(program, shots=7, token="secret") == ["task"]
        assert registry.get_compiler(name).validated is True
        assert calls == [{
            "provider": name,
            "device": "device",
            "source": "native",
            "shots": 7,
            "compile_metadata": {"mode": "test"},
            "token": "secret",
        }]
    finally:
        registry.unregister(name)
        sys.modules.pop(module_name, None)


def test_query_and_cancel_keep_existing_task_contract(monkeypatch):
    task = object()
    monkeypatch.setattr(device_base, "get_task_details", lambda value, **opts: {"task": value, **opts})
    monkeypatch.setattr(device_base, "remove_task", lambda value: ("cancelled", value))
    assert execution.query(task, wait=True)["task"] is task
    assert execution.cancel(task) == ("cancelled", task)

# Source: test_provider_template.py
class _Task:
    def get_result(self, wait=False):
        return {
            "result": {"counts": {"0": 4}},
            "result_meta": {},
            "uni_status": "completed",
            "error": "",
        }


def test_minimal_provider_runs_through_two_layer_compile_and_execution(monkeypatch):
    name = "template_demo"
    module_name = "tests_provider_template"
    module = types.ModuleType(module_name)

    class Compiler:
        name = "template_demo"
        default_output = "demo"

        def compile(self, circuit, **options):
            compile_options = dict(options["options"])
            compile_options["output"] = "ir"
            core = GateCompiler().compile(
                circuit,
                decompose=options["decompose"],
                route=options["route"],
                device_rule=options["device_rule"],
                options=compile_options,
            )
            compiled_ir = cast(Circuit, cast(object, core["compiled_source"]))
            metadata = dict(core["metadata"])
            metadata["target"] = "demo.native"
            metadata["core_steps"] = list(metadata.get("steps") or [])
            metadata["dialect_steps"] = ["demo_lowering"]
            return CompiledProgram(
                native={"ops": list(compiled_ir.ops)},
                provider=name,
                metadata=metadata,
            )

        def validate(self, program):
            assert program.metadata["target"] == "demo.native"

    setattr(module, "Compiler", Compiler)
    sys.modules[module_name] = module
    registry.register(ProviderManifest(
        name=name,
        module=module_name,
        compiler="Compiler",
        aliases=("template-alias",),
        capabilities=ProviderCapabilities(local_compilation=True),
    ))
    submissions = []

    def fake_run(**options):
        submissions.append(options)
        return [_Task()]

    monkeypatch.setattr(device_base, "run", fake_run)
    try:
        circuit = Circuit(1, ops=[("h", 0), ("measure_z", 0)])
        result = circuit.run(provider="template-alias", device="demo::0", shots=4)
        assert result[0]["result"]["counts"] == {"0": 4}
        assert submissions[0]["source"] == {"ops": [("h", 0), ("measure_z", 0)]}
        compiler = registry.get_compiler(name)
        program = circuit._compiled_program
        assert isinstance(program, CompiledProgram)
        assert program.metadata["core_steps"]
        assert program.metadata["dialect_steps"] == ["demo_lowering"]
        assert compiler is not None
        assert getattr(compiler, "name") == name
    finally:
        registry.unregister(name)
        sys.modules.pop(module_name, None)
