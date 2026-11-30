"""Merged subsystem tests; test cases and assertions retain their original semantics."""

from __future__ import annotations

import pytest
import tyxonq as tq
from tyxonq.compiler import api as compiler_api
from tyxonq.platforms.spinq import compiler as spinq_compiler
import runpy
import sys
from pathlib import Path
from types import SimpleNamespace
from tyxonq.platforms.spinq import lowering
from tyxonq.platforms.spinq import topology
from tyxonq.devices.hardware import topology as device_topology
from tyxonq.platforms.spinq import driver
from tyxonq.core.ir import Circuit
from tyxonq.core.ir import circuit as circuit_mod
from tyxonq.devices import base as device_base
from tyxonq.platforms.compilation import CompiledProgram
from tyxonq.platforms.spinq import SpinQCompiler
import json
import math
from tyxonq.platforms.spinq.waveform_adapter import native_pulse_fields, program_to_spinqlab_parameters, spinqlab_parameters_from_jsonable, spinqlab_parameters_to_jsonable, validate_spinqlab_parameters
from tyxonq.core.ir.pulse import PulseProgram

# Source: test_spinq_compiler.py
@pytest.fixture
def capture_lowering(monkeypatch):
    calls = []

    def fake_to_exe(circuit, **kwargs):
        calls.append((circuit, kwargs))
        return "NATIVE_EXE", {
            "target": "spinqit.native.executable",
            "physical_qubits": kwargs.get("physical_qubits") or list(range(circuit.num_qubits)),
            "gate_stats": {"H": 1, "CX": 1},
        }

    monkeypatch.setattr(spinq_compiler, "to_spinq_exe", fake_to_exe)
    return calls


def test_compiler_delegates_core_then_native_lowering(capture_lowering):
    circuit = tq.Circuit(2).h(0).cx(0, 1).measure_z(0).measure_z(1)
    result = compiler_api.compile(circuit, platform="spinq", output="spinq")

    assert result["compiled_source"] == "NATIVE_EXE"
    assert result["metadata"]["conversion"] == "core_compile_then_ir_to_spinqit_native"
    assert result["metadata"]["core_steps"]
    assert capture_lowering[0][1]["optimization_level"] == 0
    assert circuit._compiled_source == "NATIVE_EXE"


def test_compiler_uses_no_qiskit_or_qasm_interop(capture_lowering, monkeypatch):
    from tyxonq.compiler.gate_compiler.interop import qiskit_interop

    def forbidden(*args, **kwargs):
        raise AssertionError("SpinQ 主链路不应调用 Qiskit/QASM 互操作")

    monkeypatch.setattr(qiskit_interop, "to_qiskit", forbidden)
    circuit = tq.Circuit(2).h(0).cx(0, 1).measure_z(0).measure_z(1)
    result = compiler_api.compile(circuit, platform="spinq", output="spinq")
    assert result["metadata"]["target"] == "spinqit.native.executable"


def test_compiler_forwards_layout_and_native_optimization(capture_lowering):
    circuit = tq.Circuit(2).cx(0, 1).measure_z(0).measure_z(1)
    compiler_api.compile(
        circuit,
        platform="spinq",
        output="spinq",
        options={"physical_qubits": [3, 1], "spinq_optimization_level": 2},
    )
    assert capture_lowering[0][1]["physical_qubits"] == [3, 1]
    assert capture_lowering[0][1]["optimization_level"] == 2


def test_runtime_layout_is_not_baked_into_native_lowering(capture_lowering):
    circuit = tq.Circuit(2).cx(0, 1).measure_z(0).measure_z(1)
    compiler_api.compile(
        circuit,
        platform="spinq",
        output="spinq",
        options={"physical_qubits": [15, 24], "spinq_runtime_layout": True},
    )
    assert capture_lowering[0][1]["physical_qubits"] == [15, 24]
    assert capture_lowering[0][1]["apply_physical_mapping"] is False


def test_routed_layout_and_measurement_order_flow_into_native_lowering(capture_lowering):
    circuit = tq.Circuit(3).cx(0, 2).measure_z(0).measure_z(2)
    device_rule = {
        "coupling_map": [[10, 11], [11, 10], [11, 12], [12, 11]],
        "num_qubits": 13,
        "initial_layout": [10, 11, 12],
    }
    result = compiler_api.compile(
        circuit,
        platform="spinq",
        output="spinq",
        route=True,
        device_rule=device_rule,
    )

    routed_ir = capture_lowering[0][0]
    assert capture_lowering[0][1]["physical_qubits"] == [10, 11, 12]
    assert capture_lowering[0][1]["logical_qubit_map"] == [0, 2, 1]
    assert result["metadata"]["routing"]
    measured = [op[1] for op in routed_ir.ops if op[0] == "measure_z"]
    assert measured == [0, 1]
    assert result["metadata"]["routing"]["final_layout"] == [0, 2, 1]
    # 源 IR 不被路由改写；经典位 0/1 仍对应原来的逻辑比特 0/2。
    assert [op[1] for op in circuit.ops if op[0] == "measure_z"] == [0, 2]


def test_invalid_output_is_rejected(capture_lowering):
    circuit = tq.Circuit(1).x(0).measure_z(0)
    with pytest.raises(ValueError, match="output='spinq'"):
        compiler_api.compile(circuit, platform="spinq", output="qasm2")

# Source: test_spinq_lowering.py
class _FakeCircuit:
    def __init__(self):
        self.instructions = []
        self.measurements = []

    def allocateQubits(self, count):
        self.allocated_qubits = count
        self.qubits = list(range(count))
        return self.qubits

    def allocateClbits(self, count):
        self.allocated_clbits = count
        self.clbits = list(range(count))
        return self.clbits

    def __lshift__(self, instruction):
        self.instructions.append(instruction)
        return self

    def measure(self, qubit, clbit):
        self.measurements.append((qubit, clbit))


class _FakeExecutable:
    def __init__(self, circuit, level):
        self.circuit = circuit
        self.level = level


class _FakeNativeCompiler:
    def compile(self, circuit, level):
        return _FakeExecutable(circuit, level)


def _fake_api():
    names = (
        "I H X Y Z S Sd T Td Rx Ry Rz CX CY CZ SWAP CCX CSWAP BARRIER"
    ).split()
    return SimpleNamespace(
        Circuit=_FakeCircuit,
        get_compiler=lambda name: _FakeNativeCompiler(),
        **{name: name for name in names},
    )


@pytest.fixture
def fake_api():
    return _fake_api()


def test_native_gates_measurements_and_compile_time_mapping(fake_api):
    circuit = tq.Circuit(
        3,
        ops=[
            ("h", 0), ("rx", 1, 0.2), ("cx", 0, 2),
            ("rzz", 1, 2, 0.3), ("measure_z", 2), ("measure_z", 0),
        ],
    )
    native, metadata = lowering.to_spinq_circuit(
        circuit, physical_qubits=[2, 0, 1], api=fake_api
    )

    assert native.allocated_qubits == 3
    assert native.allocated_clbits == 0
    assert [item[0] for item in native.instructions] == ["H", "Rx", "CX", "CX", "Rz", "CX"]
    assert native.instructions[0][1] == 2
    assert native.instructions[1][1:] == (0, 0.2)
    assert native.instructions[2][1] == (2, 1)
    assert native.measurements == []
    assert metadata["physical_qubits"] == [2, 0, 1]
    assert metadata["measurement_map"] == [
        {"classical_bit": 0, "ir_qubit": 2, "logical_qubit": 2, "physical_qubit": 1},
        {"classical_bit": 1, "ir_qubit": 0, "logical_qubit": 0, "physical_qubit": 2},
    ]
    assert metadata["mapping_stage"] == "compile_time_lowering"
    assert metadata["bit_order"] == "little_endian"


def test_routed_measurement_metadata_traces_original_logical_qubits(fake_api):
    circuit = tq.Circuit(
        3,
        ops=[("cx", 0, 2), ("measure_z", 0), ("measure_z", 1)],
    )
    _, metadata = lowering.to_spinq_circuit(
        circuit,
        physical_qubits=[10, 11, 12],
        logical_qubit_map=[0, 2, 1],
        api=fake_api,
    )
    assert metadata["measured_qubits"] == [0, 1]
    assert metadata["measured_logical_qubits"] == [0, 2]
    assert [entry["physical_qubit"] for entry in metadata["measurement_map"]] == [10, 11]


def test_runtime_layout_keeps_native_circuit_compact(fake_api):
    circuit = tq.Circuit(
        2, ops=[("cx", 0, 1), ("measure_z", 0), ("measure_z", 1)]
    )
    native, metadata = lowering.to_spinq_circuit(
        circuit,
        physical_qubits=[15, 24],
        apply_physical_mapping=False,
        api=fake_api,
    )
    assert native.allocated_qubits == 2
    assert native.instructions[0][1] == (0, 1)
    assert metadata["physical_qubits"] == [15, 24]
    assert metadata["native_qubits"] == [0, 1]
    assert metadata["cloud_measure_qubits"] == [0, 1]
    assert metadata["runtime_keep_layout"] == [15, 24]
    assert metadata["mapping_stage"] == "runtime_keep_layout"


def test_instruction_measurements_and_barrier(fake_api):
    circuit = tq.Circuit(2).h(0).add_barrier(0, 1).add_measure(1, 0)
    native, metadata = lowering.to_spinq_circuit(circuit, api=fake_api)
    assert native.instructions[0][0] == "H"
    assert native.instructions[1][0] == "BARRIER"
    assert native.measurements == []
    assert metadata["measured_qubits"] == [1, 0]
    assert metadata["cloud_measure_qubits"] == [1, 0]
    assert metadata["measurement_mode"] == "cloud_automatic"


def test_native_exe_uses_native_compiler_only(fake_api):
    circuit = tq.Circuit(2).h(0).cx(0, 1).measure_z(0).measure_z(1)
    executable, metadata = lowering.to_spinq_exe(
        circuit, optimization_level=2, api=fake_api
    )
    assert isinstance(executable, _FakeExecutable)
    assert executable.level == 2
    assert isinstance(executable.circuit, _FakeCircuit)
    assert metadata["target"] == "spinqit.native.executable"


@pytest.mark.parametrize("level", [-1, 4])
def test_invalid_native_optimization_level(fake_api, level):
    circuit = tq.Circuit(1).x(0).measure_z(0)
    with pytest.raises(ValueError, match="optimization_level"):
        lowering.to_spinq_exe(circuit, optimization_level=level, api=fake_api)


def test_missing_measurement_fails(fake_api):
    with pytest.raises(ValueError, match="显式调用"):
        lowering.to_spinq_circuit(tq.Circuit(1).x(0), api=fake_api)


def test_non_terminal_measurement_fails(fake_api):
    circuit = tq.Circuit(1).measure_z(0).x(0)
    with pytest.raises(ValueError, match="线路末尾"):
        lowering.to_spinq_circuit(circuit, api=fake_api)


def test_duplicate_measurement_fails(fake_api):
    circuit = tq.Circuit(1).measure_z(0).measure_z(0)
    with pytest.raises(ValueError, match="重复测量"):
        lowering.to_spinq_circuit(circuit, api=fake_api)


def test_unsupported_gate_and_instruction_fail_loudly(fake_api):
    circuit = tq.Circuit(2).rxx(0, 1, 0.4).measure_z(0).measure_z(1)
    with pytest.raises(NotImplementedError, match="rxx"):
        lowering.to_spinq_circuit(circuit, api=fake_api)
    with pytest.raises(NotImplementedError, match="instruction"):
        lowering.to_spinq_circuit(
            tq.Circuit(1).add_reset(0).add_measure(0), api=fake_api
        )


def test_unitary_requires_core_decomposition(fake_api):
    import numpy as np

    circuit = tq.Circuit(1).unitary(0, matrix=np.eye(2)).measure_z(0)
    with pytest.raises(NotImplementedError, match="核心分解"):
        lowering.to_spinq_circuit(circuit, api=fake_api)


@pytest.mark.parametrize(
    "layout,error",
    [([0], "长度"), ([0, 0], "重复"), ([-1, 0], "负数")],
)
def test_invalid_physical_mapping(fake_api, layout, error):
    circuit = tq.Circuit(2).cx(0, 1).measure_z(0).measure_z(1)
    with pytest.raises(ValueError, match=error):
        lowering.to_spinq_circuit(circuit, physical_qubits=layout, api=fake_api)


def test_example_defaults_to_offline(monkeypatch, capsys):
    monkeypatch.setattr(lowering, "_spinqit_api", _fake_api)
    example = Path(__file__).parents[2] / "examples" / "cloud" / "run_circuit_on_spinq.py"
    monkeypatch.setattr(sys, "argv", [str(example), "--circuit", "bell"])
    runpy.run_path(str(example), run_name="__main__")
    output = capsys.readouterr().out
    assert "core_compile_then_ir_to_spinqit_native" in output
    assert "离线模式完成" in output
    assert "未登录、未查询设备、未提交任务" in output

# Source: test_spinq_topology.py
class _Platform:
    def __init__(self, config=None):
        self.config = config or {}
        self.machine_count = 2

    def available(self):
        return True


class _Backend:
    def __init__(self, platform):
        self.platform = platform

    def get_platform(self, name):
        return self.platform


def test_coupling_map_is_normalized(monkeypatch):
    platform = _Platform({"qubits": 3, "topology": {"coupling_map": [[0, 1], [1, 2]]}})
    monkeypatch.setattr(driver, "_resolve_credentials", lambda opts: {"username": "u", "keyfile": "k", "host": None})
    monkeypatch.setattr(driver, "_create_backend", lambda **kwargs: _Backend(platform))
    rule = topology.get_topology("spinq::triangulum_vp")
    assert rule["coupling_map"] == [[0, 1], [1, 0], [1, 2], [2, 1]]
    assert rule["num_qubits"] == 3
    assert rule["status"] == "active"


def test_official_platform_without_topology_stays_unrouted(monkeypatch):
    monkeypatch.setattr(driver, "_resolve_credentials", lambda opts: {"username": "u", "keyfile": "k", "host": None})
    monkeypatch.setattr(driver, "_create_backend", lambda **kwargs: _Backend(_Platform()))
    rule = topology.get_topology("gemini_vp")
    assert rule["coupling_map"] == []
    assert rule["num_qubits"] == 2
    assert rule["raw"] == {
        "machine_count": 2, "available": True, "active_qubits": None, "display_name": None
    }


def test_real_platform_fields_and_sqc_alias(monkeypatch):
    platform = _Platform()
    platform.max_bitnum = 25
    platform.coupling_map = [[0, 1], [1, 2]]
    platform.active_qubits = [0, 1, 2]
    platform.name = "SQC-25"
    monkeypatch.setattr(driver, "_resolve_credentials", lambda opts: {"username": "u", "keyfile": "k", "host": None})
    monkeypatch.setattr(driver, "_create_backend", lambda **kwargs: _Backend(platform))
    rule = topology.get_topology("SQC-25")
    assert rule["device"] == "sqc_25_vp"
    assert rule["num_qubits"] == 25
    assert rule["coupling_map"] == [[0, 1], [1, 0], [1, 2], [2, 1]]
    assert rule["raw"]["active_qubits"] == [0, 1, 2]


def test_get_device_rule_forwards_spinq_credentials(monkeypatch, tmp_path):
    calls = []

    def fake_fetch(provider, device, token=None, **opts):
        calls.append((provider, device, opts))
        return {"num_qubits": 2, "coupling_map": []}

    monkeypatch.setenv("TYXONQ_TOPOLOGY_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(device_topology, "fetch_topology", fake_fetch)
    device_topology.clear_topology_cache(provider="spinq", disk=False)
    rule = device_topology.get_device_rule(
        "spinq", "gemini_vp", username="user", keyfile="key", host="host", force_refresh=True
    )
    assert calls == [("spinq", "gemini_vp", {"username": "user", "keyfile": "key", "host": "host"})]
    assert rule["coupling_map"] == []

# Source: test_spinq_delegation.py
CM4 = [[a, b] for a in range(4) for b in range(4)
       if a != b and (a, b) not in {(0, 3), (3, 0)}]
OPS = [("h", 0), ("cx", 0, 3), ("measure_z", 0), ("measure_z", 3)]


def _circuit(**kwargs):
    return Circuit(num_qubits=4, ops=list(OPS), **kwargs)


@pytest.fixture
def harness(monkeypatch):
    calls = {"discovered": [], "compile": [], "run": []}

    def fake_get_device_rule(provider, device, token=None, **opts):
        calls["discovered"].append({"provider": provider, "device": device, "opts": opts})
        return {"provider": provider, "device": device, "coupling_map": [list(p) for p in CM4], "num_qubits": 4}

    def fake_compile(compiler, circuit, **kwargs):
        calls["compile"].append({
            "platform": "spinq",
            "output": kwargs["options"].get("output"),
            **kwargs,
        })
        metadata = {"target": "spinqit.native.executable"}
        return CompiledProgram(
            native="SPINQ_EXE",
            provider="spinq",
            runtime_options={"compile_metadata": dict(metadata)},
            metadata=metadata,
        )

    def fake_run(**kwargs):
        calls["run"].append(kwargs)
        return []

    monkeypatch.setattr(device_topology, "get_device_rule", fake_get_device_rule)
    monkeypatch.setattr(SpinQCompiler, "compile", fake_compile)
    monkeypatch.setattr(device_base, "run", fake_run)
    return calls


def test_topology_discovery_enables_core_routing(harness):
    _circuit().run(
        provider="spinq", device="gemini_vp", shots=8,
        username="user", keyfile="key", host="host",
    )
    discovery = harness["discovered"][0]
    assert discovery["provider"] == "spinq"
    assert discovery["opts"] == {"username": "user", "keyfile": "key", "host": "host"}
    kwargs = harness["compile"][0]
    assert kwargs["platform"] == "spinq" and kwargs["output"] == "spinq"
    assert kwargs["route"] is True
    assert kwargs["device_rule"]["coupling_map"] == CM4
    assert harness["run"][0]["source"] == "SPINQ_EXE"
    assert harness["run"][0]["compile_metadata"]["target"] == "spinqit.native.executable"


def test_no_topology_keeps_native_direct_translation(harness, monkeypatch):
    monkeypatch.setattr(device_topology, "get_device_rule", lambda *a, **k: {"coupling_map": []})
    _circuit().run(provider="spinq", device="gemini_vp", shots=8)
    assert harness["compile"][0]["route"] is False
    assert harness["compile"][0]["device_rule"] == {"coupling_map": []}


def test_user_device_rule_skips_discovery(harness):
    supplied = {"coupling_map": [[0, 1], [1, 0]], "num_qubits": 4}
    _circuit(compile_options={"device_rule": supplied}).run(
        provider="spinq", device="gemini_vp", shots=8
    )
    assert harness["discovered"] == []
    assert harness["compile"][0]["route"] is True


def test_discovery_failure_warns_and_still_submits(harness, monkeypatch):
    def boom(*args, **kwargs):
        raise RuntimeError("offline")

    monkeypatch.setattr(device_topology, "get_device_rule", boom)
    with pytest.warns(RuntimeWarning, match="拓扑发现失败"):
        _circuit().run(provider="spinq", device="gemini_vp", shots=8)
    assert harness["compile"][0]["route"] is False
    assert harness["run"][0]["source"] == "SPINQ_EXE"


def test_physical_qubits_are_compile_time_only(harness):
    _circuit().run(
        provider="spinq", device="gemini_vp", shots=8, physical_qubits=[4, 5, 6, 7]
    )
    assert harness["compile"][0]["options"]["physical_qubits"] == [4, 5, 6, 7]
    assert harness["compile"][0]["device_rule"]["initial_layout"] == [4, 5, 6, 7]
    assert "physical_qubits" not in harness["run"][0]


def test_route_and_device_rule_are_not_duplicated_in_options(harness):
    _circuit(compile_options={"route": True, "device_rule": {"coupling_map": CM4}, "spinq_optimization_level": 2}).run(
        provider="spinq", device="gemini_vp", shots=8
    )
    options = harness["compile"][0]["options"]
    assert "route" not in options and "device_rule" not in options
    assert options["spinq_optimization_level"] == 2


def test_runtime_native_optimization_is_a_compile_option(harness):
    _circuit().run(
        provider="spinq", device="gemini_vp", shots=8, spinq_optimization_level=2
    )
    assert harness["compile"][0]["options"]["spinq_optimization_level"] == 2
    assert "spinq_optimization_level" not in harness["run"][0]


def test_sqc25_uses_runtime_layout_by_default(harness):
    _circuit().run(provider="spinq", device="SQC-25", shots=8)
    assert harness["compile"][0]["options"]["spinq_runtime_layout"] is True


def test_triangulum_keeps_compile_time_mapping(harness):
    _circuit().run(provider="spinq", device="Triangulum-pro-1", shots=8)
    assert harness["compile"][0]["options"]["spinq_runtime_layout"] is False


def test_source_ir_is_not_mutated(harness):
    circuit = _circuit()
    before = list(circuit.ops)
    circuit.run(provider="spinq", device="gemini_vp", shots=8)
    assert circuit.ops == before


def test_compile_then_run_preserves_compiled_program_metadata(harness):
    circuit = _circuit().compile(platform="spinq", output="spinq")
    circuit.run(provider="spinq", device="gemini_vp", shots=8)

    assert len(harness["compile"]) == 1
    assert harness["run"][0]["source"] == "SPINQ_EXE"
    assert harness["run"][0]["compile_metadata"]["target"] == "spinqit.native.executable"

# Source: test_spinq_waveform_adapter.py
def test_constant_waveform_maps_to_native_spinqlab_pulse():
    program = PulseProgram(1).constant(0, amp=0.5, duration=80000, phase=math.pi / 2)
    draft = program_to_spinqlab_parameters(program)
    pulse = draft["pulses"][0]
    assert pulse["native"] is True
    assert pulse["width"] == pytest.approx(40.0)
    assert pulse["amplitude"] == pytest.approx(50.0)
    assert pulse["phase"] == pytest.approx(90.0)
    assert native_pulse_fields(pulse) == {
        "path": 0, "phase": 90.0, "amplitude": 50.0, "width": 40.0, "detuning": 0.0
    }
    assert draft["feasibility"]["native_pulse_only"] is True


def test_gaussian_is_sampling_draft_not_native_pulse():
    program = PulseProgram(1).gaussian(0, amp=0.2, duration=64, sigma=16.0)
    draft = program_to_spinqlab_parameters(program)
    pulse = draft["pulses"][0]
    assert pulse["native"] is False
    assert len(pulse["samples"]) == 64
    assert len(pulse["samples"][0]) == 2
    assert draft["feasibility"]["requires_shape_pulse_validation"] is True
    with pytest.raises(ValueError, match="矩形参数"):
        native_pulse_fields(pulse)


def test_json_roundtrip():
    program = PulseProgram(1).gaussian(0, amp=0.1, duration=16, sigma=4.0)
    draft = program_to_spinqlab_parameters(program)
    blob = json.dumps(spinqlab_parameters_to_jsonable(draft), allow_nan=False)
    loaded = spinqlab_parameters_from_jsonable(json.loads(blob))
    assert loaded == draft


@pytest.mark.parametrize(
    "path,value,message",
    [
        (("pulses", 0, "amplitude"), 101, "amplitude"),
        (("pulses", 0, "path"), 2, "path"),
        (("pulses", 0, "width"), 0, "width"),
        (("pulses", 0, "phase"), math.nan, "有限"),
        (("pulses", 0, "detuning"), -1, "detuning"),
    ],
)
def test_validation_rejects_unsafe_values(path, value, message):
    draft = program_to_spinqlab_parameters(PulseProgram(1).constant(0, amp=0.5, duration=80))
    target = draft
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    with pytest.raises(ValueError, match=message):
        validate_spinqlab_parameters(draft)


def test_z_channel_and_empty_program_are_rejected():
    with pytest.raises(ValueError, match="为空"):
        program_to_spinqlab_parameters(PulseProgram(1))
    program = PulseProgram(1).constant(0, amp=0.5, duration=80, channel="z")
    with pytest.raises(ValueError, match="xy"):
        program_to_spinqlab_parameters(program)
