"""Merged subsystem tests; test cases and assertions retain their original semantics."""

from __future__ import annotations

import importlib.util
import sys
from types import SimpleNamespace
import pytest
from tyxonq.compiler.api import compile as compile_ir
from tyxonq.core.ir import Circuit
from unittest.mock import MagicMock
from tyxonq.core.ir import circuit as circuit_mod
from tyxonq.devices import base as device_base
from tyxonq.devices.hardware import topology as devtopo
from tyxonq.platforms.compilation import CompiledProgram
from tyxonq.platforms.lqcloud import LQCloudCompiler
from tyxonq.platforms.lqcloud import topology as lqtopo
from tyxonq.platforms.lqcloud import driver as lqdriver

# Source: test_lqcloud_compiler.py
class _FakeGate:
    def __init__(self, name):
        self.name = name


class _FakeQubit:
    def __init__(self, index):
        self.index = index


class _FakeQuantumCircuit:
    """最小可用的 lqcloud.QuantumCircuit 替身：暴露 .data 与原生门方法。"""

    def __init__(self, num_qubits, num_clbits):
        self.num_qubits = num_qubits
        self.num_clbits = num_clbits
        self.qubits = [_FakeQubit(i) for i in range(num_qubits)]
        self.data = []

    def _append(self, name, *qubits):
        self.data.append((_FakeGate(name), [self.qubits[q] for q in qubits], []))

    def h(self, q): self._append("h", q)
    def x(self, q): self._append("x", q)
    def y(self, q): self._append("y", q)
    def z(self, q): self._append("z", q)
    def s(self, q): self._append("s", q)
    def sdg(self, q): self._append("sdg", q)
    def t(self, q): self._append("t", q)
    def tdg(self, q): self._append("tdg", q)
    def reset(self, q): self._append("reset", q)
    def rx(self, theta, q): self._append("rx", q)
    def ry(self, theta, q): self._append("ry", q)
    def rz(self, theta, q): self._append("rz", q)
    def cx(self, q0, q1): self._append("cx", q0, q1)
    def cy(self, q0, q1): self._append("cy", q0, q1)
    def cz(self, q0, q1): self._append("cz", q0, q1)
    def swap(self, q0, q1): self._append("swap", q0, q1)
    def iswap(self, q0, q1): self._append("iswap", q0, q1)
    def barrier(self, *qubits): self._append("barrier", *qubits)
    def measure(self, qubit, clbit): self._append("measure", qubit)


@pytest.fixture
def fake_lqcloud(monkeypatch):
    module = SimpleNamespace(QuantumCircuit=_FakeQuantumCircuit)
    monkeypatch.setitem(sys.modules, "lqcloud", module)
    return module


def _names(qc):
    return [item[0].name for item in qc.data]


def _compile(circuit):
    return compile_ir(circuit, compile_engine="lqcloud", output="lqcloud")


def test_bell_add_measure_compiles_to_sdk_object(fake_lqcloud):
    circuit = Circuit(2)
    circuit.h(0).cx(0, 1).add_measure(0, 1)
    result = _compile(circuit)

    qc = result["compiled_source"]
    assert isinstance(qc, _FakeQuantumCircuit)
    assert qc.num_clbits == 2
    # 直译：h -> cx -> barrier（测量前强制）-> measure x2
    assert _names(qc) == ["h", "cx", "barrier", "measure", "measure"]

    meta = result["metadata"]
    assert meta["output"] == "lqcloud"
    assert meta["target"] == "lqcloud.QuantumCircuit"
    # R1 起先委托 gate_compiler 核心再直译，conversion 标注随之变更。
    assert meta["conversion"] == "core_compile_then_ir_to_lqcloud_object"
    assert meta["num_qubits"] == 2
    assert meta["gate_stats"]["h"] == 1
    assert meta["gate_stats"]["cx"] == 1
    assert meta["gate_stats"]["measure"] == 2


def test_compile_caches_compiled_source_on_circuit(fake_lqcloud):
    circuit = Circuit(2).h(0).cx(0, 1).add_measure(0, 1)
    result = _compile(circuit)
    # api.compile 会把产物缓存回 circuit._compiled_source（与其它 engine 一致）
    assert circuit._compiled_source is result["compiled_source"]


def test_unsupported_output_is_rejected(fake_lqcloud):
    circuit = Circuit(1).x(0).measure_z(0)
    with pytest.raises(ValueError, match="output"):
        compile_ir(circuit, compile_engine="lqcloud", output="qasm3")


def test_physical_qubits_is_not_baked_into_object(fake_lqcloud):
    # physical_qubits 是运行期 initial_layout，误传入编译选项时应被忽略，
    # 对象里的比特索引仍是逻辑索引（对象方言无“物理比特”概念）。
    circuit = Circuit(2).h(0).cx(0, 1).add_measure(0, 1)
    result = compile_ir(
        circuit,
        compile_engine="lqcloud",
        output="lqcloud",
        options={"physical_qubits": [21, 28]},
    )
    qc = result["compiled_source"]
    measured = [item[1][0].index for item in qc.data if item[0].name == "measure"]
    assert measured == [0, 1]


def test_missing_measurement_is_auto_added_by_core(fake_lqcloud):
    # 委托核心后，无显式测量的线路由核心 AutoMeasure 自动补 Z 测量（带警告），
    # 不再直接抛错；而 to_lqcloud 直译路径仍要求显式测量（见 test_lqcloud_lowering）。
    circuit = Circuit(1).h(0)
    with pytest.warns(UserWarning, match="自动补"):
        result = _compile(circuit)
    qc = result["compiled_source"]
    measured = [item[1][0].index for item in qc.data if item[0].name == "measure"]
    assert measured == [0]


def test_unsupported_gate_is_rejected(fake_lqcloud):
    # SDK 与我方都未提供的门（rxx）必须本地 loudly raise，绝不提交。
    circuit = Circuit(2).rxx(0, 1, 0.4).measure_z(0).measure_z(1)
    with pytest.raises(NotImplementedError, match="rxx"):
        _compile(circuit)


def test_lqcloud_provider_run_passes_object_and_keeps_layout(monkeypatch, fake_lqcloud):
    # Circuit.run(provider="lqcloud") 应经 compile() 产出对象作 source；
    # physical_qubits 保留在 dev_opts 中流向驱动（运行期映射为 initial_layout），不烘焙进对象。
    captured = {}

    class _Task:
        def get_result(self, wait=False):
            return {"result": {}, "result_meta": {}, "uni_status": "completed", "error": ""}

    def fake_run(**kwargs):
        captured.update(kwargs)
        return [_Task()]

    monkeypatch.setattr("tyxonq.devices.base.run", fake_run)
    circuit = Circuit(2).h(0).cx(0, 1).add_measure(0, 1)
    circuit.device(provider="lqcloud", device="lq_test").run(
        shots=128,
        physical_qubits=[3, 4],
    )

    assert captured["provider"] == "lqcloud"
    assert captured["device"] == "lq_test"
    assert captured["shots"] == 128
    # source 是 SDK 对象（非字符串文本）
    assert isinstance(captured["source"], _FakeQuantumCircuit)
    assert _names(captured["source"]) == ["h", "cx", "barrier", "measure", "measure"]
    # physical_qubits 作为运行期参数保留，随 dev_opts 流向驱动（驱动再映射为 initial_layout）
    assert captured["physical_qubits"] == [3, 4]


@pytest.mark.skipif(
    importlib.util.find_spec("lqcloud") is None, reason="lqcloud extra not installed"
)
def test_official_sdk_object_via_compiler(monkeypatch):
    # 装了真 SDK 时，确认编译产物确为官方 lqcloud.QuantumCircuit 对象。
    monkeypatch.delitem(sys.modules, "lqcloud", raising=False)
    circuit = Circuit(2).h(0).cx(0, 1).add_measure(0, 1)
    result = compile_ir(circuit, compile_engine="lqcloud", output="lqcloud")
    qc = result["compiled_source"]
    assert qc.__class__.__module__.startswith("lqcloud.")
    assert result["metadata"]["conversion"] == "core_compile_then_ir_to_lqcloud_object"

# Source: test_lqcloud_run_routing_wiring.py
# Circuit.run() 的 lqcloud 硬件感知接线单测：提交前发现设备拓扑（1 天 TTL 缓存）→
# 交给核心编译器做布局 / SWAP → 把路由选定的物理比特作为运行期 initial_layout 下发。
# 重点验证「拓扑发现绝不能阻断提交」这条离线韧性约束。
# 全部用假 get_device_rule + 假 compile_api + 假 devices.base.run，不联网、不提交作业。













CM4 = [[a, b] for a in range(4) for b in range(4)
       if a != b and (a, b) not in {(0, 3), (3, 0)}]

BELLOPS = [("h", 0), ("cx", 0, 3), ("measure_z", 0), ("measure_z", 3)]


def _circuit(**kwargs):
    return Circuit(num_qubits=4, ops=list(BELLOPS), **kwargs)


@pytest.fixture
def harness(monkeypatch):
    """拦下拓扑发现、编译入口与设备提交，记录各自收到的参数。"""
    calls = {"discovered": [], "compile": [], "run": []}

    def fake_get_device_rule(provider, device, token=None, **opts):
        calls["discovered"].append({"provider": provider, "device": device, "token": token})
        return {"provider": "lqcloud", "device": device, "coupling_map": [list(p) for p in CM4],
                "num_qubits": 4, "max_qubits": 4, "fetched_at": "2026-09-09T00:00:00+00:00"}

    def fake_compile(compiler, circuit, **kwargs):
        calls["compile"].append({
            "platform": "lqcloud",
            "output": kwargs["options"].get("output"),
            **kwargs,
        })
        return CompiledProgram(
            native="FAKE_LQCLOUD_SOURCE",
            provider="lqcloud",
            metadata={"target": "lqcloud.QuantumCircuit"},
        )

    def fake_run(**kwargs):
        calls["run"].append(kwargs)
        return []

    monkeypatch.setattr(devtopo, "get_device_rule", fake_get_device_rule)
    monkeypatch.setattr(LQCloudCompiler, "compile", fake_compile)
    monkeypatch.setattr(device_base, "run", fake_run)
    return calls


# ---------------------------------------------------------------------------
# 1. 拓扑发现 → device_rule → 编译
# ---------------------------------------------------------------------------
def test_run_discovers_topology_and_enables_routing(harness):
    _circuit().run(provider="lqcloud", device="AGate-100", shots=8, token="tk")

    assert harness["discovered"] == [{"provider": "lqcloud", "device": "AGate-100", "token": "tk"}]
    kwargs = harness["compile"][0]
    assert kwargs["platform"] == "lqcloud" and kwargs["output"] == "lqcloud"
    assert kwargs["route"] is True
    assert kwargs["device_rule"]["coupling_map"] == CM4
    assert kwargs["device_rule"]["num_qubits"] == 4
    # 提交的是编译产物，而非源线路
    assert harness["run"][0]["source"] == "FAKE_LQCLOUD_SOURCE"


def test_run_does_not_route_when_device_declares_no_topology(harness, monkeypatch):
    # 设备未声明耦合图（空列表）→ 视为全连接，保持纯直译
    monkeypatch.setattr(devtopo, "get_device_rule",
                        lambda provider, device, token=None, **o: {"coupling_map": []})
    _circuit().run(provider="lqcloud", device="AGate-100", shots=8)

    kwargs = harness["compile"][0]
    assert kwargs["route"] is False
    # 规则本身仍透传（保留 num_qubits / fetched_at 等信息）；空耦合图由 Routing
    # 自己判定为「全连接 → 不路由」，无需在 run() 里提前丢弃。
    assert kwargs["device_rule"] == {"coupling_map": []}


def test_run_skips_discovery_when_device_rule_already_supplied(harness):
    # 调用方已给出耦合图（如离线复现真机实验）→ 不再联网发现
    supplied = {"coupling_map": [[0, 1], [1, 0]], "num_qubits": 4}
    _circuit(compile_options={"device_rule": dict(supplied)}).run(
        provider="lqcloud", device="AGate-100", shots=8)

    assert harness["discovered"] == []
    assert harness["compile"][0]["device_rule"]["coupling_map"] == [[0, 1], [1, 0]]


# ---------------------------------------------------------------------------
# 2. 离线韧性：拓扑发现失败绝不阻断提交
# ---------------------------------------------------------------------------
def test_topology_discovery_failure_warns_and_still_submits(harness, monkeypatch):
    def boom(provider, device, token=None, **opts):
        raise RuntimeError("no network")

    monkeypatch.setattr(devtopo, "get_device_rule", boom)
    with pytest.warns(RuntimeWarning, match="拓扑发现失败"):
        _circuit().run(provider="lqcloud", device="AGate-100", shots=8)

    # 仍然按直译提交，且不带 device_rule
    assert harness["compile"][0]["route"] is False
    assert harness["compile"][0]["device_rule"] is None
    assert harness["run"][0]["source"] == "FAKE_LQCLOUD_SOURCE"


def test_discovery_returning_empty_rule_keeps_direct_translation(harness, monkeypatch):
    # get_device_rule 自身已把失败降级成空字典（不抛），run() 同样不得路由
    monkeypatch.setattr(devtopo, "get_device_rule", lambda *a, **k: {})
    _circuit().run(provider="lqcloud", device="AGate-100", shots=8)

    assert harness["compile"][0]["route"] is False
    assert harness["compile"][0]["device_rule"] is None
    assert len(harness["run"]) == 1


# ---------------------------------------------------------------------------
# 3. 物理比特布局：用户显式指定 vs 路由选定
# ---------------------------------------------------------------------------
def test_user_physical_qubits_become_initial_layout(harness):
    # 用户显式给的 physical_qubits 即运行期 initial_layout，路由以它为初始布局
    _circuit().run(provider="lqcloud", device="AGate-100", shots=8,
                   physical_qubits=[10, 11, 12, 13])

    assert harness["compile"][0]["device_rule"]["initial_layout"] == [10, 11, 12, 13]
    # 并原样透传给设备层
    assert harness["run"][0]["physical_qubits"] == [10, 11, 12, 13]


def test_routed_layout_is_forwarded_as_runtime_physical_qubits(harness, monkeypatch):
    # 方言编译把路由选择封装为运行期选项，execution 据此下发 physical_qubits。
    def compile_and_backfill(compiler, circuit, **kwargs):
        rule = kwargs.get("device_rule")
        if isinstance(rule, dict):
            rule["initial_layout"] = [5, 6, 7, 8]
        harness["compile"].append(kwargs)
        return CompiledProgram(
            native="FAKE_LQCLOUD_SOURCE",
            provider="lqcloud",
            runtime_options={"physical_qubits": [5, 6, 7, 8]},
            metadata={"target": "lqcloud.QuantumCircuit"},
        )

    monkeypatch.setattr(LQCloudCompiler, "compile", compile_and_backfill)
    _circuit().run(provider="lqcloud", device="AGate-100", shots=8)

    assert harness["run"][0]["physical_qubits"] == [5, 6, 7, 8]


def test_user_physical_qubits_are_not_overwritten_by_routing(harness, monkeypatch):
    # 用户显式指定优先：执行参数覆盖编译程序推导出的路由布局。
    def compile_and_backfill(compiler, circuit, **kwargs):
        harness["compile"].append(kwargs)
        return CompiledProgram(
            native="FAKE_LQCLOUD_SOURCE",
            provider="lqcloud",
            runtime_options={"physical_qubits": [5, 6, 7, 8]},
            metadata={"target": "lqcloud.QuantumCircuit"},
        )

    monkeypatch.setattr(LQCloudCompiler, "compile", compile_and_backfill)
    _circuit().run(provider="lqcloud", device="AGate-100", shots=8,
                   physical_qubits=[10, 11, 12, 13])

    assert harness["run"][0]["physical_qubits"] == [10, 11, 12, 13]


def test_no_physical_qubits_when_routing_did_not_pick_a_layout(harness):
    # 未路由（或路由未改布局）时不得凭空塞 physical_qubits，保持既有直译行为
    _circuit().run(provider="lqcloud", device="AGate-100", shots=8)
    assert "physical_qubits" not in harness["run"][0]


# ---------------------------------------------------------------------------
# 4. device_rule / route 不得经 options 重复传入
# ---------------------------------------------------------------------------
def test_device_rule_and_route_are_popped_from_options(harness):
    # GateCompiler.compile 把 device_rule 当独立参数，经 options 重复传会冲突
    _circuit(compile_options={"device_rule": {"coupling_map": CM4}, "route": True,
                              "basis_gates": ["rx", "cz"]}).run(
        provider="lqcloud", device="AGate-100", shots=8)

    options = harness["compile"][0]["options"]
    assert "device_rule" not in options
    assert "route" not in options
    # 其余编译选项照常透传
    assert options.get("basis_gates") == ["rx", "cz"]


def test_source_ir_is_untouched_by_run(harness):
    # 架构红线：run() 走完全程后源 IR 仍一字未改
    c = _circuit()
    ops_before = list(c.ops)
    c.run(provider="lqcloud", device="AGate-100", shots=8)
    assert c.ops == ops_before
    assert c.num_qubits == 4


def test_shots_token_and_device_reach_device_layer(harness):
    # shots / token / device 应原样抵达设备层
    _circuit().run(provider="lqcloud", device="AGate-100", shots=2048, token="tk")
    submitted = harness["run"][0]
    assert submitted["shots"] == 2048
    assert submitted["device"] == "AGate-100"
    assert submitted["provider"] == "lqcloud"
    assert submitted["token"] == "tk"


def test_harness_mock_is_not_leaked_into_production_path():
    # 反向哨兵：未打桩时 devices.base.run 必须是真函数（防止 fixture 意外全局生效）
    assert not isinstance(device_base.run, MagicMock)

# Source: test_lqcloud_topology.py
# LQCloud 设备拓扑抓取单测：耦合图归一（服务端边列表不对称 → 补全双向）、比特数与
# 原生门集合的防御式字段探测、落盘 raw 的大字段裁剪，以及跨 provider 的 fetch 分派。
# 全部用假 SDK + 假 api_key 解析，**不产生任何真实网络请求**（真机探查只在手工验证时做）。









# AGate-100 现网 config 的最小仿真：qubits=101、边列表不对称、含两个大字段。
def _agatelike_config(coupling_map=None, **overrides):
    config = {
        "name": "AGate-100",
        "qubits": 101,
        "status": "active",
        "native_gates": None,
        "topology": {
            "type": "grid",
            "rows": 7,
            "cols": 15,
            "coupling_map": coupling_map if coupling_map is not None else [[0, 1], [1, 2], [1, 0]],
            "qubit_coordinates": {str(i): [i, 0] for i in range(101)},
        },
        "properties": {"qubit_metrics": {"t1": [1.0] * 101}, "coupler_metrics": {}},
    }
    config.update(overrides)
    return config


class _FakeBackend:
    def __init__(self, config):
        self.config = config


class _FakeProvider:
    """仿真 lqcloud.LQCloudProvider：只记录构造参数与被请求的 backend 名。"""

    config: object = None
    instances: list = []

    def __init__(self, api_key=None, interactive=True):
        self.api_key = api_key
        self.interactive = interactive
        self.requested = None
        type(self).instances.append(self)

    def get_backend(self, name):
        self.requested = name
        return _FakeBackend(type(self).config)


@pytest.fixture
def fake_sdk(monkeypatch):
    """把驱动的 SDK 导入与 api_key 解析换成假的（get_topology 在函数内延迟导入）。"""
    _FakeProvider.instances = []
    _FakeProvider.config = _agatelike_config()
    monkeypatch.setattr(lqdriver, "_sdk_classes",
                        lambda: (_FakeProvider, object, object))
    monkeypatch.setattr(lqdriver, "_resolve_api_key", lambda token, opts: "fake-api-key")
    return _FakeProvider


# ---------------------------------------------------------------------------
# 1. 耦合图归一
# ---------------------------------------------------------------------------
def test_normalize_coupling_map_completes_both_directions():
    # 服务端边列表不保证对称（AGate-100 是 157 条，奇数），物理耦合本身无向 → 补全双向
    out = lqtopo._normalize_coupling_map([[0, 1], [1, 2]])
    assert out == [[0, 1], [1, 0], [1, 2], [2, 1]]


def test_normalize_coupling_map_dedups_and_sorts():
    assert lqtopo._normalize_coupling_map([[3, 1], [1, 3], [3, 1]]) == [[1, 3], [3, 1]]


def test_normalize_coupling_map_drops_invalid_entries():
    # 自环 / 负下标 / 长度不对 / 非数值 / 非序列项一律丢弃
    assert lqtopo._normalize_coupling_map(
        [[2, 2], [-1, 0], [0, 1, 2], ["a", "b"], "bad", None]
    ) == []


def test_normalize_coupling_map_handles_non_list_input():
    assert lqtopo._normalize_coupling_map(None) == []
    assert lqtopo._normalize_coupling_map({"coupling": [[0, 1]]}) == []


def test_normalize_coupling_map_accepts_tuples_and_strings():
    # SDK 若返回 tuple 或字符串下标也应能吃下（防御式解析）
    assert lqtopo._normalize_coupling_map([(0, 1), ["1", "2"]]) == [
        [0, 1], [1, 0], [1, 2], [2, 1]
    ]


# ---------------------------------------------------------------------------
# 2. 比特数 / 原生门集合的防御式探测
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("key", ["qubits", "num_qubits", "n_qubits", "qubit_count"])
def test_pick_num_qubits_accepts_known_field_names(key):
    assert lqtopo._pick_num_qubits({key: 101}, []) == 101


def test_pick_num_qubits_accepts_digit_string():
    assert lqtopo._pick_num_qubits({"qubits": " 101 "}, []) == 101


def test_pick_num_qubits_ignores_bool_and_nonpositive():
    # bool 是 int 的子类，必须显式排除；0 / 负数视为缺失
    assert lqtopo._pick_num_qubits({"qubits": True}, [[0, 1], [1, 0]]) == 2
    assert lqtopo._pick_num_qubits({"qubits": 0}, [[0, 5], [5, 0]]) == 6


def test_pick_num_qubits_falls_back_to_coupling_map():
    assert lqtopo._pick_num_qubits({}, [[3, 7], [7, 3]]) == 8
    assert lqtopo._pick_num_qubits({}, []) is None


def test_pick_native_gates_variants():
    # 现网设备多为 None（服务端未声明）
    assert lqtopo._pick_native_gates({"native_gates": None}, {}) is None
    assert lqtopo._pick_native_gates({"native_gates": ["rx", "cz"]}, {}) == ["rx", "cz"]
    assert lqtopo._pick_native_gates({}, {"basis_gates": ("h", "cx")}) == ["h", "cx"]
    assert lqtopo._pick_native_gates({}, {"gates": {"rx": {}, "cz": {}}}) == ["rx", "cz"]
    # 空容器视为未声明
    assert lqtopo._pick_native_gates({"native_gates": []}, {}) is None


# ---------------------------------------------------------------------------
# 3. get_topology 端到端（假 SDK）
# ---------------------------------------------------------------------------
def test_get_topology_returns_normalized_rule(fake_sdk):
    rule = lqtopo.get_topology("AGate-100")

    assert rule["provider"] == "lqcloud"
    assert rule["device"] == "AGate-100"
    assert rule["num_qubits"] == 101
    assert rule["status"] == "active"
    assert rule["native_gates"] is None
    assert rule["coupling_map"] == [[0, 1], [1, 0], [1, 2], [2, 1]]
    # 只读发现：构造 provider 时关掉交互式登录，且只请求了一个 backend
    assert len(fake_sdk.instances) == 1
    assert fake_sdk.instances[0].interactive is False
    assert fake_sdk.instances[0].api_key == "fake-api-key"
    assert fake_sdk.instances[0].requested == "AGate-100"


def test_get_topology_strips_provider_prefix(fake_sdk):
    assert lqtopo.get_topology("lqcloud::AGate-100")["device"] == "AGate-100"
    assert fake_sdk.instances[0].requested == "AGate-100"


def test_get_topology_raw_drops_bulky_fields(fake_sdk):
    # raw 仅供缓存文件排查用：必须裁掉 properties 与 qubit_coordinates 两个大字段，
    # 否则单设备缓存会从几 KB 涨到 30 KB+
    raw = lqtopo.get_topology("AGate-100")["raw"]
    assert "properties" not in raw
    assert "qubit_coordinates" not in raw["topology"]
    # 有用信息保留
    assert raw["topology"]["coupling_map"] == [[0, 1], [1, 2], [1, 0]]
    assert raw["qubits"] == 101


def test_get_topology_without_coupling_map_yields_empty_list(fake_sdk):
    # 设备未声明耦合图 → 空列表（调用方据此判定「全连接 / 无需路由」）
    fake_sdk.config = _agatelike_config(coupling_map=None, topology={"type": "all-to-all"})
    rule = lqtopo.get_topology("AGate-100")
    assert rule["coupling_map"] == []
    assert rule["num_qubits"] == 101


def test_get_topology_requires_device_name(fake_sdk):
    with pytest.raises(ValueError, match="设备名"):
        lqtopo.get_topology("")


def test_get_topology_rejects_unexpected_config_type(fake_sdk):
    fake_sdk.config = ["not", "a", "dict"]
    with pytest.raises(RuntimeError, match="非预期的 config 类型"):
        lqtopo.get_topology("AGate-100")


def test_get_topology_propagates_sdk_errors(fake_sdk, monkeypatch):
    # SDK 报错（设备不存在 / 凭证失效）须原样上抛，由上层拓扑缓存统一兜底降级
    def boom(token, opts):
        raise RuntimeError("缺少 LQCloud API key")

    monkeypatch.setattr(lqdriver, "_resolve_api_key", boom)
    with pytest.raises(RuntimeError, match="API key"):
        lqtopo.get_topology("AGate-100")


def test_get_topology_passes_api_key_option_through(fake_sdk, monkeypatch):
    # opts 里的 api_key= 应交给驱动的解析链（而不是被本模块自己吞掉）
    seen = {}

    def spy(token, opts):
        seen.update(opts)
        return "resolved"

    monkeypatch.setattr(lqdriver, "_resolve_api_key", spy)
    lqtopo.get_topology("AGate-100", api_key="user-key")
    assert seen.get("api_key") == "user-key"
    assert fake_sdk.instances[0].api_key == "resolved"


# ---------------------------------------------------------------------------
# 4. 跨 provider 的 fetch 分派
# ---------------------------------------------------------------------------
def test_fetch_topology_dispatches_to_lqcloud(fake_sdk):
    rule = devtopo.fetch_topology("lqcloud", "AGate-100")
    assert rule["coupling_map"] == [[0, 1], [1, 0], [1, 2], [2, 1]]


def test_fetch_topology_dispatch_is_case_insensitive(fake_sdk):
    assert devtopo.fetch_topology("LQCloud", "AGate-100")["provider"] == "lqcloud"


@pytest.mark.parametrize("provider", ["guodun", "quafu", "qcos", "tyxonq", "ibm", ""])
def test_fetch_topology_returns_none_for_unimplemented_providers(provider):
    # 未实现拓扑发现的 provider 返回 None（= 不路由），而不是抛异常
    assert devtopo.fetch_topology(provider, "SomeDevice") is None


# ---------------------------------------------------------------------------
# 5. 与 TTL 缓存的衔接
# ---------------------------------------------------------------------------
def test_get_device_rule_uses_lqcloud_fetcher_and_caches(tmp_path, monkeypatch, fake_sdk):
    # 完整链路：get_device_rule → fetch_topology → lqcloud.get_topology → 写盘 → 内存缓存
    monkeypatch.setenv(devtopo.CACHE_DIR_ENV, str(tmp_path))
    devtopo._MEMORY_CACHE.clear()
    try:
        rule = devtopo.get_device_rule("lqcloud", "AGate-100")
        assert rule["coupling_map"] == [[0, 1], [1, 0], [1, 2], [2, 1]]
        assert rule["num_qubits"] == 101 and rule["max_qubits"] == 101
        assert len(fake_sdk.instances) == 1

        # 第二次命中会话内存缓存：不再构造 provider
        assert devtopo.get_device_rule("lqcloud", "AGate-100")["num_qubits"] == 101
        assert len(fake_sdk.instances) == 1

        # 缓存文件里存的是归一后的双向耦合图，且不含被裁掉的大字段
        import json
        entry = json.loads(
            devtopo.cache_path("lqcloud").read_text(encoding="utf-8")
        )["AGate-100"]
        assert entry["coupling_map"] == [[0, 1], [1, 0], [1, 2], [2, 1]]
        assert "properties" not in entry["raw"]
    finally:
        devtopo._MEMORY_CACHE.clear()
