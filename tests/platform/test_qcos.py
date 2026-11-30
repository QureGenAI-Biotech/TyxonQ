"""QCOS/WuYue driver tests with an isolated fake WuYueSDK."""

from __future__ import annotations

import sys
import types
from types import SimpleNamespace

import pytest

from tyxonq.core.ir import Circuit
from tyxonq.platforms.qcos import driver
from tyxonq.platforms.qcos.catalog import qcos_devices


class _Result:
    success = True
    status = "completed"
    counts = {"00": 5, "11": 3}
    task_id = "qcos-task-1"
    device_id = "machine-a"
    prob = {"00": 0.625, "11": 0.375}
    amps = [0.6, 0.0, 0.0, 0.8]
    raw = {"internal": {"value": 1}}

    def get_task_id(self): return self.task_id
    def get_success(self): return self.success
    def get_status(self): return self.status
    def get_counts(self): return self.counts
    def get_device_id(self): return self.device_id
    def get_prob(self): return self.prob
    def get_amps(self): return self.amps
    def get_raw_result(self): return self.raw


class _Runner:
    init_calls: list[dict] = []
    run_calls: list[dict] = []
    poll_response = None
    poll_error: Exception | None = None
    result: _Result = _Result()

    def __init__(self, access_key=None, secret_key=None, auto_retry=False, endpoint=None):
        type(self).init_calls.append({
            "access_key": access_key,
            "secret_key": secret_key,
            "auto_retry": auto_retry,
            "endpoint": endpoint,
        })

    def run(
        self,
        qc,
        shots,
        qubits,
        task_name=None,
        device_id=None,
        qboson_in_data=None,
        matrix_type=None,
        timeout=0,
        **options,
    ):
        type(self).run_calls.append({
            "qc": qc,
            "shots": shots,
            "qubits": qubits,
            "task_name": task_name,
            "device_id": device_id,
            "qboson_in_data": qboson_in_data,
            "matrix_type": matrix_type,
            "timeout": timeout,
            **options,
        })
        return type(self).result

    def get_task_result(self, task_id: str):
        if type(self).poll_error is not None:
            raise type(self).poll_error
        return type(self).poll_response


@pytest.fixture
def fake_wuyue(monkeypatch):
    _Runner.init_calls = []
    _Runner.run_calls = []
    _Runner.poll_response = None
    _Runner.poll_error = None
    _Runner.result = _Result()
    wuyue = types.ModuleType("wuyue")
    wuyue.__path__ = []
    plugin = types.ModuleType("wuyue.plugin")
    plugin.__path__ = []
    runner_module = types.ModuleType("wuyue.plugin.runner")
    runner_module.Runner = _Runner
    wuyue.plugin = plugin
    plugin.runner = runner_module
    monkeypatch.setitem(sys.modules, "wuyue", wuyue)
    monkeypatch.setitem(sys.modules, "wuyue.plugin", plugin)
    monkeypatch.setitem(sys.modules, "wuyue.plugin.runner", runner_module)
    return _Runner


@pytest.fixture(autouse=True)
def clear_qcos_env(monkeypatch):
    for key in (
        "QCOS_ACCESS_KEY",
        "QCOS_SECRET_KEY",
        "QCOS_SDK_CODE",
        "WUYUE_ENDPOINT",
        "WUYUE_USER_ID",
        "WUYUE_CUSTOMER_ID",
        "WUYUE_SOURCE",
    ):
        monkeypatch.delenv(key, raising=False)


def test_credentials_prefer_explicit_values_and_environment(fake_wuyue, monkeypatch):
    monkeypatch.setenv("QCOS_ACCESS_KEY", "env-access")
    monkeypatch.setenv("QCOS_SECRET_KEY", "env-secret")
    assert driver._get_credentials({}) == ("env-access", "env-secret", False, None)
    assert driver._get_credentials({
        "access_key": "arg-access",
        "secret_key": "arg-secret",
    }) == ("arg-access", "arg-secret", False, None)


def test_wuyue_endpoint_enables_no_auth_mode_without_credentials(fake_wuyue, monkeypatch):
    monkeypatch.setenv("WUYUE_ENDPOINT", "https://qcos.example.com")
    assert driver._get_credentials({}) == (
        None, None, False, "https://qcos.example.com"
    )


def test_explicit_endpoint_is_forwarded_to_runner(fake_wuyue):
    driver.run(
        "machine-a",
        source=SimpleNamespace(num_qubits=1),
        endpoint="https://custom.example.com",
        access_key="access",
        secret_key="secret",
    )
    assert fake_wuyue.init_calls[0]["endpoint"] == "https://custom.example.com"


def test_credentials_reject_missing_and_legacy_sdk_code(fake_wuyue):
    with pytest.raises(ValueError, match="QCOS credentials"):
        driver.run("wuyue::machine", source=object())
    with pytest.raises(ValueError, match="sdk_code"):
        driver.run("wuyue::machine", source=object(), sdk_code="legacy")


def test_submission_uses_official_runner_signature(fake_wuyue):
    tasks = driver.run(
        "qcos::machine-a",
        source=SimpleNamespace(num_qubits=2),
        shots=[7],
        task_name="offline-smoke",
        timeout=12,
        calculate_type=1,
        custom_option="kept",
        access_key="access",
        secret_key="secret",
    )
    assert len(tasks) == 1
    assert tasks[0].async_result is False
    assert fake_wuyue.init_calls == [{
        "access_key": "access",
        "secret_key": "secret",
        "auto_retry": False,
        "endpoint": None,
    }]
    call = fake_wuyue.run_calls[0]
    assert call["device_id"] == "machine-a"
    assert call["shots"] == 7
    assert call["qubits"] == 2
    assert call["task_name"] == "offline-smoke"
    assert call["qboson_in_data"] is None
    assert call["matrix_type"] is None
    assert call["timeout"] == 12
    assert call["calculate_type"] == 1
    assert call["custom_option"] == "kept"


def test_submission_requires_source_and_marks_zero_timeout_async(fake_wuyue):
    with pytest.raises(ValueError, match="source"):
        driver.run("wuyue::machine", access_key="access", secret_key="secret")
    tasks = driver.run(
        "wuyue::machine",
        source=SimpleNamespace(num_qubits=1),
        shots=9,
        timeout=0,
        auto_retry=True,
        access_key="access",
        secret_key="secret",
    )
    assert tasks[0].async_result is True
    assert fake_wuyue.init_calls[0]["auto_retry"] is True
    assert fake_wuyue.run_calls[0]["timeout"] == 0


@pytest.mark.parametrize("timeout", [-1, 3601])
def test_timeout_is_validated_against_wuyue_sdk_range(fake_wuyue, timeout):
    with pytest.raises(ValueError, match="timeout"):
        driver.run(
            "machine-a",
            source=SimpleNamespace(num_qubits=1),
            timeout=timeout,
            access_key="access",
            secret_key="secret",
        )


def test_qasm2_string_is_converted_to_qiskit_circuit(fake_wuyue):
    pytest.importorskip("qiskit")
    qasm = (
        'OPENQASM 2.0;\ninclude "qelib1.inc";\n'
        "qreg q[1];\ncreg c[1];\nh q[0];\nmeasure q[0] -> c[0];"
    )
    driver.run(
        "machine-a", source=qasm, access_key="access", secret_key="secret"
    )
    assert fake_wuyue.run_calls[0]["qc"].__class__.__module__.startswith("qiskit")


def test_invalid_source_string_reports_qasm_requirement(fake_wuyue):
    pytest.importorskip("qiskit")
    with pytest.raises(TypeError, match="OpenQASM 2"):
        driver.run(
            "machine-a",
            source="not a circuit",
            access_key="access",
            secret_key="secret",
        )


def _task(result=None, runner=None):
    return driver.QCOSTask(
        id="qcos-task-1",
        device="machine-a",
        status="queued",
        wuyue_result=result,
        _runner=runner,
        async_result=True,
    )


def test_completed_result_preserves_counts_and_metadata(fake_wuyue):
    details = driver.get_task_details(_task(result=fake_wuyue.result))
    assert details["result"] == {"00": 5, "11": 3}
    assert details["result_meta"] == {
        "task_id": "qcos-task-1",
        "device": "machine-a",
        "status": "completed",
        "prob": {"00": 0.625, "11": 0.375},
        "amps": [0.6, 0.0, 0.0, 0.8],
        "raw": {"internal": {"value": 1}},
    }
    assert details["uni_status"] == "completed"
    assert details["error"] == ""


@pytest.mark.parametrize(
    ("status", "expected"),
    [(1, "submitted"), (2, "queued"), (3, "running"), (4, "waiting"), (5, "completed"), (6, "failed"), (99, "unknown")],
)
def test_task_status_mapping_and_out_counts(fake_wuyue, status, expected):
    fake_wuyue.poll_response = SimpleNamespace(
        data=SimpleNamespace(task_status=status, out_counts="{'0': 4}")
    )
    details = driver.get_task_details(
        _task(
            result=SimpleNamespace(get_success=lambda: False),
            runner=fake_wuyue("a", "s", False, None),
        ),
    )
    assert details["uni_status"] == expected
    assert details["result_meta"]["status_code"] == status
    assert details["result"] == ({"0": 4} if status == 5 else {})
    assert details["error"] == ("Task failed" if status == 6 else "")


def test_polling_exception_is_reported(fake_wuyue):
    fake_wuyue.poll_error = RuntimeError("temporary polling error")
    polled = driver.get_task_details(
        _task(
            result=SimpleNamespace(get_success=lambda: False),
            runner=fake_wuyue("a", "s", False, None),
        ),
    )
    assert polled["uni_status"] == "error"
    assert "temporary polling error" in polled["error"]


def test_fallback_failure_uses_result_status(fake_wuyue):
    fake_wuyue.result.success = False
    fake_wuyue.result.status = "vendor failure"
    fake_wuyue.result.counts = {}
    details = driver.get_task_details(_task(result=fake_wuyue.result))
    assert details["uni_status"] == "failed"
    assert details["error"] == "vendor failure"
    assert details["result_meta"]["status"] == "vendor failure"


def test_list_devices_uses_console_catalog(fake_wuyue):
    devices = driver.list_devices()
    expected = {
        "qcos::WuYue-QPUSim-CIMSim",
        "qcos::WuYue-QPU-Wukong-001",
        "qcos::WuYue-QPU-Baihua",
        "qcos::WuYue-QPU-Dongling",
        "qcos::WuYue-QPU-Shenglian",
        "qcos::WuYue-QPU-Shishan-002",
        "qcos::WuYue-QPU-Qudoor-Q100",
        "qcos::WuYue-QPU-Matrix2",
        "qcos::WuYue-QPU-Hanyuan-01",
    }
    assert expected <= set(devices)


def test_qcos_device_catalog_records_user_supplied_devices():
    all_rows = {row["id"]: row for row in qcos_devices()}
    qpus = {key: row for key, row in all_rows.items() if row["family"] != "simulator"}
    assert qpus["WuYue-QPU-Wukong-001"]["name"] == "悟空180"
    assert qpus["WuYue-QPU-001"]["name"] == "天玑M2"
    assert qpus["WuYue-QPU-002"]["name"] == "天玑S2"
    assert qpus["WuYue-QPU-003"]["name"] == "天璇S2"
    assert qpus["WuYue-QPU-Qudoor-Q100"]["family"] == "ion_trap"
    assert qpus["WuYue-QPU-Hanyuan-01"]["family"] == "neutral_atom"
    free_ids = {row["id"] for row in qcos_devices(free_trial=True)}
    assert free_ids == {
        "WuYue-QPU-Baihua",
        "WuYue-QPU-Dongling",
        "WuYue-QPU-Shenglian",
        "WuYue-QPU-Shishan-002",
        "WuYue-QPU-Qudoor-Q100",
        "WuYue-QPU-Matrix2",
        "WuYue-QPU-Hanyuan-01",
    }


def test_circuit_run_uses_qiskit_core_output_with_fake_qcos(fake_wuyue):
    pytest.importorskip("qiskit")
    result = Circuit(1, ops=[("h", 0), ("measure_z", 0)]).run(
        provider="qcos",
        device="machine-a",
        shots=4,
        access_key="access",
        secret_key="secret",
    )
    assert result[0]["result"] == {"00": 5, "11": 3}
    assert fake_wuyue.run_calls[0]["qc"].__class__.__module__.startswith("qiskit")
