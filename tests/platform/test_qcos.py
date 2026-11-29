"""QCOS/WuYue driver tests with an isolated fake SDK."""

from __future__ import annotations

import sys
import types
from types import SimpleNamespace

import pytest

from tyxonq.core.ir import Circuit
from tyxonq.platforms.qcos import driver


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
    init_calls: list[tuple] = []
    run_calls: list[dict] = []
    poll_response = None
    poll_error: Exception | None = None
    result: _Result = _Result()

    def __init__(self, access_key: str, secret_key: str, auto_retry: bool):
        type(self).init_calls.append((access_key, secret_key, auto_retry))

    def run(self, qc, shots: int, qubits: int, device_id: str, timeout: int, **options):
        type(self).run_calls.append({
            "qc": qc,
            "shots": shots,
            "qubits": qubits,
            "device_id": device_id,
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
    monkeypatch.delenv("QCOS_ACCESS_KEY", raising=False)
    monkeypatch.delenv("QCOS_SECRET_KEY", raising=False)


def test_credentials_prefer_explicit_values_and_environment(fake_wuyue, monkeypatch):
    monkeypatch.setenv("QCOS_ACCESS_KEY", "env-access")
    monkeypatch.setenv("QCOS_SECRET_KEY", "env-secret")
    assert driver._get_credentials({}) == ("env-access", "env-secret")
    assert driver._get_credentials({
        "access_key": "arg-access", "secret_key": "arg-secret"
    }) == ("arg-access", "arg-secret")


def test_credentials_reject_missing_and_legacy_sdk_code(fake_wuyue):
    with pytest.raises(ValueError, match="QCOS credentials"):
        driver.run("wuyue::machine", source=object())
    with pytest.raises(ValueError, match="sdk_code"):
        driver.run("wuyue::machine", source=object(), sdk_code="legacy")


def test_submission_normalizes_device_and_runner_options(fake_wuyue):
    tasks = driver.run(
        "qcos::machine-a",
        source=SimpleNamespace(num_qubits=2),
        shots=[7],
        auto_retry=False,
        timeout=12,
        task_name="offline-smoke",
        custom_option="kept",
        access_key="access",
        secret_key="secret",
    )
    assert len(tasks) == 1
    assert tasks[0].async_result is False
    assert fake_wuyue.init_calls == [("access", "secret", False)]
    call = fake_wuyue.run_calls[0]
    assert call["device_id"] == "machine-a"
    assert call["shots"] == 7
    assert call["qubits"] == 2
    assert call["timeout"] == 12
    assert call["task_name"] == "offline-smoke"
    assert call["custom_option"] == "kept"


def test_submission_requires_source_and_marks_zero_timeout_async(fake_wuyue):
    with pytest.raises(ValueError, match="source"):
        driver.run("wuyue::machine", access_key="access", secret_key="secret")
    tasks = driver.run(
        "wuyue::machine",
        source=SimpleNamespace(num_qubits=1),
        shots=9,
        timeout=0,
        access_key="access",
        secret_key="secret",
    )
    assert tasks[0].async_result is True
    assert fake_wuyue.run_calls[0]["shots"] == 9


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
            runner=fake_wuyue("a", "s", True),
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
            runner=fake_wuyue("a", "s", True),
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
