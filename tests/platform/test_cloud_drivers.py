"""Merged subsystem tests; test cases and assertions retain their original semantics."""

from __future__ import annotations

import pytest
from tyxonq.platforms.tyxonq import driver
import os

# Source: test_tyxonq_driver.py
class _FakeResponse:
    def raise_for_status(self) -> None:
        pass

    def json(self) -> dict[str, object]:
        return {"id": "mock-task", "status": "submitted", "success": True}


def test_homebrew_s3_sends_qasm2_payload(monkeypatch: pytest.MonkeyPatch):
    """离线验证 homebrew_s3 客户端发送合同。"""

    received: dict[str, object] = {}

    def fake_post(url, *, json, headers, timeout):
        received.update(
            url=url,
            payload=json,
            headers=headers,
            timeout=timeout,
        )
        return _FakeResponse()

    monkeypatch.setattr(driver.requests, "post", fake_post)
    qasms = [
        f"OPENQASM 2.0; qreg q[1]; creg c[1]; // {basis}"
        for basis in ("X", "Y", "Z")
    ]

    tasks = driver.submit_task(
        "homebrew_s3",
        token="test-token",
        source=qasms,
        shots=1024,
    )

    assert received["url"].endswith("/api/v1/tasks/submit_task")
    assert received["headers"] == {"Authorization": "Bearer test-token"}
    assert received["timeout"] == 30
    assert received["payload"] == [
        {
            "device": "homebrew_s3",
            "shots": 1024,
            "source": qasm,
            "version": "1",
            "lang": "OPENQASM",
        }
        for qasm in qasms
    ]
    assert [task.id for task in tasks] == ["mock-task"]


@pytest.mark.parametrize(
    "source",
    [
        "OPENQASM 2.0; qreg q[1];",
        "OPENQASM 2.0; creg c[1];",
    ],
)
def test_homebrew_s3_rejects_qasm_without_registers(source: str):
    with pytest.raises(ValueError, match="homebrew_s3 source must be valid QASM2"):
        driver.submit_task(
            "homebrew_s3",
            token="test-token",
            source=source,
        )

# Source: test_cloud_api_smoke.py
def test_simulator_list_devices_imports():
    import tyxonq as tq

    devs = tq.api.list_devices(provider="simulator")
    assert isinstance(devs, list)
    assert any("simulator::matrix_product_state" in d for d in devs)


def _toy_circuit(n: int = 1):
    # Build a minimal IR Circuit: H on q0 then measure Z
    from tyxonq.core.ir import Circuit

    ops = [("h", 0), ("measure_z", 0)]
    return Circuit(num_qubits=n, ops=ops)


@pytest.mark.parametrize(
    "sim_device",
    [
        "matrix_product_state",
        "statevector",
        "density_matrix",
    ],
)
def test_simulator_submit_run_result_cancel(sim_device: str):
    import tyxonq as tq

    # Resolve simulator device
    meta = tq.api.device(provider="simulator", id=sim_device)
    device_name = meta["device"]

    c = _toy_circuit(1)

    # submit_task
    tasks = tq.api.submit_task(provider="simulator", device=device_name, circuit=c, shots=128)
    assert isinstance(tasks, list) and len(tasks) == 1
    t = tasks[0]

    # run is alias of submit_task
    tasks2 = tq.api.run(provider="simulator", device=device_name, circuit=c, shots=64)
    assert isinstance(tasks2, list) and len(tasks2) == 1

    # result is alias of get_task_details
    details = tq.api.result(t)
    assert isinstance(details, dict)
    # Accept both new and legacy result shapes
    assert (
        "result" in details or "results" in details or "expectations" in details
    )

    # cancel is no-op for simulator but should return a dict
    cancelled = tq.api.cancel(t)
    assert isinstance(cancelled, dict)
    assert cancelled.get("state") == "cancelled"

# Source: test_hwconfig_get_token.py
@pytest.fixture(autouse=True)
def _clean_state(monkeypatch):
    """Reset in-memory token store and env between tests."""
    from tyxonq.devices.hardware import session as hwsess
    hwsess._TOKENS.clear()
    monkeypatch.delenv("TYXONQ_API_KEY", raising=False)


def test_env_fallback_default_returns_global_key(monkeypatch):
    from tyxonq.devices.hardware import session as hwsess

    monkeypatch.setenv("TYXONQ_API_KEY", "global-key")
    # Default behavior: provider with no in-memory token falls back to env.
    assert hwsess.get_token(provider="anything") == "global-key"


def test_env_fallback_disabled_returns_none(monkeypatch):
    from tyxonq.devices.hardware import session as hwsess

    monkeypatch.setenv("TYXONQ_API_KEY", "global-key")
    # Quafu driver opts out of the env fallback so it can run its own chain.
    assert hwsess.get_token(provider="quafu", env_fallback=False) is None


def test_env_fallback_disabled_still_returns_in_memory_token():
    from tyxonq.devices.hardware import session as hwsess

    hwsess.set_token("explicit-quafu-token", provider="quafu")
    assert hwsess.get_token(provider="quafu", env_fallback=False) == "explicit-quafu-token"


def test_existing_tyxonq_behavior_preserved(monkeypatch):
    """Default env_fallback=True must keep the tyxonq driver working unchanged."""
    from tyxonq.devices.hardware import session as hwsess

    monkeypatch.setenv("TYXONQ_API_KEY", "tyxonq-key")
    assert hwsess.get_token(provider="tyxonq") == "tyxonq-key"


def test_no_token_no_env_returns_none():
    """Default fallback path must return None when neither in-memory nor env has a token."""
    from tyxonq.devices.hardware import session as hwsess

    assert hwsess.get_token(provider="anything") is None
