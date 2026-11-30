"""QCOS driver for TyxonQ - China Mobile WuYue quantum cloud via WuYueSDK.

The official project is ``WuYueSDK``; its pip package and Python import
namespace are both ``wuyue``. Since WuYueSDK 1.1.0 the former standalone
``WuYue-Plugin`` is merged into the SDK, and cloud submission is available at
``wuyue.plugin.runner.Runner``.

The Runner accepts Qiskit ``QuantumCircuit``, WuYue circuit/program objects,
Cirq circuits and PennyLane QNodes, converts them to OpenQASM 2 internally and
submits to the China Mobile cloud. No local QCOS Docker is required.

Usage:
    from tyxonq import Circuit

    c = Circuit(2)
    c.h(0).cx(0, 1).measure_z(0).measure_z(1)

    results = c.run(
        provider="qcos",
        device="WuYue-QPUSim-FullAmpSim",
        shots=100,
        access_key="...",
        secret_key="...",
        timeout=100,
        wait_async_result=True,
    )
    print(results[0]["result"])
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Union

from .catalog import qcos_devices

logger = logging.getLogger(__name__)


def _get_credentials(opts: Dict[str, Any]) -> tuple:
    """Resolve credentials and endpoint for the official WuYueSDK Runner.

    Returns:
        (access_key, secret_key, auto_retry, endpoint)

    WuYueSDK's ``WuyueClient`` gives ``WUYUE_ENDPOINT`` precedence over an
    explicitly passed endpoint and switches to NO_AUTH header mode there. We
    therefore do not require AK/SK in that mode, but still pass any supplied
    values through for symmetry with the SDK.
    """
    if "sdk_code" in opts or os.getenv("QCOS_SDK_CODE"):
        raise ValueError(
            "sdk_code / QCOS_SDK_CODE is no longer supported. WuYueSDK 1.1+ "
            "merged WuYue-Plugin into the `wuyue` package; authenticate with "
            "access_key + secret_key, or set WUYUE_ENDPOINT for NO_AUTH mode."
        )

    access_key = opts.pop("access_key", None) or os.getenv("QCOS_ACCESS_KEY")
    secret_key = opts.pop("secret_key", None) or os.getenv("QCOS_SECRET_KEY")
    auto_retry = opts.pop("auto_retry", False)

    explicit_endpoint = opts.pop("endpoint", None)
    env_endpoint = os.getenv("WUYUE_ENDPOINT")
    endpoint = explicit_endpoint or env_endpoint

    if env_endpoint and explicit_endpoint and explicit_endpoint != env_endpoint:
        logger.warning(
            "WUYUE_ENDPOINT overrides explicit endpoint %s in WuYueSDK",
            explicit_endpoint,
        )

    if not env_endpoint:
        missing = []
        if not access_key:
            missing.append("access_key (or QCOS_ACCESS_KEY env var)")
        if not secret_key:
            missing.append("secret_key (or QCOS_SECRET_KEY env var)")
        if missing:
            raise ValueError(f"QCOS credentials missing: {', '.join(missing)}")

    return access_key, secret_key, bool(auto_retry), endpoint


def _coerce_runner_circuit(source: Any) -> Any:
    """Return an object accepted by ``wuyue.plugin.runner.Runner.convert_qasm``.

    TyxonQ's compile pipeline already produces a Qiskit ``QuantumCircuit``.
    For direct-source callers we also accept OpenQASM 2 text and convert it
    with Qiskit, because the official Runner does not accept raw strings.
    """
    if not isinstance(source, str):
        return source
    try:
        from qiskit import qasm2  # type: ignore
    except Exception as exc:  # pragma: no cover - qiskit ships with wuyue
        raise TypeError(
            "QCOS source is OpenQASM 2 text but qiskit.qasm2 is unavailable; "
            "pass a supported circuit object instead"
        ) from exc
    try:
        return qasm2.loads(source)
    except Exception as exc:
        raise TypeError(
            "QCOS source string is not valid OpenQASM 2 and the official "
            "WuYueSDK Runner does not accept raw source text"
        ) from exc


@dataclass
class QCOSTask:
    """Task wrapper for WuYue cloud submissions."""

    id: str
    device: str
    status: str = "queued"
    wuyue_result: Any = field(default=None, repr=False)
    _runner: Any = field(default=None, repr=False)
    async_result: bool = True


def run(
    device: str,
    token: Optional[str] = None,
    *,
    source: Any = None,
    shots: Union[int, Sequence[int]] = 1024,
    **opts: Any,
) -> List[QCOSTask]:
    """Submit a circuit to WuYue cloud via the official WuYueSDK Runner.

    Args:
        device: Device identifier (e.g. "WuYue-QPUSim-FullAmpSim").
        token: Unused, kept for interface compatibility.
        source: Circuit object accepted by WuYueSDK Runner. OpenQASM 2 strings
                are converted to Qiskit circuits before submission.
        shots: Number of measurement shots.
        **opts: Additional options including:
            - access_key, secret_key: Authentication credentials.
            - endpoint: Override the WuYue cloud endpoint.
            - auto_retry: SDK retry flag (default False).
            - timeout: SDK wait timeout in seconds (default 100, 0 for async,
              maximum 3600).
            - task_name, qboson_in_data, matrix_type: Official Runner args.
            - qubits: Explicit qubit count; otherwise inferred from source.

    Returns:
        List containing a single QCOSTask.
    """
    from wuyue.plugin.runner import Runner

    if source is None:
        raise ValueError("QCOS driver requires a circuit (source parameter)")

    backend = device.split("::")[-1] if "::" in device else device
    access_key, secret_key, auto_retry, endpoint = _get_credentials(opts)

    if isinstance(shots, (list, tuple)):
        shots = int(shots[0])
    else:
        shots = int(shots)

    timeout = int(opts.pop("timeout", 100))
    if timeout < 0 or timeout > 3600:
        raise ValueError("timeout must be between 0 and 3600 seconds")

    task_name = opts.pop("task_name", None)
    qboson_in_data = opts.pop("qboson_in_data", None)
    matrix_type = opts.pop("matrix_type", None)

    qc = _coerce_runner_circuit(source)
    qubits = opts.pop("qubits", None)
    if qubits is None:
        qubits = getattr(qc, "num_qubits", None)
    if qubits is None:
        raise ValueError(
            "QCOS driver could not infer qubit count; pass qubits=... explicitly"
        )

    runner = Runner(
        access_key=access_key,
        secret_key=secret_key,
        auto_retry=auto_retry,
        endpoint=endpoint,
    )

    result = runner.run(
        qc=qc,
        shots=shots,
        qubits=int(qubits),
        task_name=task_name,
        device_id=backend,
        qboson_in_data=qboson_in_data,
        matrix_type=matrix_type,
        timeout=timeout,
        **opts,
    )

    task = QCOSTask(
        id=result.get_task_id(),
        device=backend,
        status="completed" if result.get_success() else result.get_status(),
        wuyue_result=result,
        _runner=runner,
        async_result=(timeout == 0),
    )

    return [task]


def get_task_details(task: QCOSTask, token: Optional[str] = None) -> Dict[str, Any]:
    """Get task status and results.

    Args:
        task: QCOSTask object.
        token: Unused.

    Returns:
        Unified result dictionary.
    """
    result = task.wuyue_result

    # If we already have a completed result
    if result is not None and result.get_success():
        return {
            "result": result.get_counts() or {},
            "result_meta": {
                "task_id": result.get_task_id(),
                "device": result.get_device_id(),
                "status": result.get_status(),
                "prob": result.get_prob(),
                "amps": result.get_amps(),
                "raw": result.get_raw_result(),
            },
            "uni_status": "completed",
            "error": "",
        }

    # For async tasks or incomplete results, poll via runner
    if task._runner is not None and task.id:
        try:
            response = task._runner.get_task_result(task.id)
            status_code = response.data.task_status

            status_map = {
                1: "submitted",
                2: "queued",
                3: "running",
                4: "waiting",
                5: "completed",
                6: "failed",
            }
            uni_status = status_map.get(status_code, "unknown")

            counts = {}
            if status_code == 5 and response.data.out_counts:
                import ast
                counts = ast.literal_eval(response.data.out_counts)

            return {
                "result": counts,
                "result_meta": {
                    "task_id": task.id,
                    "device": task.device,
                    "status_code": status_code,
                    "status": getattr(response.data, "task_status", None),
                    "raw": getattr(response, "data", None),
                },
                "uni_status": uni_status,
                "error": "" if status_code != 6 else "Task failed",
            }
        except Exception as e:
            logger.warning(f"Failed to poll task {task.id}: {e}")
            return {
                "result": {},
                "result_meta": {"task_id": task.id},
                "uni_status": "error",
                "error": str(e),
            }

    # Fallback: return whatever we have
    status = "unknown"
    if result is not None:
        status = "failed" if not result.get_success() else "completed"

    return {
        "result": (result.get_counts() if result else {}) or {},
        "result_meta": {
            "task_id": task.id,
            "device": task.device,
            "status": result.get_status() if result else None,
        },
        "uni_status": status,
        "error": "" if status != "failed" else (result.get_status() if result else ""),
    }


def list_devices(token: Optional[str] = None, **kws: Any) -> List[str]:
    """Return known WuYue cloud devices from the central console catalog.

    Returns:
        List of device names with "qcos::" prefix.
    """
    return [f"qcos::{row['id']}" for row in qcos_devices()]
