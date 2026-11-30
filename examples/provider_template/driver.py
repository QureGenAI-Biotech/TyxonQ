"""Offline driver contract example; replace storage with the vendor SDK."""

from __future__ import annotations

from typing import Any


_TASKS: dict[str, dict[str, Any]] = {}


def run(device: str, token: str | None = None, **options: Any):
    source = options.get("source")
    if source is None:
        raise ValueError("template driver requires source=CompiledProgram.native")
    task_id = f"template-{len(_TASKS) + 1}"
    _TASKS[task_id] = {"source": source, "shots": int(options.get("shots", 1024))}
    return {"id": task_id, "device": device, "async_result": False}


def get_task_details(task: Any, token: str | None = None, **options: Any):
    task_id = str(task.get("id"))
    record = _TASKS[task_id]
    return {
        "id": task_id,
        "device": task.get("device"),
        "uni_status": "completed",
        "result": {"counts": {"0": record["shots"]}},
        "result_meta": {"template": True},
        "error": "",
    }


def remove_task(task: Any, token: str | None = None):
    raise NotImplementedError("template provider does not support cancellation")
