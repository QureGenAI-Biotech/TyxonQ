from __future__ import annotations

from typing import Any

from .compilation import CompiledProgram
from .registry import get_compiler


def validate(program: CompiledProgram) -> None:
    program.validate()
    compiler = get_compiler(program.provider)
    validator = getattr(compiler, "validate", None)
    if callable(validator):
        validator(program)


def execute(
    program: CompiledProgram,
    *,
    device: str | None = None,
    shots: int = 1024,
    **options: Any,
):
    """Submit an already compiled program through the existing public task boundary."""

    validate(program)
    from ..devices import base as device_base

    run_options = dict(program.runtime_options)
    run_options.update(options)
    return device_base.run(
        provider=program.provider,
        device=device or program.device,
        source=program.native,
        shots=shots,
        **run_options,
    )


def query(task: Any, **options: Any) -> dict[str, Any]:
    from ..devices import base as device_base

    return device_base.get_task_details(task, **options)


def cancel(task: Any) -> Any:
    from ..devices import base as device_base

    return device_base.remove_task(task)


__all__ = ["cancel", "execute", "query", "validate"]
