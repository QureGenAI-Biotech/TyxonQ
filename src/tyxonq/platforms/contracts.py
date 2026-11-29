from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

from .compilation import CompiledProgram


@runtime_checkable
class DialectCompiler(Protocol):
    def compile(self, circuit: Any, **options: Any) -> CompiledProgram: ...

    def validate(self, program: CompiledProgram) -> None: ...


class TopologyProvider(Protocol):
    def __call__(self, device: str, token: str | None = None, **options: Any) -> dict[str, Any] | None: ...


class DeviceDriver(Protocol):
    def run(self, device: str, token: str | None = None, **options: Any) -> Any: ...

    def get_task_details(self, task: Any, token: str | None = None, **options: Any) -> dict[str, Any]: ...


class TaskHandle(Protocol):
    id: Any
    device: str
    async_result: bool


class ProviderPlugin(Protocol):
    def compiler(self) -> DialectCompiler | None: ...

    def driver(self) -> DeviceDriver | None: ...

    def topology(self) -> TopologyProvider | None: ...


__all__ = ["DeviceDriver", "DialectCompiler", "ProviderPlugin", "TaskHandle", "TopologyProvider"]
