from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from types import MappingProxyType
from typing import Any, Mapping


class LayoutStage(str, Enum):
    EMBEDDED = "embedded"
    RUNTIME = "runtime"
    NONE = "none"


def _mapping(value: Mapping[str, Any] | None) -> Mapping[str, Any]:
    return MappingProxyType(dict(value or {}))


def _indices(values: tuple[int, ...], field_name: str) -> None:
    if any(isinstance(value, bool) or not isinstance(value, int) or value < 0 for value in values):
        raise ValueError(f"{field_name} must contain non-negative integers")
    if len(set(values)) != len(values):
        raise ValueError(f"{field_name} must not contain duplicates")


@dataclass(frozen=True)
class LayoutSpec:
    stage: LayoutStage | str = LayoutStage.NONE
    logical_to_physical: tuple[int, ...] = ()
    runtime_layout: tuple[int, ...] = ()
    final_layout: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "stage", LayoutStage(self.stage))
        for name in ("logical_to_physical", "runtime_layout", "final_layout"):
            values = tuple(getattr(self, name))
            object.__setattr__(self, name, values)
            _indices(values, name)
        if self.stage is LayoutStage.RUNTIME and not self.runtime_layout and not self.logical_to_physical:
            raise ValueError("runtime layout requires runtime_layout or logical_to_physical")
        if self.stage is LayoutStage.NONE and (self.logical_to_physical or self.runtime_layout):
            raise ValueError("layout mappings require an embedded or runtime stage")


@dataclass(frozen=True)
class MeasurementSpec:
    qubits: tuple[int, ...] = ()
    mapping: tuple[tuple[int, int], ...] = ()
    mode: str = "inline"
    options: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "qubits", tuple(self.qubits))
        _indices(self.qubits, "measurement qubits")
        mapping = tuple((int(logical), int(classical)) for logical, classical in self.mapping)
        object.__setattr__(self, "mapping", mapping)
        if any(logical < 0 or classical < 0 for logical, classical in self.mapping):
            raise ValueError("measurement mapping must contain non-negative integers")
        object.__setattr__(self, "options", _mapping(self.options))


@dataclass(frozen=True)
class CompiledProgram:
    """A hardware-targeted native program and its execution metadata."""

    native: Any
    provider: str
    device: str = ""
    kind: str = "gate"
    device_rule: Mapping[str, Any] = field(default_factory=dict)
    layout: LayoutSpec = field(default_factory=LayoutSpec)
    measurements: MeasurementSpec = field(default_factory=MeasurementSpec)
    runtime_options: Mapping[str, Any] = field(default_factory=dict)
    extensions: Mapping[str, Any] = field(default_factory=dict)
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.native is None:
            raise ValueError("CompiledProgram.native must not be None")
        object.__setattr__(self, "provider", str(self.provider).strip().lower())
        if not self.provider:
            raise ValueError("CompiledProgram.provider must not be empty")
        if self.kind not in ("gate", "pulse"):
            raise ValueError("CompiledProgram.kind must be 'gate' or 'pulse'")
        object.__setattr__(self, "device", str(self.device or ""))
        object.__setattr__(self, "device_rule", _mapping(self.device_rule))
        object.__setattr__(self, "runtime_options", _mapping(self.runtime_options))
        object.__setattr__(self, "extensions", _mapping(self.extensions))
        object.__setattr__(self, "metadata", _mapping(self.metadata))

    def validate(self) -> None:
        """Validate cross-field invariants immediately before submission."""

        if self.layout.stage is LayoutStage.RUNTIME:
            layout = self.layout.runtime_layout or self.layout.logical_to_physical
            if not layout:
                raise ValueError("runtime layout cannot be empty")
        if self.measurements.mode == "provider" and not self.measurements.qubits:
            raise ValueError("provider-managed measurement requires measurement qubits")


__all__ = ["CompiledProgram", "LayoutSpec", "LayoutStage", "MeasurementSpec"]
