from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class ProviderCapabilities:
    """Capabilities implemented by a provider, without implying SDK availability."""

    native_gates: tuple[str, ...] = ()
    topology: bool = False
    layout_stages: tuple[str, ...] = ("none",)
    measurement: str = "inline"
    local_compilation: bool = False
    remote_compilation: bool = False
    asynchronous: bool = True
    batch: bool = False
    query: bool = True
    cancellation: bool = False
    pulse: bool = False
    waveforms: tuple[str, ...] = ()
    core_output: str | None = None


@dataclass(frozen=True)
class ProviderManifest:
    """Static, lightweight description used by the internal registry."""

    name: str
    module: str
    compiler: str | None = None
    driver: str | None = None
    topology: str | None = None
    aliases: tuple[str, ...] = ()
    optional_dependencies: tuple[str, ...] = ()
    capabilities: ProviderCapabilities = field(default_factory=ProviderCapabilities)


__all__ = ["ProviderCapabilities", "ProviderManifest"]
