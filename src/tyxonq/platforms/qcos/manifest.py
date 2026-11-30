from __future__ import annotations

from ..capabilities import ProviderCapabilities, ProviderManifest


MANIFEST = ProviderManifest(
    name="qcos",
    module="tyxonq.platforms.qcos",
    driver="driver",
    optional_dependencies=("wuyue>=1.1,<2",),
    capabilities=ProviderCapabilities(
        local_compilation=True,
        asynchronous=True,
        cancellation=False,
        core_output="qiskit",
    ),
)
MANIFESTS = {"qcos": MANIFEST}

__all__ = ["MANIFEST", "MANIFESTS"]
