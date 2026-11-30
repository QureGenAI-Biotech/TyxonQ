from __future__ import annotations

from ..capabilities import ProviderCapabilities, ProviderManifest


MANIFEST = ProviderManifest(
    name="quafu",
    module="tyxonq.platforms.quafu",
    driver="driver",
    capabilities=ProviderCapabilities(
        local_compilation=True,
        remote_compilation=True,
        asynchronous=True,
        cancellation=False,
        core_output="qasm2",
    ),
)
MANIFESTS = {"quafu": MANIFEST}

__all__ = ["MANIFEST", "MANIFESTS"]
