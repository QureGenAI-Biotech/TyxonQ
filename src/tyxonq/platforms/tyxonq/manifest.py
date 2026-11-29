from __future__ import annotations

from ..capabilities import ProviderCapabilities, ProviderManifest


MANIFEST = ProviderManifest(
    name="tyxonq",
    module="tyxonq.platforms.tyxonq",
    compiler="TyxonQCompiler",
    driver="driver",
    aliases=("default", "native"),
    capabilities=ProviderCapabilities(
        layout_stages=("embedded", "none"),
        local_compilation=True,
        asynchronous=True,
        cancellation=True,
        pulse=True,
        core_output="ir",
    ),
)
MANIFESTS = {"tyxonq": MANIFEST}

__all__ = ["MANIFEST", "MANIFESTS"]
