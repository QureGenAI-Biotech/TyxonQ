from __future__ import annotations

from ..capabilities import ProviderCapabilities, ProviderManifest


MANIFEST = ProviderManifest(
    name="ibm",
    module="tyxonq.platforms.ibm",
    driver="driver",
    capabilities=ProviderCapabilities(
        asynchronous=False,
        query=False,
        cancellation=False,
    ),
)
MANIFESTS = {"ibm": MANIFEST}

__all__ = ["MANIFEST", "MANIFESTS"]
