from __future__ import annotations

import os

from ..capabilities import ProviderCapabilities, ProviderManifest


BASE_URL = os.getenv("TYXONQ_BASE_URL", "https://api.tyxonq.com/qau-cloud/tyxonq/")
API_VERSION = os.getenv("TYXONQ_API_VERSION", "v1")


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

__all__ = ["BASE_URL", "API_VERSION", "MANIFEST", "MANIFESTS"]
