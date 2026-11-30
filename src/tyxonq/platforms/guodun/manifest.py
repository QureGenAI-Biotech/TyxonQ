from __future__ import annotations

from ..capabilities import ProviderCapabilities, ProviderManifest


MANIFEST = ProviderManifest(
    name="guodun",
    module="tyxonq.platforms.guodun",
    compiler="GuodunCompiler",
    driver="driver",
    optional_dependencies=("cqlib==1.3.11",),
    capabilities=ProviderCapabilities(
        native_gates=("x", "h", "rz", "cz", "measure"),
        layout_stages=("embedded",),
        local_compilation=True,
        asynchronous=True,
        cancellation=True,
        pulse=True,
    ),
)
MANIFESTS = {"guodun": MANIFEST}

__all__ = ["MANIFEST", "MANIFESTS"]
