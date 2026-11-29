from __future__ import annotations

from ..capabilities import ProviderCapabilities, ProviderManifest


MANIFEST = ProviderManifest(
    name="lqcloud",
    module="tyxonq.platforms.lqcloud",
    compiler="LQCloudCompiler",
    driver="driver",
    topology="get_topology",
    optional_dependencies=("lqcloud==0.4.2",),
    capabilities=ProviderCapabilities(
        topology=True,
        layout_stages=("runtime", "none"),
        local_compilation=True,
        asynchronous=True,
        cancellation=True,
        pulse=True,
    ),
)
MANIFESTS = {"lqcloud": MANIFEST}

__all__ = ["MANIFEST", "MANIFESTS"]
