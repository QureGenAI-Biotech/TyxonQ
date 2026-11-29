from __future__ import annotations

from ..capabilities import ProviderCapabilities, ProviderManifest


MANIFEST = ProviderManifest(
    name="spinq",
    module="tyxonq.platforms.spinq",
    compiler="SpinQCompiler",
    driver="driver",
    topology="get_topology",
    optional_dependencies=("spinqit==0.3.0",),
    capabilities=ProviderCapabilities(
        native_gates=(
            "i", "id", "h", "x", "y", "z", "s", "sdg", "t", "tdg",
            "rx", "ry", "rz", "cx", "cnot", "cy", "cz", "swap", "rzz",
            "ccx", "cswap", "barrier", "measure_z",
        ),
        topology=True,
        layout_stages=("embedded", "runtime"),
        measurement="cloud_automatic",
        local_compilation=True,
        asynchronous=False,
        query=True,
        cancellation=False,
        pulse=True,
        waveforms=("constant",),
    ),
)

SPINQLAB_MANIFEST = ProviderManifest(
    name="spinqlab",
    module="tyxonq.platforms.spinq",
    driver="spinqlab_driver",
    optional_dependencies=("spinqlablink==1.0.2",),
    capabilities=ProviderCapabilities(
        measurement="nmr_experiment",
        asynchronous=False,
        query=True,
        cancellation=False,
        pulse=True,
        waveforms=("constant",),
    ),
)

MANIFESTS = {"spinq": MANIFEST, "spinqlab": SPINQLAB_MANIFEST}


__all__ = ["MANIFEST", "MANIFESTS", "SPINQLAB_MANIFEST"]
