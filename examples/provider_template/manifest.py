"""Copy this manifest into a provider package and replace the template names."""

from tyxonq.platforms.capabilities import ProviderCapabilities, ProviderManifest


MANIFEST = ProviderManifest(
    name="template",
    module="tyxonq.platforms.template",
    compiler="TemplateCompiler",
    driver="driver",
    topology=None,
    optional_dependencies=(),
    capabilities=ProviderCapabilities(
        native_gates=("h", "x", "rz", "cx", "measure_z"),
        topology=False,
        layout_stages=("none",),
        measurement="inline",
        local_compilation=True,
        asynchronous=False,
        query=True,
        cancellation=False,
    ),
)
MANIFESTS = {"template": MANIFEST}
