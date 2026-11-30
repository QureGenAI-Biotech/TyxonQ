from __future__ import annotations

from importlib import import_module
from typing import cast

from .capabilities import ProviderManifest
from .contracts import DialectCompiler


def _manifest(
    name: str,
    module: str,
    *,
    compiler: str | None = None,
    driver: str = "driver",
    topology: str | None = None,
    aliases: tuple[str, ...] = (),
) -> ProviderManifest:
    return ProviderManifest(
        name=name,
        module=module,
        compiler=compiler,
        driver=driver,
        topology=topology,
        aliases=aliases,
    )


_BUILTINS = (
    _manifest("spinq", "tyxonq.platforms.spinq", compiler="SpinQCompiler", topology="get_topology"),
    _manifest("spinqlab", "tyxonq.platforms.spinq", driver="spinqlab_driver"),
    _manifest("lqcloud", "tyxonq.platforms.lqcloud", compiler="LQCloudCompiler", topology="get_topology"),
    _manifest("guodun", "tyxonq.platforms.guodun", compiler="GuodunCompiler"),
    _manifest("tyxonq", "tyxonq.platforms.tyxonq", compiler="TyxonQCompiler", aliases=("default", "native")),
    _manifest("qcos", "tyxonq.platforms.qcos"),
    _manifest("quafu", "tyxonq.platforms.quafu"),
    _manifest("ibm", "tyxonq.platforms.ibm"),
)

_MANIFESTS = {item.name: item for item in _BUILTINS}
_ALIASES = {alias: item.name for item in _BUILTINS for alias in item.aliases}
_BUILTIN_NAMES = frozenset(_MANIFESTS)
_RESOLVED_MANIFESTS: dict[str, ProviderManifest] = {}
_COMPILERS: dict[str, DialectCompiler] = {}


def canonical_name(provider: str) -> str:
    name = str(provider or "").strip().lower()
    name = _ALIASES.get(name, name)
    if name not in _MANIFESTS:
        raise ValueError(f"Unsupported provider: {provider}")
    return name


def register(manifest: ProviderManifest, *, replace: bool = False) -> None:
    """Register an in-process provider; primarily useful for tests and templates."""

    name = manifest.name.strip().lower()
    if not name or not manifest.module:
        raise ValueError("provider manifest requires name and module")
    if not replace and (name in _MANIFESTS or any(alias in _ALIASES for alias in manifest.aliases)):
        raise ValueError(f"Provider already registered: {name}")
    _MANIFESTS[name] = manifest
    for alias in manifest.aliases:
        _ALIASES[alias.strip().lower()] = name


def unregister(provider: str) -> None:
    name = canonical_name(provider)
    manifest = _MANIFESTS.pop(name)
    _COMPILERS.pop(name, None)
    for alias in manifest.aliases:
        _ALIASES.pop(alias, None)


def manifests() -> tuple[ProviderManifest, ...]:
    return tuple(_MANIFESTS.values())


def get_manifest(provider: str) -> ProviderManifest:
    name = canonical_name(provider)
    if name not in _BUILTIN_NAMES:
        return _MANIFESTS[name]
    if name not in _RESOLVED_MANIFESTS:
        descriptor = _MANIFESTS[name]
        module = import_module(f"{descriptor.module}.manifest")
        _RESOLVED_MANIFESTS[name] = module.MANIFESTS[name]
    return _RESOLVED_MANIFESTS[name]


def _load_attr(manifest: ProviderManifest, attr: str | None, *, suffix: str = ""):
    if not attr:
        return None
    try:
        if ":" in attr:
            module_name, attr_name = attr.split(":", 1)
        else:
            module_name = f"{manifest.module}{suffix}"
            attr_name = attr
        return getattr(import_module(module_name), attr_name)
    except ImportError as exc:
        dependencies = ", ".join(manifest.optional_dependencies) or "provider dependencies"
        raise ImportError(
            f"Provider {manifest.name!r} requires {dependencies}: {exc}"
        ) from exc


def get_compiler(provider: str) -> DialectCompiler | None:
    name = canonical_name(provider)
    if name not in _COMPILERS:
        manifest = get_manifest(name)
        factory = _load_attr(manifest, manifest.compiler)
        if factory is None:
            return None
        _COMPILERS[name] = cast(
            DialectCompiler, factory() if isinstance(factory, type) else factory
        )
    return _COMPILERS[name]


def get_driver(provider: str):
    manifest = get_manifest(provider)
    if not manifest.driver:
        raise ValueError(f"Provider {manifest.name!r} does not provide a driver")
    return import_module(f"{manifest.module}.{manifest.driver}")


def get_topology(provider: str):
    manifest = get_manifest(provider)
    return _load_attr(manifest, manifest.topology)


__all__ = [
    "canonical_name",
    "get_compiler",
    "get_driver",
    "get_manifest",
    "get_topology",
    "manifests",
    "register",
    "unregister",
]
