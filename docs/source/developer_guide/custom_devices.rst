Custom Hardware Platforms
=========================

TyxonQ hardware integrations are provider-cohesive packages under
``src/tyxonq/platforms/``. A provider owns its dialect compiler, lowering, SDK
driver, topology adapter, configuration and pulse adaptation. Device-independent
algorithms remain in the compiler and IR cores.

.. contents:: Table of Contents
   :local:
   :depth: 2

Architecture
============

Compilation has two explicit layers:

.. code-block:: text

   Circuit / Pulse IR
       -> compiler/api.py
          -> optional common IR compilation (GateCompiler)
          -> platforms/<provider>/compiler.py
             -> target capabilities and topology
             -> hardware-aware GateCompiler routing/layout/optimization
             -> native lowering
          -> CompiledProgram
       -> platforms/execution.py
          -> validation, submission, query and optional wait
       -> existing DeviceTask and counts-first postprocessing

``compiler/api.py`` remains the only compilation orchestrator. The internal
Registry resolves implementations lazily; it is not a second compilation API.
There is intentionally no ``platforms.compile()`` or ``platforms.run()`` path
that bypasses the common compiler.

Provider Layout
===============

A typical provider contains only the modules it actually implements:

.. code-block:: text

   src/tyxonq/platforms/example/
   ├── __init__.py          # Export manifest, compiler and topology hooks
   ├── manifest.py          # Name, aliases, dependencies and real capabilities
   ├── compiler.py          # Target preparation, core delegation, CompiledProgram
   ├── lowering.py          # Optional native SDK/text translation
   ├── topology.py          # Optional read-only device discovery
   ├── driver.py            # Submit, query and optional cancellation
   └── waveform_adapter.py  # Optional provider-specific pulse boundary

Do not put SDK-specific code in ``compiler/gate_compiler/`` or the device-neutral
IR. Do not duplicate generic decomposition or routing in a provider package.

Manifest and Lazy Loading
=========================

A manifest derives from ``ProviderManifest`` and ``ProviderCapabilities`` in
``tyxonq.platforms.capabilities``. Declare only implemented behavior:

- ``compiler`` and ``driver`` name modules or factories loaded on first use.
- ``topology`` is optional; absence means that local topology routing is not
  available.
- ``layout_stages`` distinguishes ``embedded``, ``runtime`` and ``none``.
- ``optional_dependencies`` produce a provider-specific ImportError when absent.
- ``core_output`` selects a common core representation for driver-only providers
  such as QCOS and Quafu, without inventing vendor-local algorithms.

Built-ins have lightweight descriptors in ``tyxonq/platforms/registry.py``.
Third-party entry-point discovery is not currently enabled. Tests and local
experiments may use ``tyxonq.platforms.register(manifest)`` and must unregister
their fake provider afterwards.

Dialect Compiler
================

A dialect compiler accepts TyxonQ IR, calls ``GateCompiler`` for common and
hardware-aware passes, then returns ``CompiledProgram`` from
``tyxonq.platforms.compilation``. Its optional ``prepare()`` hook resolves the
target topology and separates compile-time options from runtime options.

``CompiledProgram`` contains:

- ``native``: the SDK object or native text accepted by the driver;
- ``provider``, ``device`` and ``kind``;
- a compact ``device_rule`` actually used for compilation;
- ``LayoutSpec`` and ``MeasurementSpec``;
- credential-free runtime options and bounded provider metadata.

A compiler may also implement ``validate(program)`` for native invariants. Common
validation and this hook both run before submission. Disabling optional common
optimization must not disable mandatory native decomposition or routing.

See ``examples/provider_template/compiler.py`` for a minimal implementation and
``tests/platform/test_contracts.py`` for an offline end-to-end test.

Driver and Tasks
================

Drivers plug into the existing ``tyxonq.devices.base`` public boundary through
the platform Registry. They preserve existing task wrappers and result formats.
Synchronous providers may return results immediately; asynchronous providers are
not forced to wait. Unsupported query or cancellation operations must raise
``NotImplementedError`` rather than returning a placeholder success value.

Topology discovery uses the shared memory and disk TTL cache in
``devices/hardware/topology.py``. Cache data lives under
``devices/hardware/cache/<provider>/`` and can be redirected with
``TYXONQ_TOPOLOGY_CACHE_DIR``. Provider packages must not implement a second
cache.

Testing and Credentials
=======================

Every provider needs offline tests for lowering, compilation delegation, driver
submission, topology degradation and result normalization. SDK imports must be
lazy so unrelated platforms remain usable without that SDK.

Live tests require an explicit provider-specific opt-in and credentials. Never
run them as part of the default suite. Do not store credentials in
``CompiledProgram`` or log complete provider responses.

Migration Boundary
==================

The old ``compiler/platforms/`` tree and provider directories under
``devices/hardware/`` have been removed. Internal imports must use
``tyxonq.platforms.<provider>``. Public compilation dictionaries, ``DeviceTask``
behavior and counts-first results remain unchanged.

Waveform definitions live in ``core/ir/waveforms.py``. Existing public imports
such as ``from tyxonq import waveforms`` continue to alias that module.
