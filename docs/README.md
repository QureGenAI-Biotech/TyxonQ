# TyxonQ Documentation

This directory contains the Sphinx source for the TyxonQ documentation. The
default documentation is English and is organized around two first-class goals:
hardware-realistic execution and **Quantum Computing Chemistry (QCC)** /
**Quantum AIDD**.

## Build locally

Install documentation dependencies, then build from the repository root:

```bash
python -m pip install -r docs/requirements-doc.txt
python -m sphinx -b html docs/source docs/build/html
```

If the local `pydata_sphinx_theme` build hits a static-asset collision, verify
the content with the basic theme:

```bash
python -m sphinx -b html -D html_theme=basic docs/source docs/build/html
```

Open `docs/build/html/index.html` after a successful build.

## Documentation structure

```text
docs/source/
  index.rst                  Product entry point: QCC, Quantum AIDD, real hardware
  getting_started/           Installation, quickstart and first programs
  hardware/                  Canonical providers, credentials and execution
  quantum_chemistry/         QCC chapter: algorithms, AIDD, QMMM, dynamics
  user_guide/                Circuit, compiler, device, numerics, pulse, QML
  tutorials/                 Beginner, intermediate and advanced tasks
  api/                       Hand-written indexes and generated API pages
  technical_references/      Architecture and dated studies
  developer_guide/           Contribution and extension guides
  faq.rst, glossary.rst, changelog.rst, bibliography.rst
```

`quantum_chemistry/` is a first-level chapter in the root toctree. It contains:

- electronic-structure algorithms and molecular Hamiltonians;
- **Quantum AIDD** data workflows;
- `qmmm.rst` for QM/MM and molecular-dynamics integration;
- `dynamics.rst` for Trotter, pulse, spectral and nonadiabatic dynamics;
- `lucj_sqd.md` for LUCJ initialization and SQD sampling.

Provider documentation is consolidated under `source/hardware/`: one English
page per canonical registry provider. Migration notes are folded into the
matching provider page. RiverONE is documented as a QML integration under
`source/user_guide/qml.rst`.

## Content rules

- Default pages are English only.
- Lead with chemistry and real-hardware relevance; do not present TyxonQ as a
  generic software manual.
- Use canonical provider ids from `src/tyxonq/platforms/registry.py`.
- Keep vendor SDK, TCP and device rules under `platforms/<vendor>/` in code and
  under the matching hardware page in docs.
- Code examples must use current typed APIs:
  `Circuit.compile(platform=..., output=..., basis_gates=..., route=..., optimize=...)`,
  `Circuit.device(provider=..., device=..., shots=...)`,
  `Circuit.run(wait_async_result=...)`.
- Chemistry examples use PySCF molecule objects or builders from
  `tyxonq.applications.chem.molecule`; there is no public `Molecule` class.
- Hardware results are counts first. Do not describe shot count or Hamiltonian
  grouping as compiler passes.
- Benchmarks are point-in-time observations with commands and environment
  details, not CI thresholds.

## Generated API pages

`api/**/generated/*.rst` is produced by Sphinx autosummary from current source
modules. Hand-written API indexes should link to current modules only; do not
restore stale pages for removed namespaces.
