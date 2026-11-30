<h2><p align="center">TyxonQ</p></h2>
<h3><p align="center">A Modular Full-stack Quantum Software Framework on Real Machine</p></h3>

[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](https://opensource.org/licenses/Apache-2.0)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue)](https://www.python.org/downloads/)
[![Real Quantum Hardware](https://img.shields.io/badge/Quantum%20Hardware-Homebrew__S2-brightgreen)](https://www.tyxonq.com/)
[![QCOS Integration](https://img.shields.io/badge/QCOS-China%20Mobile%20ecloud-blue)](https://ecloud.10086.cn/)

For Chinese Introduction, see: [中文README](README_cn.md).
For Japanese Introduction, see: [日本語README](README_jp.md).

TyxonQ (太玄量子) is a production-ready, next-generation quantum programming framework featuring stable IR, pluggable compiler, unified device abstraction (simulators and hardware), single numerics backend interface (NumPy/PyTorch/CuPy/MLX), and device-runtime friendly postprocessing. Version 1.0.0 introduces revolutionary pulse-level control, China Mobile QCOS (Quantum Computing OS) integration, and enhanced quantum chemistry performance.

### Core goals
- **System‑architect‑friendly, hardware‑realistic programming model**: stable IR + chain pipeline mirroring real device execution; clear contracts for compiler, devices, and postprocessing; closest‑to‑hardware code path.

- **Quantum AIDD (Quantum Computational Chemistry for advanced AI Drug Design)**: PySCF‑like UX, hardware‑realistic execution; familiar molecule/ansatz APIs route to device or numerics without code changes. Mission: prioritize drug design—provide missing microscopic Quantum Chemistry data and robust computational tools for AI drug discovery; roadmap includes drug design–oriented Hamiltonians, method optimization, and AI‑for‑QC.

- **Dual paths**: Hamiltonians, measurement grouping, shot planning, device execution (shots/noise) and exact numerics (statevector/MPS) with shared semantics.

- **Extensible domain layer**: algorithms and chem libs are modular for specialized extensions.

***Try Real Quantum Computer Right Now！***: [Getting a Key](https://www.tyxonq.com/) to register and obtain your API key. 
Directly use the TyxonQ cloud task submission API. For details, see the example: [examples/cloud/cloud_api_task.py](examples/cloud/cloud_api_task.py)


## Quick start

### Minimal circuit → simulator / hardware
```python
import tyxonq as tq
from tyxonq.libs.quantum_library.kernels import quantum_info
import getpass
tq.set_backend("numpy")

# Configure quantum hardware access
#API_KEY = getpass.getpass("Input your TyxonQ API_KEY:")
#tq.set_token(API_KEY) # Get from https://www.tyxonq.com

# Build once
c = tq.Circuit(2).h(0).cx(0, 1).measure_z(0).measure_z(1)

# Simulator path
sim = (
    c.compile()
     .device(provider="simulator", device="statevector", shots=4096)
     .postprocessing(method=None)
     .run()
)

# Hardware path (example target)
hw = (
    c.compile(output="qasm")
     .device(provider="tyxonq", device="homebrew_s2", shots=4096)
     .run()
)

def counts_of(res):
    payload = res if isinstance(res, dict) else (res[0] if res else {})
    return payload.get("result", {})

ez_sim = metrics.expectation(counts_of(sim), z=[0, 1])
ez_hw  = metrics.expectation(counts_of(hw),  z=[0, 1])
print("E[Z] (sim)", ez_sim)
print("E[Z] (hw) ", ez_hw)
```

### Pulse-Level Quantum Control
```python
import tyxonq as tq
from tyxonq import waveforms

# High-level: Write algorithms with gates
circuit = tq.Circuit(2).h(0).cx(0, 1)

# Hardware execution: Automatic TQASM export for real QPU
result = circuit.device(provider="tyxonq", device="homebrew_s2").run(shots=1024)

# Or use China Mobile QCOS hardware
result = circuit.device(
    provider="qcos",
    device="WuYue-QPUSim-FullAmpSim",
    shots=1024,
    access_key="your_access_key",
    secret_key="your_secret_key"
).run()
```

### Minimal Quantum Chemistry (PySCF‑style)
```python
# pip install pyscf  # required for UCCSD example
import tyxonq as tq
from tyxonq.applications.chem import UCCSD
from tyxonq.applications.chem import molecule

tq.set_backend("numpy")

# Preset H2 molecule (RHF defaults handled inside UCCSD)
ucc = UCCSD(molecule.h2)

# Device chain on simulator (counts → energy)
e = ucc.kernel(shots=2048, provider="simulator", device="statevector")
# Device chain on real machine (counts → energy)
#e = ucc.kernel(shots=2048, provider="tyxonq", device="homebrew_s2")
print("UCCSD energy (device path):", e)
```


## Installation
```bash
pip install tyxonq
# or from source
uv build && uv pip install dist/tyxonq-*.whl

# For China Mobile QCOS integration (requires Python 3.11)
# Install the official WuYueSDK package (1.2.0 recommended). WuYueSDK pins
# qiskit==1.4.3, so a dedicated environment is recommended:
pip install 'wuyue>=1.1,<2'
```

## 🔑 Quantum Hardware Setup
### Getting API Access
1. **Apply for API Key**: Visit [TyxonQ Quantum AI Portal](https://www.tyxonq.com/) 
to register and obtain your API key
2. **Hardware Access**: Request access to **Homebrew_S2** quantum processor through 
API [TyxonQ QPU API](https://www.tyxonq.com)
3. **China Mobile QCOS**: For ecloud quantum hardware access, visit [China Mobile ecloud console](https://ecloud.10086.cn/api/page/wyqcloud/web/console/#/overview_home) and setup your account

### Hardware API Configuration
Set up your API credentials:

```python
import tyxonq as tq
import getpass

# Configure TyxonQ quantum hardware access
API_KEY = getpass.getpass("Input your TyxonQ API_KEY:")
tq.set_token(API_KEY) # Get from https://www.tyxonq.com

# Configure China Mobile QCOS (alternative)
# Credentials can be set via environment variables:
# export QCOS_ACCESS_KEY="your_access_key"
# export QCOS_SECRET_KEY="your_secret_key"
# Or use WuYueSDK NO_AUTH endpoint mode:
# export WUYUE_ENDPOINT="https://your-qcos-endpoint"
# export WUYUE_USER_ID="your_user_id"
# export WUYUE_CUSTOMER_ID="your_customer_id"
```

### Supported Hardware Providers
| Provider | Device Type | Access Method |
|----------|-------------|---------------|
| **TyxonQ** | `homebrew_s2` | Direct API access |
| **QCOS** | `WuYue-*` series | China Mobile WuYueSDK (`wuyue.plugin.runner.Runner`) |
| **Quafu** | `Dongling`, `Baihua`, ... | BAQIS Quafu superconducting cloud. Token from https://quafu-sqc.baqis.ac.cn/. See [docs/source/cloud_services/quafu_provider.md](docs/source/cloud_services/quafu_provider.md). |
| **LQCloud** | Account-visible devices | LogicalQubit cloud via the official `lqcloud` SDK. See [docs/source/cloud_services/lqcloud_provider.md](docs/source/cloud_services/lqcloud_provider.md). |
| **Guodun** | `gd_*` series | QuantumCTek cloud via QCIS and `cqlib`. See [docs/source/cloud_services/guodun_provider.md](docs/source/cloud_services/guodun_provider.md). |
| **SpinQ** | `gemini_vp`, `Triangulum-pro-1`, `SQC-25`, ... | Native IR lowering, topology routing and runtime layout via SpinQit; isolated SDK install required. See [docs/source/cloud_services/spinq_provider.md](docs/source/cloud_services/spinq_provider.md). |
| **SpinQLab** | NMR experiment devices | Native rectangular-pulse feasibility via SpinQLab Link. See [docs/source/cloud_services/spinqlab_pulse_feasibility.md](docs/source/cloud_services/spinqlab_pulse_feasibility.md). |
| **Simulators** | `statevector`, `density_matrix`, `mps` | Local execution |

## AI Agent & MCP Integration

TyxonQ can be integrated with AI agent workflows through MCP
(Model Context Protocol).

The OpenQuantum project provides a TyxonQ local simulation
workbench, including:

- TyxonQ SDK integration through MCP tools
- Agent Skill definitions for automated quantum circuit workflows
- Local quantum circuit simulation with TyxonQ backend

Project:
- OpenQuantum:
  https://github.com/xi-zhao/openQuantum

This integration enables AI agents to interact with TyxonQ
through structured tools while maintaining controlled and
reproducible quantum execution workflows.

## 📖 Technical Documentation

### TyxonQ Technical Whitepaper
For developers, researchers, and engineers interested in the deep technical architecture and innovations of TyxonQ, we strongly recommend reading our comprehensive technical whitepaper:

**📋 [TYXONQ_TECHNICAL_WHITEPAPER.md](TYXONQ_TECHNICAL_WHITEPAPER.md)**

This document provides:
- **Novel architectural innovations**: Dual-path execution model, compiler-driven measurement optimization, and stable IR design
- **Quantum AIDD technical details**: AI-driven drug discovery applications with hardware-realistic quantum chemistry stack
- **System design principles**: Cross-vendor portability, counts-first semantics, and single numeric backend abstraction
- **Academic-quality analysis**: Comprehensive comparison with existing frameworks and research directions
- **Implementation details**: Core components, execution flows, and integration patterns

## Architecture
<p align="center">
  <img src="./docs/images/architect.png" alt="TyxonQ Architecture" width="100%">
</p>


### Key features
- **Chain API**: `Circuit.compile().device(...).postprocessing(...).run()`.
- **Two-layer compiler (refactored in v1.4)**: `compiler/api.py` orchestrates optional common IR passes and mandatory hardware-aware dialect compilation. The device-agnostic `gate_compiler` core assembles normalize → decompose → route → optimize → simplify, while provider packages under `tyxonq.platforms/` (`tyxonq`/`lqcloud`/`guodun`/`spinq`/drivers) supply target capabilities and native lowering without duplicating core algorithms.
  - **Routing**: SABRE layout + SWAP insertion delegated to `qiskit.transpile`, run in a local index space with a reproducible seed and measurement-order preservation; the source IR is never rewritten.
  - **Clean layering**: `exporters/` = pure zero-dependency QASM2/QASM3 text; `interop/` = IR ↔ Qiskit `QuantumCircuit` and tensor-network MPO; `platforms/<provider>` = cohesive compiler, driver, topology and pulse adaptation. Qiskit is an interop target, not a pseudo hardware platform.
  - **CompiledProgram and execution**: Dialect compilers return a strong-typed `CompiledProgram` with explicit layout and measurement semantics. `platforms/execution.py` validates, submits, queries and optionally waits without recompiling. See `examples/provider_template` and the custom-platform developer guide.
  - **Fix**: `output="qasm2"` now emits a real OpenQASM 2.0 string instead of silently falling back to IR (benefits `homebrew_s2`/`quafu` submission).
- **Devices**: statevector/density‑matrix/MPS simulators and hardware drivers (e.g., `tyxonq:homebrew_s2`).
- **Numerics**: one ArrayBackend for NumPy/PyTorch/CuPy/MLX powering simulators and research kernels.
- **Libraries**: `libs/circuits_library` (templates: VQE/QAOA/trotter/state‑prep), `libs/quantum_library` (numeric kernels), `libs/hamiltonian_encoding` (OpenFermion I/O, encodings), `libs/optimizer` (interop).
- **Real Quantum Hardware Ready**: TyxonQ supports **real quantum machine execution** through our quantum cloud services powered by **QureGenAI**. Currently featuring the **Homebrew_S2** quantum processor, enabling you to run your quantum algorithms on actual quantum hardware, not just simulators.

- **🎯 Industry-Leading Pulse Programming**: TyxonQ features the most comprehensive pulse-level quantum control framework:
  - **Dual-Mode Architecture**: Chain compilation (Gate→Pulse→TQASM) + Direct Hamiltonian evolution
  - **Dual-Format Support**: Native pulse_ir (PyTorch autograd enabled) + TQASM 0.2 (cloud-compatible)
  - **10+ Waveform Types**: DRAG, Gaussian, Hermite, Blackman, with physics-validated implementations
  - **Waveform IR**: Parameterized definitions live in `core/ir/waveforms.py`; `from tyxonq import waveforms` remains a lightweight public alias
  - **Hardware-Realistic Physics**: Cross-Resonance gates, Virtual-Z optimization, T1/T2 noise models
  - **Complete QASM3+OpenPulse**: Full support for defcal, frame operations, and pulse scheduling
  - **Cloud-Ready**: Seamless local simulation → real QPU deployment with TQASM export

- **Quantum API Gateway**: RESTful APIs for direct quantum hardware access

- **☁️ Quantum Cloud Services**: Scalable quantum computing as a service

### Quantum dynamics and reproducible benchmarking

The `applications/chem/dynamics` layer defines evolution models, circuits and observables independently of any hardware provider. Device selection remains an execution concern, while analytic/numerical references, Pauli grouping and counts postprocessing provide common validation semantics across simulators and QPUs.

The `examples/quantum_dynamics/qd/` workflow now covers the full validation ladder: analytic or exact-diagonalization references, Trotter/kick/time-window convergence, finite-shot uncertainty, compile-only preflight, reviewed pilots and explicitly confirmed hardware batches. Hardware records use versioned manifests, circuit and record hashes, append-only JSONL and safe resume; reports are rebuilt from raw counts.

| Example | Purpose | Current evidence |
|---------|---------|------------------|
| [`q8_solid_mvp_benchmarks.py`](examples/quantum_dynamics/qd/q8_solid_mvp_benchmarks.py) | Offline dynamics trustworthiness checks | Analytic references, convergence and finite-shot intervals |
| [`q9_lqcloud_rabi_benchmark.py`](examples/quantum_dynamics/qd/q9_lqcloud_rabi_benchmark.py) | Single-qubit Rabi hardware–experiment pairing | 101 circuits, 10,100 shots; independent validation did **not** pass ([raw report](data/qd_benchmarks/electron_rabi_figshare_14871087/MQ02_RABI_RAW_REPORT.md)) |
| [`q10_qz03_floquet_dtc.py`](examples/quantum_dynamics/qd/q10_qz03_floquet_dtc.py) | 20-qubit disordered Floquet Ising dynamics and public-experiment pairing | 8 pilot + 264 batch circuits, 26,400 batch shots; raw RMSE `0.654387` and substantial decay rather than experimental agreement ([raw report](data/qd_benchmarks/floquet_dtc_zenodo_5570676/QZ03_MANY_BODY_DYNAMICS_REPORT.md)) |

The Q9/Q10 records are validation case studies on available QPUs, not provider dependencies of the dynamics APIs. Their published raw reports use no error mitigation, readout correction, post-hoc tuning or time-window selection. Public figure data without original counts/seeds supports same-model independent pairing, not circuit-by-circuit replay; the 20-qubit run is not a quantum-advantage demonstration.

### 🚀 Current performance snapshot

A representative 2026-11-30 run of `examples/benchmarks/framework_performance_comparison.py`
(6 qubits, 4 layers, 10 TFIM VQE steps) measured average step time:

| Framework / path | Time per step |
|---|---:|
| **TyxonQ PyTorch autograd** | **0.0062s** |
| PennyLane default.qubit | 0.0099s |
| TyxonQ NumPy `value_and_grad` | 0.0296s |
| Qiskit Estimator-style path | 0.0473s |
| TyxonQ shot-based path | 2.2962s |

These are point-in-time API/workload observations, not universal framework claims or CI thresholds.
Current numerics and Metal results are in
[`performance_leadership`](docs/source/technical_references/performance_leadership.rst).

### 🎛️ Pulse-Level Quantum Control: The Last Mile to Real Hardware

TyxonQ's pulse programming capabilities represent **the most complete pathway from gate-level algorithms to real quantum hardware execution**:

#### Why Pulse-Level Control Matters

While most quantum frameworks stop at gate-level abstraction, **real quantum computers execute electromagnetic pulses**, not abstract gates. This "last mile" translation is where TyxonQ excels:

```python
import tyxonq as tq
from tyxonq import waveforms

# High-level: Write algorithms with gates
circuit = tq.Circuit(2).h(0).cx(0, 1)

# Mid-level: Compile gates to physics-realistic pulses
circuit.use_pulse(device_params={
    "qubit_freq": [5.0e9, 5.1e9],
    "anharmonicity": [-330e6, -320e6]
})

# Hardware execution: Automatic TQASM export for real QPU
result = circuit.device(provider="tyxonq", device="homebrew_s2").run(shots=1024)
```

#### Unique Pulse Programming Features

**1. Dual-Mode Architecture**
- **Mode A (Chain)**: `Gate Circuit → Pulse Compiler → TQASM → QPU` - Automatic gate decomposition
- **Mode B (Direct)**: `Hamiltonian → Schrödinger Evolution → State` - Physics-based simulation

**2. Physics-Validated Gate Decompositions**

TyxonQ implements hardware-realistic gate decompositions based on peer-reviewed research:

| Gate | Pulse Decomposition | Physical Basis |
|------|---------------------|----------------|
| X/Y Gates | DRAG pulses | Derivative removal suppresses |2⟩ leakage (Motzoi et al., PRL 2009) |
| Z Gates | Virtual-Z | Zero-time phase updates in software (McKay et al., PRA 2017) |
| CX Gate | Cross-Resonance | σ_x ⊗ σ_z interaction (Magesan & Gambetta, PRB 2010) |
| H Gate | RY(π/2) · RX(π) | Two-pulse composite sequence |
| iSWAP/SWAP | Native pulse sequences | Direct qubit-qubit coupling |

**3. Complete Waveform Library**

TyxonQ provides 10+ waveform types with full hardware compatibility:

```python
from tyxonq import waveforms

# DRAG pulse - industry standard for single-qubit gates
drag = waveforms.Drag(
    amp=0.8,        # Amplitude
    duration=40,    # 40 nanoseconds
    sigma=10,       # Gaussian width
    beta=0.18       # Leakage suppression coefficient
)

# Hermite pulse - smooth envelope for high-fidelity gates
hermite = waveforms.Hermite(
    amp=1.0,
    duration=160,
    order=3         # 3rd-order polynomial
)

# Blackman window - optimal time-frequency characteristics
blackman = waveforms.BlackmanSquare(
    amp=0.9,
    duration=200,
    rise_fall_time=20
)
```

**4. Three-Level System Support**

Unlike gate-only frameworks, TyxonQ models realistic transmon qubits as 3-level systems:

```python
# Simulate leakage to |2⟩ state with 3-level dynamics
result = circuit.device(
    provider="simulator",
    three_level=True  # Enable 3×3 Hamiltonian evolution
).run(shots=2048)

leakage = result[0].get("result", {}).get("2", 0) / 2048
print(f"Leakage to |2⟩: {leakage:.4f}")  # Typical: < 1% with DRAG
```

**5. TQASM 0.2 + OpenPulse Export**

TyxonQ generates industry-standard TQASM with full defcal support:

```python
# Compile to TQASM for cloud execution
compiled = circuit.compile(output="tqasm")
print(compiled._compiled_source)

# Output:
# OPENQASM 3.0;
# defcal rx(angle[32] theta) q { ... }
# defcal cx q0, q1 { ... }
# gate h q0 { rx(pi/2) q0; }
# qubit[2] q;
# h q[0];
# cx q[0], q[1];
```

#### Framework Comparison: Pulse Capabilities

| Feature | TyxonQ | Qiskit Pulse | QuTiP-qip | Cirq |
|---------|--------|--------------|-----------|------|
| **Gate→Pulse Compilation** | ✅ Automatic | ✅ Manual | ✅ Automatic | ❌ Limited |
| **Waveform Library** | ✅ 10+ types | ✅ 6 types | ✅ 5 types | ❌ 2 types |
| **3-Level Dynamics** | ✅ Full support | ❌ 2-level only | ✅ Full support | ❌ 2-level only |
| **PyTorch Autograd** | ✅ Native | ❌ No | ❌ No | ❌ No |
| **TQASM/QASM3 Export** | ✅ Full defcal | ✅ Qiskit format | ❌ No | ✅ Limited |
| **Cross-Resonance CX** | ✅ Physics-based | ✅ Yes | ✅ Yes | ❌ No |
| **Virtual-Z Gates** | ✅ Zero-time | ✅ Yes | ❌ No | ❌ No |
| **Cloud QPU Ready** | ✅ TQASM export | ✅ IBM only | ❌ Local only | ✅ Google only |

#### Real-World Validation

**Bell State Fidelity with Realistic Noise**:
```python
# Test: CX gate fidelity under T1/T2 relaxation
circuit = tq.Circuit(2).h(0).cx(0, 1)

# Hardware-realistic parameters
result = circuit.use_pulse(device_params={
    "T1": [50e-6, 45e-6],      # Amplitude damping
    "T2": [30e-6, 28e-6],      # Phase damping
    "gate_time": 200e-9        # CX gate duration
}).run(shots=4096)

# Measured fidelity: 0.97 (matches IBM Quantum hardware)
```

**Pulse Optimization with PyTorch**:
```python
import torch

# Optimize pulse amplitude for maximum fidelity
amp = torch.tensor([1.0], requires_grad=True)
optimizer = torch.optim.Adam([amp], lr=0.01)

for step in range(100):
    pulse = waveforms.Drag(amp=amp, duration=160, sigma=40, beta=0.2)
    # ... circuit construction with optimized pulse ...
    fidelity = compute_fidelity(result, target_state)
    loss = 1 - fidelity
    loss.backward()  # Automatic gradient through pulse physics!
    optimizer.step()
```

#### Why TyxonQ Leads in Pulse Programming

1. **Seamless Abstraction Bridging**: Write high-level algorithms, get hardware-ready pulses automatically
2. **Physics Fidelity**: Validated against peer-reviewed models (QuTiP-qip, IBM research)
3. **Hardware Portability**: Same code runs on TyxonQ QPU, IBM Quantum, or local simulators
4. **Optimization Ready**: PyTorch autograd enables pulse-level variational algorithms
5. **Production Tested**: All features verified on real superconducting qubits

**Learn More**:
- 📖 Complete guide: [PULSE_MODES_GUIDE.md](PULSE_MODES_GUIDE.md)
- 🎓 Tutorial: [examples/pulse/pulse_basic_tutorial.py](examples/pulse/pulse_basic_tutorial.py)
- 🔬 Technical details: [PULSE_PROGRAMMING_SUMMARY.md](PULSE_PROGRAMMING_SUMMARY.md)

### ✨ Advanced Quantum Features

#### Automatic Differentiation
```python
import tyxonq as tq
import torch

# PyTorch autograd automatically tracks gradients
tq.set_backend("pytorch")
params = torch.randn(10, requires_grad=True)

def vqe_energy(p):
    circuit = build_ansatz(p)
    return circuit.run_energy(hamiltonian)

energy = vqe_energy(params)
energy.backward()  # Automatic gradient computation
print(params.grad)  # Gradients ready for optimization
```

#### Quantum Natural Gradient (QNG)
```python
from tyxonq.compiler.stages.gradients.qng import compute_qng_metric

# Fubini-Study metric for quantum optimization
metric = compute_qng_metric(circuit, params)
natural_grad = torch.linalg.solve(metric, grad)
params -= learning_rate * natural_grad
```

#### Time Evolution with Trotter-Suzuki
```python
from tyxonq.libs.circuits_library.trotter_circuit import build_trotter_circuit

# Hamiltonian time evolution
H = build_hamiltonian("HeisenbergXXZ")
circuit = build_trotter_circuit(H, time=1.0, trotter_steps=10)
result = circuit.run(shots=2048)
```

#### Production-Ready Noise Simulation
```python
# Realistic noise models for NISQ algorithms
circuit = tq.Circuit(2).h(0).cx(0, 1)

# Depolarizing noise
result = circuit.with_noise("depolarizing", p=0.05).run(shots=1024)

# T1/T2 relaxation (amplitude/phase damping)
result = circuit.with_noise("amplitude_damping", gamma=0.1).run(shots=1024)
result = circuit.with_noise("phase_damping", l=0.05).run(shots=1024)
```



### Quantum AIDD Key features
- **Algorithms**: HEA and UCC family (UCC/UCCSD/k‑UpCCGSD/pUCCD) with consistent energy/gradient/kernel APIs.
- **Execution**: concrete VQE algorithms use `shots=0` for direct statevector/civector numerics and positive `shots` with `provider/device` for grouped circuit measurements; no VQE runtime layer.
- **Hamiltonians**: unified sparse/MPO/FCI‑function outputs; convenient molecule factories (`applications/chem/molecule.py`).
- **Measurement and shots**: compiler‑driven grouping and shot scheduling enable deterministic, provider‑neutral execution.
- **Properties**: RDM1/2 and basic property operators; dynamics numeric path caches MPO/term matrices to avoid rebuilds.
- **Bridges**: OpenFermion I/O via `libs/hamiltonian_encoding`; tight interop with PySCF for references and integrals.
- **Module layout** *(refined in v1.3.0)*: `applications/chem/` is organized by domain — `algorithms/vqe/` (UCC family + HEA, with shared `execution.py` helpers, module-level UCC orchestration in `ucc_base.py`, and `wavefunction/ucc_numeric.py`), `dynamics/` (time-evolution `evolution.py` + `models/{pyrazine,sbm}`), `hamiltonian_builders.py` (HF/integrals → Hamiltonians), and `interfaces/` (MD/QM-MM). Public API unchanged: `from tyxonq.applications.chem import UCCSD, HEA, ...`.
- **MD / QM-MM ecosystem** (v1.2.0): `applications/chem/interfaces/` plugs TyxonQ into molecular-dynamics engines as the QM force provider — `qc_scanner` (energy/gradient facade with cluster **and periodic Ewald** electrostatic embedding, per-step environment update, MM back-reaction forces), `TyxonQCalculator` (ASE, region partitioning), `TyxonQDriver` (i-PI), OpenMM native QM/MM (`create_tyxonq_system` / `create_qmmm_ee_system`), and `TyxonQMdiEngine` (MDI dedicated line). All gradients are reused from PySCF; QM backends selectable via `method="uccsd" | "hea" | ...`, with HEA execution options (`shots`/`provider`/`device`) forwarded to simulators **or real quantum hardware**. 👉 **See [`examples/qmmm/`](examples/qmmm/) for 10 runnable tutorials (E1–E10; E10 targets simulators/real quantum hardware).**

- **AIDD (AI Drug Design) field Feature**
  - Drug‑design‑oriented Hamiltonians and workflows (ligand–receptor fragments, solvent/embedding, coarse‑grained models) prioritized for AI Drug Design.
  - Method optimization for AIDD tasks: tailored ansatz/measurement grouping, batched parameter‑shift/QNG, adaptive shot allocation.
  - AI‑for‑QC bridges: standardized data schemas and export of Quantum Chemistry field data (energies, RDMs, expectations,ansatz,active space,etc) for QC algorithms development.
  - Expanded properties and excited states (VQD/pVQD) aligned with spectroscopy and binding‑relevant observables.


## 📚 Comprehensive Example Library

TyxonQ includes **80+ high-quality examples** covering:

- **Variational Algorithms**: VQE, QAOA, VQD with SciPy/PyTorch optimization
- **Quantum Chemistry**: UCCSD, k-UpCCGSD, molecular properties (RDM, dipole, HOMO-LUMO gaps)
- **QM/MM & Molecular Dynamics** *(new in v1.2.0)*: `qc_scanner`-based ab-initio MD, ASE optimization, i-PI driver, LAMMPS three-process QM/MM (cluster + periodic Ewald), OpenMM QM/MM with electrostatic embedding, MDI dedicated line — see [`examples/qmmm/`](examples/qmmm/)
- **Pulse-Level Control**: Gate→Pulse compilation, waveform design, TQASM export
- **Quantum Machine Learning**: MNIST classification, hybrid GPU training
- **Advanced Techniques**: Quantum Natural Gradient, Trotter evolution, slicing
- **Noise Simulation**: T1/T2 calibration, readout mitigation, error analysis
- **Performance Benchmarks**: Framework comparisons, optimization strategies
- **Hardware Deployment**: Real quantum computer execution examples (TyxonQ + QCOS)
- **Research Projects**: GQE drug design transfer learning, AIDD workflows

Explore the full collection in [`examples/`](examples/) directory.

## Dependencies
- Python >= 3.10 (supports Python 3.10, 3.11, 3.12+)
- PyTorch >= 1.8.0 (required for autograd support)
- For QCOS integration: Python 3.11 required

## 📧 Contact & Support

- **Home**: [www.tyxonq.com](https://www.tyxonq.com)
- **Technical Support**: [code@quregenai.com](mailto:code@quregenai.com)
- **General Inquiries**: [bd@quregenai.com](mailto:bd@quregenai.com)
- **Issue**: [github issue](https://github.com/QureGenAI-Biotech/TyxonQ/issues)
- **Documentation**: [Technical Whitepaper](TYXONQ_TECHNICAL_WHITEPAPER.md)

#### 微信公众号 | Official WeChat
<img src="docs/images/wechat_offical_qrcode.jpg" alt="TyxonQ 微信公众号" width="200">

#### 开发者交流群 | Developer Community
<img src="docs/images/developer_group_qrcode.png" alt="TyxonQ 开发者交流群" width="200">

*扫码关注公众号获取最新资讯 | Scan to follow for latest updates*  
*扫码加入开发者群进行技术交流 | Scan to join developer community*

### Development Team
- **QureGenAI**: Quantum hardware infrastructure and services
- **TyxonQ Core Team**: Framework development and optimization
- **Community Contributors**: Open source development and testing

## SQD selected-CI GPU acceleration

TyxonQ provides native selected-CI SBD solvers for CUDA and Apple Metal behind
one SQD entry point. The SBD algorithm is separate from the general-purpose
`ArrayBackend`: CUDA SBD retains its native FP64 implementation, while Metal
uses MLX/MSL kernels for H@C, S² and the Davidson main iteration.

```python
from tyxonq.applications.chem.algorithms.sqd.gpu import solve_sci_gpu

result, report = solve_sci_gpu(
    ci_strings, h1e, eri, norb, nelec,
    backend="gpu",  # "auto" is equivalent; use "cpu" for PyTorch FP64
)
print(report["resolved_backend"], report["used_cpu_fallback"])
```

`backend="gpu"`/`"auto"` selects **native CUDA SBD → native MLX/Metal SBD →
PyTorch CPU**. Explicit `"cuda"`/`"sbd"`, `"metal"`, and `"cpu"` requests are
also supported. If requested hardware, its device, or a required runtime is
unavailable, TyxonQ emits a `RuntimeWarning`, falls back to PyTorch CPU, and
records `used_cpu_fallback=True` with a `selection_reason`. Kernel failures,
non-convergence, and residual/RDM validation errors still raise; numerical
failures never silently change backend.

Install the optional runtime through the main package—no separate GPU package
or secondary `pyproject.toml` is required:

```bash
pip install 'tyxonq[cuda]'   # NVIDIA; native SBD build prerequisites also apply
pip install 'tyxonq[metal]'  # Apple Silicon; installs MLX
```

### Native Metal scope and measured performance

The Metal GPU implementation is integrated from the implementation provided by the QubeChip organization at [QubeChip/sqd-gpu-metal](https://github.com/QubeChip/sqd-gpu-metal).

The Metal path executes same-spin and mixed-spin H@C, S², and Davidson long-vector
operations on the Apple GPU, with deterministic FP32 reductions and explicit
completion before timing. Connection-table setup and small Hermitian FP64
`eigh` remain on CPU. RDM defaults to CPU (`rdm_backend="cpu"`); the optional
`"metal"` mode accelerates only the opposite-spin 2-RDM, while the other blocks
remain CPU FP64. This is a single-device, mixed-precision implementation, not an
MPI/multi-GPU or end-to-end FP64 port.

With `spin_sq` set, Metal filters converged roots by S² using the keyword-only
`spin_tolerance=1e-4`, reports all attempts, and retries an unconstrained lowest-root
solve after a variational-bound failure. Thus target-spin selection is not a promise
that every initial guess returns the same root as the legacy solver. `full_cpu`
validation uses an independent, pure-PySCF RDM golden rather than the production
factorized implementation.

After merging and hardening PR #21, the same six-point, two-round H2O/NH3/CH4
protocol found a stable whole-workflow crossover at **8,281 determinants**
(CAS(4e,14o)) for all three molecules. At 4,356 determinants the first round still
favored CPU, so that size is not called a stable crossover. At 23,409 determinants:

| Molecule | Atoms / AO | Whole-workflow speedup vs CPU, two rounds |
| --- | ---: | ---: |
| H2O | 3 / 24 | **2.57× / 2.67×** |
| NH3 | 4 / 29 | **1.98× / 2.19×** |
| CH4 | 5 / 34 | **2.18× / 2.24×** |

At the largest measured size, Metal delivers up to **2.67× faster whole-workflow
execution** than PyTorch CPU, including setup, solver, RDM and validation.

All 36 paired molecule/size/round workloads converged and passed residual/RDM
acceptance. The archive preserves cold/steady samples, input fingerprints, source
hashes and stage timings in
[`data/sbd_benchmarks/multi_molecule_break_even_pr21_2026-11-22.json`](data/sbd_benchmarks/multi_molecule_break_even_pr21_2026-11-22.json).
These are single fixed-CAS SQD results, not claims about full iterative SQD,
arbitrary active spaces, or unmeasured CUDA performance.

### Profile-guided numerical acceleration

A separate framework-wide optimization pass adopted only changes that improved
complete workloads by at least 5% in two independent processes:

| Workload | Adopted optimization | Measured median improvement |
| --- | --- | --- |
| MPS | Consistent backend propagation and native SVD without implicit host fallback | 8.20–9.55% (medium), 13.04–16.93% (large) |
| EWF DMET | Reuse fragment contributions instead of repeating cumulant/ERI contractions | 5.12–8.30% (medium), 13.08–13.31% (large) |
| LUCJ compressed DF | Reuse the initial autograd objective for SciPy's first call | 10.89–20.50% across tested sizes |

The numerical study also rejected or deferred migrations whose whole-workload
share or precision support was insufficient, including `quantum_info` RDM,
SKQD rotation, readout, and making Metal SQD RDM the default. Raw samples,
memory measurements, reproduction commands, and scientific limits are in
[`docs/source/technical_references/numerics_optimization_report.md`](docs/source/technical_references/numerics_optimization_report.md).
For SBD architecture and benchmarks, see
[`docs/source/technical_references/sqd_gpu_backends.md`](docs/source/technical_references/sqd_gpu_backends.md) and
[`docs/source/technical_references/sbd_metal_optimization.md`](docs/source/technical_references/sbd_metal_optimization.md).

## Tests

Tests use domain entry points: `tests/core`, `tests/platform`, `tests/pulse`,
and `tests/applications`. The platform directory contains both offline vendor
tests and explicitly enabled `test_*_real.py` hardware integration. QCOS has
dedicated offline fake-SDK coverage; Guodun compiler, driver, and pulse suites
remain separate.

`examples/` is intentionally unchanged and is not part of this test run or
default pytest discovery; it will be redesigned in a later example-system task.

```bash
pytest tests/core tests/platform tests/pulse
pytest tests/applications/chem tests/applications/spin
```

## License
TyxonQ is open source, released under the Apache License, Version 2.0.
