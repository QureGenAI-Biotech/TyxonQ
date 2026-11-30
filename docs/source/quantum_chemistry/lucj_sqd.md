# Restricted LUCJ with SQD

TyxonQ provides a closed-shell workflow that initializes a matrix LUCJ circuit
from restricted CCSD amplitudes, samples the circuit, and solves a selected-CI
subspace with sampling-based quantum diagonalization (SQD).

This page covers restricted LUCJ and SQD only. It does not cover EWF, open-shell
LUCJ/UCCSD, extended SQD or live hardware submission.

## Workflow

```text
molecular integrals + restricted CCSD t1/t2
  -> compressed double factorization
  -> matrix LUCJ parameters U_mu / J_mu
  -> RHF reference -> U† -> J -> U -> optional final rotation
  -> TyxonQ raw counts [alpha | beta]
  -> reverse_bitstring_halves()
  -> SQD counts and particle-number recovery
  -> determinant pools -> selected CI
  -> energy, RDMs, occupancies, SCI state
```

## LUCJ

### Inputs

`LUCJ` takes `n_orbitals`, `n_electrons`, `layers` and `topology`. The electron
count must be a positive even number. The circuit uses `2N` qubits in a fixed
order:

```text
[alpha0 .. alphaN-1 | beta0 .. betaN-1]
```

The RHF reference occupies the same lowest spatial orbitals on both spin chains.

### Initialize parameters

```python
from tyxonq.applications.chem.algorithms.lucj import (
    initialize_lucj_parameters_from_ccsd,
)

params = initialize_lucj_parameters_from_ccsd(
    t2_amplitudes,
    t1=t1_amplitudes,
    n_spatial_orbitals=norb,
    n_layers=1,
    topology="square",
    optimize=False,
)
```

Restricted `t2` has shape `(nocc, nocc, nvir, nvir)` and satisfies
`nocc + nvir == n_spatial_orbitals`. With `optimize=False`, explicit double
factorization is used. With `optimize=True`, PyTorch optimizes compressed
factors. Supplying `t1` adds a final orbital rotation.

The returned dictionary contains `orbital_rotations`, `diag_coulomb_mats` and
optional `final_orbital_rotation`.

### Topology

Same-spin channels always connect neighboring spatial orbitals `(p, p+1)`.
Topology changes only the opposite-spin same-orbital pairs:

| Topology | Opposite-spin pairs |
|---|---|
| `square` | all `(p, p)` |
| `hex` | even `(0,0)`, `(2,2)`, ... |
| `linear` | only `(0,0)` |

### Build the circuit

```python
from tyxonq.applications.chem.algorithms.lucj import LUCJ

lucj = LUCJ(
    n_orbitals=norb,
    n_electrons=sum(nelec),
    layers=1,
    topology="square",
)
circuit = lucj.get_circuit(params)
```

Each layer applies RHF reference, `U†`, diagonal Coulomb evolution and `U`.
Orbital rotations are decomposed into adjacent two-orbital unitaries and
single-qubit phases; Coulomb evolution is lowered to `rz` and `rzz`. The
chemical-level operation log is in `circuit.metadata["lucj"]["logical_ops"]`.

## SQD

### Bitstring contract

This is the most important data contract between LUCJ and SQD.

TyxonQ/LUCJ raw order:

```text
[alpha0 .. alphaN-1 | beta0 .. betaN-1]
```

SQD/PySCF order:

```text
[alphaN-1 .. alpha0 | betaN-1 .. beta0]
```

Convert raw counts before calling SQD:

```python
from tyxonq.applications.chem.algorithms.sqd import reverse_bitstring_halves

sqd_counts = {
    reverse_bitstring_halves(bitstring): count
    for bitstring, count in raw_counts.items()
}
```

`sample_order="alpha_beta"` only swaps the alpha and beta halves inside SQD.
It does not reverse bits within each half and cannot replace
`reverse_bitstring_halves()`.

### Run SQD

```python
from tyxonq.applications.chem.algorithms.sqd import run_sqd_fermion

result = run_sqd_fermion(
    one_body_tensor,
    two_body_tensor,
    sqd_counts,
    samples_per_batch=8,
    norb=norb,
    nelec=nelec,
    nuclear_repulsion_energy=core_energy,
    num_batches=4,
    max_iterations=5,
    symmetrize_spin=True,
    max_dim=4,
    initial_occupancies=initial_occupancies,
    seed=7,
)
```

Key controls:

- `samples_per_batch`: full bitstrings per selected-CI batch;
- `num_batches`: independent batches per iteration;
- `max_iterations`: maximum recovery/selected-CI iterations;
- `max_dim`: determinant-pool capacity per spin channel;
- `initial_occupancies`: first-round recovery targets;
- `symmetrize_spin`: require `n_alpha == n_beta`;
- `include_configurations` and `carryover_threshold`: pool seeding and reuse;
- `energy_tol` and `occupancies_tol`: convergence criteria.

Without `initial_occupancies`, SQD keeps only bitstrings with correct alpha and
beta electron counts. With occupancies, it repairs wrong-count samples first.
Each iteration postselects or recovers configurations, samples batches, builds
alpha/beta determinant pools, diagonalizes each subspace with PySCF
`selected_ci.kernel_fixed_space()`, and carries important CI strings into the
next round.

`SCIResult` exposes `energy`, `total_energy`, `orbital_occupancies`, `rdm1`,
`rdm2` and `sci_state`. `SCIState` supports `save()`, `load()`, `rdm()`,
`spin_square()` and `orbital_occupancies()`.

## Example

```bash
python examples/chemistry/h2o_sqd.py --no-optimize
```

The example uses H2O with `6-31g(d,p)`, CAS(4e,4o), one LUCJ layer, square
topology, 4096 shots, probability-level noise 0.05, four SQD batches, eight
samples per batch, five iterations and a maximum pool dimension of four.

It constructs spin-summed natural orbitals from UHF/UMP2, builds an RHF-like
reference and runs restricted CCSD. The LUCJ circuit remains closed-shell and
spin-balanced; `nelec=(2,2)` does not imply open-shell support. The noisy counts
use a probability-level depolarizing mixture for demonstration, not a real
hardware or per-gate noise model.

## Limitations

- The LUCJ builder accepts only closed-shell positive even electron counts.
- Parameter initialization accepts restricted CCSD `t1`/`t2` only.
- No automatic EWF-to-LUCJ/SQD integration is claimed.
- No open-shell LUCJ/UCCSD workflow is claimed.
- The H2O example runs local statevector simulation; it does not submit to
  hardware.
- External counts require `reverse_bitstring_halves()` only when they use the
  TyxonQ/LUCJ raw order.

References: [ffsim](https://github.com/qiskit-community/ffsim) and
[Qiskit SQD add-on](https://github.com/Qiskit/qiskit-addon-sqd).
