# DG Methods for Diffusion Problems with Kedem–Katchalsky Membrane Conditions

Master's thesis on the analysis and implementation of a discontinuous Galerkin
method (SIPG) for diffusion problems on domains split into compartments coupled
through permeable membranes, modeled by Kedem–Katchalsky transmission conditions.

## Contents

- **Continuous formulation** — existence and uniqueness of the diffusion-with-membranes
  problem (Lax–Milgram theorem, natural energy norm).
- **Flux and primal DG formulation** — derivation of the SIPG method via a local
  flux formulation, lifting operators, and consistency error analysis.
- **Error analysis** — proof of coercivity of the bilinear form (with an explicit,
  $h$-independent constant) and a Céa lemma proved directly for the discontinuous
  form $B_{sipg}$, yielding an $O(h^p)$ convergence rate.
- **Numerical experiments** — convergence rate verification with respect to $h$
  and membrane permeability $\varepsilon$, and conditioning analysis of the
  discretized system matrix.

## Implementation

- [`FEniCSx`](https://fenicsproject.org/) 0.10.0.post2 (`dolfinx`) with a
  `PETSc` 3.19.6 backend.
- Manufactured test solution with a controlled jump across the membrane interface.
- Scripts for measuring error in the $L^2$, $L^\infty$, and $\|\cdot\|_{sipg}$ norms.

## Status

Work in progress — the experimental chapter is being extended with further
convergence tests in the $\|\cdot\|_{sipg}$ norm and an analysis of error
localization near the discontinuity.

## Repository structure

```
.
├── thesis/       # LaTeX sources (to be added, I still have to finish it)
├── src/          # FEniCSx implementation
└── experiments/  # scripts and numerical results
```