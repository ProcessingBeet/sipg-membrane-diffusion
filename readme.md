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
  `PETSc` 3.19.6 backend, linear systems solved with LU (MUMPS).
- Model problem: $-\Delta u = f$ on the unit square $\Omega$, with one compartment
  $\Omega_1 = [0.25, 0.75]^2$ inside the surrounding medium $\Omega_0$ and the membrane
  $\Gamma_i = \partial\Omega_1$; Dirichlet data imposed weakly (Nitsche).
- Manufactured solution with a controlled jump $\varepsilon$ across the membrane;
  $f$ and $g$ are passed as UFL expressions and integrated by quadrature.
- Errors in the $L^2$, $L^\infty$, $\|\cdot\|_{sipg}$ and $\|\cdot\|_*$ norms;
  condition numbers estimated with Lanczos (`scipy.sparse.linalg.eigsh`).

### Notation in the code

| code | meaning |
|---|---|
| `eta` | penalty parameter $\eta$, the same on interior non-membrane facets and on $\partial\Omega$ |
| `he` | facet length $h_e$ (`ufl.FacetArea`), the penalty is $\eta h_e^{-1}$ |
| `eps_e` | membrane permeability $\varepsilon_e$, membrane term $\varepsilon_e^{-1}[u]\cdot[v]$ |
| `eps` | jump of the manufactured solution, $\varepsilon_e = 2\varepsilon$ |
| `p` | polynomial degree of the DG space $V_h$ |
| `h_inv` | number of cells per side, $h = \sqrt{2}/h_{inv}$; must be divisible by 4 |
| `u_star`, `u_0`, `u_1` | manufactured solution $u^*$ and its restrictions to $\Omega_0$, $\Omega_1$ |
| meshtag `1` / `2` / untagged | membrane facets / other interior facets / boundary facets |

## Running

Run serially from the repository root, e.g.

```bash
python -m tests.conv_h_memSqre_nitsche
```

Each test prints a table, saves it to `asst/<name>_data.txt` and saves its figures
to `asst/` (figures are written before `plt.show()`).

| test | what it does | results in `asst/` |
|---|---|---|
| `conv_h_memSqre_nitsche` | $L^2$ and $L^\infty$ error in $h$, $p = 1$ | `conv_h_memSqre*.png`, `conv_h_memSqre_data.txt` |
| `conv_h_memSqre_normSipg` | error in $\Vert\cdot\Vert_{sipg}$, $\Vert\cdot\Vert_*$, $L^2$ in $h$ for $p = 1, 2$; optional (`RUN_EPS`) dependence of the constant on $h/\varepsilon$ | `conv_h_memSqre_normSipg*` |
| `conv_eps_memSqre` | error in $\varepsilon$ at fixed $h$ (absolute and relative $L^2$, $\Vert\cdot\Vert_{sipg}$, $\Vert\cdot\Vert_*$) | `conv_eps_memSqre*` |
| `cond_memSqre` | condition number of the system matrix in $h$ (Nitsche vs strong BC) and in $\varepsilon$ | `cond_memSqre*` |
| `coerc_eta_memSqre` | smallest $\eta$ for which the discrete form is positive definite, coercivity constants in $\eta$ (dense, small meshes) | `coerc_eta_memSqre*` |
| `plt_tags_memSqre` | plot of the facet tags | `plt_tags_memSqre.png` |
| `conv_h_memSqre_strongBC` | as `conv_h_memSqre_nitsche`, strong Dirichlet BC (comparison only) | `conv_h_memSqre_strongBC*` |
| `conv_h_fInterpVsQuad` | interpolated vs integrated source term | `conv_h_fInterpVsQuad*` |

## Status

Work in progress — the experimental chapter is being rewritten with the results
of the tests above.

## Repository structure

```
.
├── thesis/       # LaTeX sources (to be added, I still have to finish it)
├── src/          # FEniCSx implementation: mesh and tags, forms, solvers, norms, plots
├── tests/        # scripts of the numerical experiments
└── asst/         # results of the tests (tables and figures)
```
