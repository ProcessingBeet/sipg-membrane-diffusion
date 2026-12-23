from mpi4py import MPI
from dolfinx.fem import Function, functionspace, form, assemble_vector, assemble_scalar
from dolfinx.fem.petsc import LinearProblem
import numpy as np
import ufl
from ufl import (SpatialCoordinate, TrialFunction, TestFunction, FacetNormal, FacetArea,
                 Measure, div, grad, conditional, lt, exp)
import matplotlib.pyplot as plt
from src.formDiscretizations import *
from src.topology import *
from src.visualization import *
from src.postprocess import *

# Convergence in ||.||_sipg and ||.||_* (thesis, Def. 8, 9; Nitsche),
# Theorem 2: ||u - u_h||_* <= C (1 + h/eps_min)^{1/2} h^p |u|_{H^{p+1}}.
# Core: eps = 1, p = 1, 2. Optional (RUN_EPS): eps = 1, 1e-2, 1e-4 and C_eff = ||e||_* / h^p against h/eps_min.
#
# Exact solution u*_eps (4.2): u* = (x-0.5)^2 + (y-0.5)^2 + bump + eps 1_{Omega_0},   eps_e = eps_min = 2 eps.
# The jump is a DG0 function, so u*('+'), u*('-') on the membrane are taken from the correct side.
# h = sqrt(2) / h_inv = max cell diameter (as in the thesis).
# Results: asst/conv_h_memSqre_normSipg_p{1,2}.png, asst/conv_h_memSqre_normSipg_data.txt,
#          with RUN_EPS also asst/conv_h_memSqre_normSipg_Ceff_p{1,2}.png

QDEG = 16
ETA_FAC = 40        # eta = ETA_FAC * p^2, eta > 4 C_T for p = 1, 2
RUN_EPS = False
LU = {"ksp_type": "preonly", "pc_type": "lu", "pc_factor_mat_solver_type": "mumps"}


def inside_incl_np(x, a=0.25, b=0.75):
    return (x[0] >= a) & (x[0] <= b) & (x[1] >= a) & (x[1] <= b)


def u_smth_ufl(x):
    # smooth part, bump has compact support inside Omega_1
    r2 = (x[0] - 0.5)**2 + (x[1] - 0.5)**2
    return r2 + conditional(lt(r2, 0.2**2), exp(-1.0 / (1.0 - r2 / 0.2**2)), 0.0)


def set_form_qdeg(F, qdeg):
    # the same quadrature degree in every integral of F
    return ufl.Form([itg.reconstruct(metadata={"quadrature_degree": qdeg}) for itg in F.integrals()])


def slv_memSqre_normSipg(h_inv, p, eps, eta):
    """
    Solves the thesis problem (Problem 5 with weak g, Section 4.1) and measures the error.
    f and g are ufl expressions (no interpolation), integrated with QDEG.

    returns dict with norms sipg, star, L2 and
    res - consistency residual max|B_sipg(u, phi_i) - F(phi_i)| / max|F(phi_i)| (Proposition 2),
          should stay at the quadrature error level
    """
    mesh = crt_msh_sqre(h_inv, h_inv)
    mt = tag_msh_sqre_incl(mesh)
    V = functionspace(mesh, ("DG", p)); V0 = functionspace(mesh, ("DG", 0))
    x = SpatialCoordinate(mesh)

    eps_e = Function(V0); eps_e.x.array[:] = 2 * eps
    jmp = Function(V0); jmp.interpolate(lambda x: np.where(inside_incl_np(x), 0.0, eps))  # cell midpoints
    u_star = u_smth_ufl(x) + jmp
    f = -div(grad(u_smth_ufl(x)))

    u, v = TrialFunction(V), TestFunction(V)
    he = FacetArea(mesh); n = FacetNormal(mesh)
    dS = Measure("dS", domain=mesh, subdomain_data=mt); ds = Measure("ds", domain=mesh)
    dsq = Measure("ds", domain=mesh, metadata={"quadrature_degree": QDEG})
    dxq = Measure("dx", domain=mesh, metadata={"quadrature_degree": QDEG})

    a = form_sipgKacz_poss_Nitche(u, v, dS(2), dS(1), ds, he, n, eta, eps_e)
    L = lhs_sipgKacz_poss_Nitche(v, dsq, he, n, f, u_star, eta, qdeg=QDEG)
    uh = LinearProblem(a, L, petsc_options=LU, petsc_options_prefix="normSipg").solve()

    e = u_star - uh
    res = norm_fun_sipg_cmps(e, mesh, mt, eps_e, eta, qdeg=QDEG)
    res["L2"] = np.sqrt(mesh.comm.allreduce(assemble_scalar(form(e**2 * dxq)), op=MPI.SUM))

    r = assemble_vector(form(set_form_qdeg(form_sipgKacz_poss_Nitche(u_star, v, dS(2), dS(1), ds, he, n, eta, eps_e) - L, QDEG))).array
    F = assemble_vector(form(set_form_qdeg(L, QDEG))).array
    res["res"] = np.abs(r).max() / np.abs(F).max()

    return res


def rate(e, h):
    return np.log(e[:-1] / e[1:]) / np.log(h[:-1] / h[1:])


def conv_h_memSqre_normSipg(p, h_invs, eps, eta):
    h_invs = np.array(h_invs); assert np.all(h_invs % 4 == 0)
    hs = np.sqrt(2) / h_invs

    rows = [slv_memSqre_normSipg(h_inv, p, eps, eta) for h_inv in h_invs]
    r = {k: np.array([row[k] for row in rows]) for k in ["sipg", "star", "L2", "res"]}

    lines = [f"\n--- p = {p}, eps = {eps:.0e} (eps_e = {2*eps:.0e}), eta = {eta:g} ---",
             "h_inv     sipg        star        L2          C_eff       res"]
    for i, h_inv in enumerate(h_invs):
        lines.append(f"{h_inv:5d}  {r['sipg'][i]:.3e}   {r['star'][i]:.3e}   {r['L2'][i]:.3e}   {r['star'][i]/hs[i]**p:.3e}   {r['res'][i]:.1e}")
    for k in ["sipg", "star", "L2"]:
        lines.append(f"rates {k:4s} : " + " ".join(f"{x:.3f}" for x in rate(r[k], hs)))
    print("\n".join(lines))

    return h_invs, hs, r, lines


if __name__ == "__main__":
    h_invs = {1: [4, 8, 16, 32, 64, 128, 256], 2: [4, 8, 16, 32, 64, 128]}
    out = []

    # core: h- and p-convergence, eps = 1 (expected rates: p in sipg and *, p + 1 in L2 - observation only)
    for p in [1, 2]:
        h_inv_p, hs, r, lines = conv_h_memSqre_normSipg(p, h_invs[p], 1.0, ETA_FAC * p**2); out += lines
        sav_txt(out, "conv_h_memSqre_normSipg_data.txt")
        plt_sclr_logCmp(h_inv_p, [r["star"], r["sipg"], r["L2"]],
                        [r"$\|u^* - u_h\|_*$", r"$\|u^* - u_h\|_{sipg}$", r"$\|u^* - u_h\|_{L^2}$"],
                        title=rf"$p = {p}$, $\varepsilon = 1$, $\eta = {ETA_FAC * p**2}$", xlabel=r"$h^{-1}$",
                        ylabel="error", tempo=-p, fname=f"conv_h_memSqre_normSipg_p{p}.png")

    # optional: influence of the membrane term, C_eff against h/eps_min
    if RUN_EPS:
        for p in [1, 2]:
            plt.figure()
            for eps in [1.0, 1e-2, 1e-4]:
                h_inv_p, hs, r, lines = conv_h_memSqre_normSipg(p, h_invs[p], eps, ETA_FAC * p**2); out += lines
                plt.loglog(hs / (2 * eps), r["star"] / hs**p, marker='o', label=rf"$\varepsilon = {eps:g}$")
            sav_txt(out, "conv_h_memSqre_normSipg_data.txt")
            plt.xlabel(r"$h / \varepsilon_{min}$"); plt.ylabel(r"$\|u^* - u_h\|_* / h^p$")
            plt.title(rf"$C_{{eff}}$, $p = {p}$, $\eta = {ETA_FAC * p**2}$")
            plt.legend(); plt.grid(True, which="both", linestyle="--", linewidth=0.5)
            sav_fig(f"conv_h_memSqre_normSipg_Ceff_p{p}.png")
            plt.show()
