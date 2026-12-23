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

# Convergence in ||.||_sipg and ||.||_* (thesis, Def. 8, 9; h_e = facet length, eta = sigma = gamma,
# Nitsche), Theorem 2: ||u - u_h||_* <= C (1 + h/eps)^{1/2} h^p |u|_{H^{p+1}}.
# Core: eps = 1, p = 1, 2. Optional (RUN_EPS): eps = 1, 1e-2, 1e-4 and C_eff = ||e||_* / h^p against h/eps.
#
# Exact solution (u*_eps of the thesis, written with the permeability eps_e = eps directly):
#     u = (x-0.5)^2 + (y-0.5)^2 + bump + 0.5 eps 1_{Omega_0},   T = 1/eps.
# The jump is a DG0 function, so u('+'), u('-') on the membrane are taken from the correct side.
# h = sqrt(2) / h_inv = max cell diameter (as in the thesis).

QDEG = 16
ETA_FAC = 10        # eta = ETA_FAC * p^2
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

    T = Function(V0); T.x.array[:] = 1.0 / eps
    jmp = Function(V0); jmp.interpolate(lambda x: np.where(inside_incl_np(x), 0.0, 0.5 * eps))  # cell midpoints
    u_ex = u_smth_ufl(x) + jmp
    f = -div(grad(u_smth_ufl(x)))

    u, v = TrialFunction(V), TestFunction(V)
    he = FacetArea(mesh); n = FacetNormal(mesh)
    dS = Measure("dS", domain=mesh, subdomain_data=mt); ds = Measure("ds", domain=mesh)
    dsq = Measure("ds", domain=mesh, metadata={"quadrature_degree": QDEG})
    dxq = Measure("dx", domain=mesh, metadata={"quadrature_degree": QDEG})

    a = form_sipgKacz_poss_Nitche(u, v, dS(2), dS(1), ds, he, n, eta, eta, T)
    L = lhs_sipgKacz_poss_Nitche(v, dsq, he, n, f, u_ex, eta, qdeg=QDEG)
    uh = LinearProblem(a, L, petsc_options=LU, petsc_options_prefix="normSipg").solve()

    e = u_ex - uh
    res = norm_fun_sipg_cmps(e, mesh, mt, T, eta, qdeg=QDEG)
    res["L2"] = np.sqrt(mesh.comm.allreduce(assemble_scalar(form(e**2 * dxq)), op=MPI.SUM))

    r = assemble_vector(form(set_form_qdeg(form_sipgKacz_poss_Nitche(u_ex, v, dS(2), dS(1), ds, he, n, eta, eta, T) - L, QDEG))).array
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

    print(f"\n--- p = {p}, eps = {eps:.0e}, eta = {eta:g} ---")
    print("h_inv     sipg        star        L2          C_eff       res")
    for i, h_inv in enumerate(h_invs):
        print(f"{h_inv:5d}  {r['sipg'][i]:.3e}   {r['star'][i]:.3e}   {r['L2'][i]:.3e}   {r['star'][i]/hs[i]**p:.3e}   {r['res'][i]:.1e}")
    for k in ["sipg", "star", "L2"]:
        print(f"rates {k:4s} : " + " ".join(f"{x:.3f}" for x in rate(r[k], hs)))

    return h_invs, hs, r


if __name__ == "__main__":
    h_invs = {1: [4, 8, 16, 32, 64, 128, 256], 2: [4, 8, 16, 32, 64, 128]}

    # core: h- and p-convergence, eps = 1 (expected rates: p in sipg and *, p + 1 in L2 - observation only)
    for p in [1, 2]:
        h_inv_p, hs, r = conv_h_memSqre_normSipg(p, h_invs[p], 1.0, ETA_FAC * p**2)
        plt_sclr_logCmp(h_inv_p, [r["star"], r["sipg"], r["L2"]], ["||e||_*", "||e||_sipg", "||e||_L2"],
                        title=f"p = {p}, eps = 1, eta = {ETA_FAC * p**2}", xlabel="h^-1", ylabel="error", tempo=-p)

    # optional: influence of the membrane term, C_eff against h/eps
    if RUN_EPS:
        for p in [1, 2]:
            plt.figure()
            for eps in [1.0, 1e-2, 1e-4]:
                h_inv_p, hs, r = conv_h_memSqre_normSipg(p, h_invs[p], eps, ETA_FAC * p**2)
                plt.loglog(hs / eps, r["star"] / hs**p, marker='o', label=f"eps = {eps:.0e}")
            plt.xlabel("h / eps"); plt.ylabel("||u - u_h||_* / h^p"); plt.title(f"C_eff, p = {p}, eta = {ETA_FAC * p**2}")
            plt.legend(); plt.grid(True, which="both", linestyle="--", linewidth=0.5)
            plt.show()
