from dolfinx.fem import Function, functionspace, Constant
from dolfinx import default_scalar_type
import numpy as np
from ufl import SpatialCoordinate, Measure, div, grad, conditional, lt, exp
from src.assembler import *
from src.topology import *
from src.visualization import *
from src.postprocess import *

# Error of u_h against u*_eps (4.2) in eps at fixed h, Nitsche, p = 1, eps_e = 2 eps.
# u*_eps is of order eps in Omega_0, so besides the absolute L2 error the relative one
# ||u* - u_h||_L2 / ||u*||_L2 is given; ||.||_sipg and ||.||_* as in conv_h_memSqre_normSipg.
# Theorem 2 bounds ||.||_* by a factor (1 + h/eps_min)^{1/2}, nonincreasing in eps;
# for large eps round-off grows (kappa(A_h) ~ eps, see cond_memSqre).
# Results: asst/conv_eps_memSqre.png, asst/conv_eps_memSqre_data.txt

QDEG = 16
ETA_FAC = 40        # eta = ETA_FAC * p^2, the same as in the other tests


def inside_incl_np(x, a=0.25, b=0.75):
    # x in Omega_1
    return (x[0] >= a) & (x[0] <= b) & (x[1] >= a) & (x[1] <= b)


def u_smth(x):
    # smooth part of u*, bump has compact support inside Omega_1
    r2 = (x[0] - 0.5)**2 + (x[1] - 0.5)**2
    mask = r2 < 0.2**2
    r2[mask] += np.exp(-1.0 / (1.0 - r2[mask] / 0.2**2))
    return r2


def u_smth_ufl(x):
    r2 = (x[0] - 0.5)**2 + (x[1] - 0.5)**2
    return r2 + conditional(lt(r2, 0.2**2), exp(-1.0 / (1.0 - r2 / 0.2**2)), 0.0)


def u_star_incl(x, eps):
    return u_smth(x) + np.where(inside_incl_np(x), 0.0, eps)


def conv_eps_memSqre(p, h_inv, eps_vals):
    assert h_inv % 4 == 0
    mesh = crt_msh_sqre(h_inv, h_inv)
    mt = tag_msh_sqre_incl(mesh)
    x = SpatialCoordinate(mesh)
    V0 = functionspace(mesh, ("DG", 0))
    dxq = Measure("dx", domain=mesh, metadata={"quadrature_degree": QDEG})
    eta = ETA_FAC * p**2

    # eps enters through a Constant and a Function, so the forms are compiled once
    eps_c = Constant(mesh, default_scalar_type(1.0))
    eps_e = Function(V0)
    chi0 = Function(V0); chi0.interpolate(lambda x: np.where(inside_incl_np(x), 0.0, 1.0))  # 1_{Omega_0}, cell midpoints
    u_star = u_smth_ufl(x) + eps_c * chi0
    f = -div(grad(u_smth_ufl(x)))          # the jump is constant on each subdomain

    r = {k: [] for k in ["L2", "L2_rel", "sipg", "star"]}
    for eps in eps_vals:
        eps_c.value = eps
        eps_e.x.array[:] = 2 * eps

        uh = crt_form_dirKacz_possLin_sqreMemSqre_v2(
            mesh, mt,
            f=f, g=lambda x: u_star_incl(x, eps), eps_e=eps_e,
            p=p, eta=eta, qdeg=QDEG
        )
        e = u_star - uh
        nrm = norm_fun_sipg_cmps(e, mesh, mt, eps_e, eta, qdeg=QDEG)
        r["L2"].append(norm_fun_L2(e, mesh, dx=dxq))
        r["L2_rel"].append(r["L2"][-1] / norm_fun_L2(u_star, mesh, dx=dxq))
        r["sipg"].append(nrm["sipg"]); r["star"].append(nrm["star"])
        print(f"eps {eps:.1e} : L2 {r['L2'][-1]:.3e}, L2_rel {r['L2_rel'][-1]:.3e}, sipg {r['sipg'][-1]:.3e}, star {r['star'][-1]:.3e}")

    return {k: np.array(val) for k, val in r.items()}


if __name__ == "__main__":
    p = 1; h_inv = 64
    eps_vals = np.logspace(-6, 8, 15)
    r = conv_eps_memSqre(p, h_inv, eps_vals)

    lines = [f"p = {p}, h_inv = {h_inv}, eta = {ETA_FAC * p**2}, eps_e = 2 eps, QDEG = {QDEG}",
             "eps        L2          L2_rel      sipg        star"]
    lines += [f"{eps:.1e}   {r['L2'][i]:.3e}   {r['L2_rel'][i]:.3e}   {r['sipg'][i]:.3e}   {r['star'][i]:.3e}"
              for i, eps in enumerate(eps_vals)]
    print("\n".join(lines)); sav_txt(lines, "conv_eps_memSqre_data.txt")

    plt_sclr_logCmp(eps_vals, [r["L2"], r["L2_rel"], r["sipg"], r["star"]],
                    [r"$\|u^* - u_h\|_{L^2}$", r"$\|u^* - u_h\|_{L^2} / \|u^*\|_{L^2}$",
                     r"$\|u^* - u_h\|_{sipg}$", r"$\|u^* - u_h\|_*$"],
                    title=rf"error in $\varepsilon$, $p = {p}$, $h^{{-1}} = {h_inv}$", xlabel=r"$\varepsilon$",
                    ylabel="error", fname="conv_eps_memSqre.png")
