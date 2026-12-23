from dolfinx.fem import Function, functionspace, Expression, assemble_scalar, form
import numpy as np
import ufl
from ufl import SpatialCoordinate, div, grad, conditional, Measure
from src.assembler import *
from src.topology import *
from src.visualization import *
from src.postprocess import *
from ufl import And, ge, le

# ---------------------------------------------------------------------------
# Influence of interpolating f on convergence.
#
# Problem from conv_h_memSqre_strongBC, Nitsche assembler, f passed as:
#   1. Pi(f, V) - interpolated at vertices,
#   2. f        - UFL expression, integrated with quadrature of degree QDEG.
# Error against u* at quadrature points, no layers cut.
# delta = int over Omega_1 of (Pi f - f).
# Results: asst/conv_h_fInterpVsQuad.png, asst/conv_h_fInterpVsQuad_data.txt
# ---------------------------------------------------------------------------

R_BUMP = 0.2       # bump radius; 0.05 shows the effect clearly
QDEG = 8           # quadrature degree for f and for the error
ETA_FAC = 40       # eta = ETA_FAC * p^2
EPS_E = 2.0        # membrane permeability, jump of u* is 1
PETSC_LU = {"ksp_type": "preonly", "pc_type": "lu", "pc_factor_mat_solver_type": "mumps"}


def u_1(x):
    r2 = (x[0]-0.5)**2 + (x[1]-0.5)**2
    mask = r2 < R_BUMP**2
    r2[mask] += np.exp(-1.0 / (1.0 - r2[mask] / R_BUMP**2))
    return r2

def u1_ufl(x):
    r2 = (x[0]-0.5)**2 + (x[1]-0.5)**2
    return r2 + ufl.conditional(
        ufl.lt(r2, R_BUMP**2),
        ufl.exp(-1.0 / (1.0 - r2 / R_BUMP**2)),
        0.0,
    )

def u_0(x):
    # u* on Omega_0 (rest of the unit square): u + 1
    return (x[0]-0.5)**2 + (x[1]-0.5)**2 + 1

def u0_ufl(x):
    return (x[0]-0.5)**2 + (x[1]-0.5)**2 + 1

def inside_incl(x, a=0.25, b=0.75):
    return And(And(ge(x[0], a), le(x[0], b)), And(ge(x[1], a), le(x[1], b)))

def inside_incl_np(x, a=0.25, b=0.75):
    return (x[0] >= a) & (x[0] <= b) & (x[1] >= a) & (x[1] <= b)

def u_star_incl(x):
    return np.where(inside_incl_np(x), u_1(x), u_0(x))

def u_star_ufl_incl(x):
    return conditional(inside_incl(x), u1_ufl(x), u0_ufl(x))

def f_ufl_pieces_incl(x):
    f1_ufl = -div(grad(u1_ufl(x)))
    f2_ufl = -div(grad(u0_ufl(x)))
    return conditional(inside_incl(x), f1_ufl, f2_ufl)


def set_domain_and_functions_incl(h_inv, p):
    mesh = crt_msh_sqre(h_inv, h_inv)
    V = functionspace(mesh, ("DG", p))
    mt = tag_msh_sqre_incl(mesh)
    x = SpatialCoordinate(mesh)

    # f as UFL expression and its interpolation Pi(f, V)
    f_ufl = f_ufl_pieces_incl(x)
    Pi_f = Function(V)
    Pi_f.interpolate(Expression(f_ufl, V.element.interpolation_points))

    eps_e = Function(functionspace(mesh, ("DG", 0)))
    eps_e.x.array[:] = EPS_E

    return mesh, V, mt, x, f_ufl, Pi_f, eps_e


def conv_h_fInterpVsQuad(p, h_invs):
    errs_Pi = []; errs_ufl = []; deltas = []
    eta = ETA_FAC * p**2

    for h_inv in h_invs:
        # h_inv divisible by 4, otherwise tagging will not find the membrane
        assert h_inv % 4 == 0
        print(f"h_inv = {h_inv}")

        mesh, V, mt, x, f_ufl, Pi_f, eps_e = set_domain_and_functions_incl(h_inv, p)
        Pi_u_star = Pi(u_star_incl, V)
        dxq = Measure("dx", domain=mesh, metadata={"quadrature_degree": QDEG})

        for f, errs in ((Pi_f, errs_Pi), (f_ufl, errs_ufl)):
            uh = crt_form_dirKacz_possLin_sqreMemSqre_v2(
                mesh, mt,
                f=f, g=Pi_u_star, eps_e=eps_e,
                p=p, eta=eta, qdeg=QDEG,
                petsc_opt=PETSC_LU
            )
            errs.append(norm_fun_L2(uh - u_star_ufl_incl(x), mesh, dx=dxq))

        # delta = int_Omega1 (Pi f - f), predicted offset = delta * eps_e / |Gamma_i|
        chi = conditional(inside_incl(x), 1.0, 0.0)
        deltas.append(assemble_scalar(form(chi * (Pi_f - f_ufl) * dxq)))

    return np.array(h_invs), np.array(errs_Pi), np.array(errs_ufl), np.array(deltas)


if __name__ == "__main__":
    p = 1
    h_invs = [8, 16, 32, 64, 128]
    h_invs, errs_Pi, errs_ufl, deltas = conv_h_fInterpVsQuad(p, h_invs)

    rate = lambda e: np.log(e[:-1] / e[1:]) / np.log(h_invs[1:] / h_invs[:-1])
    lines = [f"p = {p}, eta = {ETA_FAC * p**2}, eps_e = {EPS_E}, R_BUMP = {R_BUMP}, QDEG = {QDEG}",
             f"h_invs              : {h_invs}",
             f"L2, f = Pi(f, V)    : {errs_Pi},  rates: {rate(errs_Pi)}",
             f"L2, f = ufl (QDEG)  : {errs_ufl},  rates: {rate(errs_ufl)}",
             f"delta = int (Pi f - f) over Omega_1 : {deltas}"]
    print("\n".join(lines)); sav_txt(lines, "conv_h_fInterpVsQuad_data.txt")

    plt_sclr_logCmp(h_invs, [errs_Pi, errs_ufl], [r"$f = \Pi f$", f"f by quadrature (QDEG={QDEG})"],
                    title=rf"$L^2$ error, $R = {R_BUMP}$", xlabel=r"$h^{-1}$", ylabel=r"$\|u^* - u_h\|_{L^2}$",
                    tempo=-2, fname="conv_h_fInterpVsQuad.png")
