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
# Same problem as conv_h_memSqre_strongBC (inclusion [0.25,0.75]^2 without Dirichlet, steep
# bump inside), same assembler (Nitsche), two ways of passing f:
#   1. Pi(f, V) - f interpolated at vertices (as in the tests so far),
#   2. f        - UFL expression, integrated with quadrature of degree QDEG.
#
# The inclusion "floats": its level is set only by the flux balance
#   int_Gamma T [u_h] = int_Omega1 f_h,
# so the error delta = int_Omega1 (Pi f - f) shifts the whole inclusion by
# delta / int_Gamma T. For a steep bump delta is large on coarse meshes.
#
# Error measured against u_ex at quadrature points (always inside a cell,
# so the conditional picks the correct side) - no layers cut.
# ---------------------------------------------------------------------------

R_BUMP = 0.2       # bump radius; smaller -> harder to interpolate
QDEG = 8           # quadrature degree for f and for the error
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

def u_2(x):
    return (x[0]-0.5)**2 + (x[1]-0.5)**2 + 1

def u2_ufl(x):
    return (x[0]-0.5)**2 + (x[1]-0.5)**2 + 1

def T_np(x):
    return 0.5 + x[0] - x[0]

def inside_incl(x, a=0.25, b=0.75):
    return And(And(ge(x[0], a), le(x[0], b)), And(ge(x[1], a), le(x[1], b)))

def inside_incl_np(x, a=0.25, b=0.75):
    return (x[0] >= a) & (x[0] <= b) & (x[1] >= a) & (x[1] <= b)

def u_ex_incl(x):
    return np.where(inside_incl_np(x), u_1(x), u_2(x))

def u_ex_ufl_incl(x):
    return conditional(inside_incl(x), u1_ufl(x), u2_ufl(x))

def f_ufl_pieces_incl(x):
    f1_ufl = -div(grad(u1_ufl(x)))
    f2_ufl = -div(grad(u2_ufl(x)))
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

    T = Function(V)
    T.interpolate(T_np)

    return mesh, V, mt, x, f_ufl, Pi_f, T


def conv_h_fInterpVsQuad(p, h_invs):
    errs_Pi = []; errs_ufl = []; deltas = []
    sgma = 20 * p**2

    for h_inv in h_invs:
        # h_inv divisible by 4, otherwise tagging will not find the membrane
        assert h_inv % 4 == 0
        print(f"h_inv = {h_inv}")

        mesh, V, mt, x, f_ufl, Pi_f, T = set_domain_and_functions_incl(h_inv, p)
        Pi_u_ex = Pi(u_ex_incl, V)
        dxq = Measure("dx", domain=mesh, metadata={"quadrature_degree": QDEG})

        for f, errs in ((Pi_f, errs_Pi), (f_ufl, errs_ufl)):
            uh = crt_form_dirKacz_possLin_sqreMemSqre_v2(
                mesh, mt,
                f=f, g=Pi_u_ex, T=T,
                p=p, sgma=sgma, qdeg=QDEG,
                petsc_opt=PETSC_LU
            )
            errs.append(norm_fun_L2(uh - u_ex_ufl_incl(x), mesh, dx=dxq))

        # delta = int_Omega1 (Pi f - f), predicted offset = delta / int_Gamma T
        chi = conditional(inside_incl(x), 1.0, 0.0)
        deltas.append(assemble_scalar(form(chi * (Pi_f - f_ufl) * dxq)))

    return np.array(h_invs), np.array(errs_Pi), np.array(errs_ufl), np.array(deltas)


if __name__ == "__main__":
    p = 1
    h_invs = [8, 16, 32, 64, 128]
    h_invs, errs_Pi, errs_ufl, deltas = conv_h_fInterpVsQuad(p, h_invs)

    rate = lambda e: np.log(e[:-1] / e[1:]) / np.log(h_invs[1:] / h_invs[:-1])
    print(f"h_invs              : {h_invs}")
    print(f"L2, f = Pi(f, V)    : {errs_Pi},  rates: {rate(errs_Pi)}")
    print(f"L2, f = ufl (QDEG)  : {errs_ufl},  rates: {rate(errs_ufl)}")
    print(f"delta = int (Pi f - f) over inclusion : {deltas}")

    plt_sclr_log(h_invs, errs_Pi, title='L2 u_h - u, f = Pi(f, V)', xlabel="h^-1", ylabel="||-||_L2")
    plt_sclr_log(h_invs, errs_ufl, title='L2 u_h - u, f by quadrature', xlabel="h^-1", ylabel="||-||_L2")
