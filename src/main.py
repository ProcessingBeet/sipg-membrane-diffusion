from dolfinx.fem import Function, functionspace, Expression
import numpy as np
import ufl
from ufl import SpatialCoordinate, div, grad, conditional, gt, le
# for functions
from ufl import exp, sin, cos, pi
from src.assembler import *
from src.topology import *
from src.visualization import *
from src.postprocess import *
from ufl import And, ge, le


def u_1(x):
    r2 = (x[0]-0.5)**2 + (x[1]-0.5)**2
    mask = r2 < 0.2**2
    r2[mask] += np.exp(-1.0 / (1.0 - r2[mask] / 0.2**2))
    
    return r2

def u1_ufl(x):
    r2 = (x[0]-0.5)**2 + (x[1]-0.5)**2
    return r2 + ufl.conditional(
        ufl.lt(r2, 0.2**2),
        ufl.exp(-1.0 / (1.0 - r2 / 0.2**2)),
        0.0,
    )

def u_2(x):
    return (x[0]-0.5)**2 + (x[1]-0.5)**2 + 1

def u2_ufl(x):
    return (x[0]-0.5)**2 + (x[1]-0.5)**2 + 1

def T_np(x):
    return 0.5 + x[0] - x[0]

def T_ufl(x):
    return 0.5 + x[0] - x[0]

def kpa_fun(x):
    values = 1 + x[0] - x[0]
    return values

def inside_incl(x, a=0.25, b=0.75):
    return And(And(ge(x[0], a), le(x[0], b)), And(ge(x[1], a), le(x[1], b)))

def inside_incl_np(x, a=0.25, b=0.75):
    return (x[0] >= a) & (x[0] <= b) & (x[1] >= a) & (x[1] <= b)


def u_ex_incl(x):
    return np.where(inside_incl_np(x), u_1(x), u_2(x))

def u_ex_ufl_incl(x):
    return conditional(inside_incl(x), u1_ufl(x), u2_ufl(x))

def f_ufl_pieces_incl(x, kpa_expr):
    f1_ufl = -div(kpa_expr * grad(u1_ufl(x)))
    f2_ufl = -div(kpa_expr * grad(u2_ufl(x)))
    return conditional(inside_incl(x), f1_ufl, f2_ufl)


def set_domain_and_functions_incl(h_inv, p):
    mesh = crt_msh_sqre(h_inv, h_inv)
    V = functionspace(mesh, ("DG", p))
    mt = tag_msh_sqre_incl(mesh)          # <-- jedyna realna zmiana
    bcs = bcs_msh_sqre(V)                 # bez zmian
    x = SpatialCoordinate(mesh)

    f = Function(V)
    kpa = Function(V)
    kpa.interpolate(kpa_fun)

    f_ufl = f_ufl_pieces_incl(x, kpa_fun(x))
    f_expr = Expression(f_ufl, V.element.interpolation_points)
    f.interpolate(f_expr)

    T = Function(V)
    T.interpolate(T_np)

    return mesh, V, mt, f, kpa, T


if __name__ == "__main__":
    p = 1; h_inv = 300
    sgma = 20 * p**2
    mesh, V, mt, f, kpa, T = set_domain_and_functions_incl(h_inv, p)
    Pi_u_ex = Pi(u_ex_incl, V)

    uh = crt_form_dirKacz_possLin_sqreMemSqre_v2(
            mesh, mt,
            kpa=kpa, f=f, g=Pi_u_ex, T=T,
            p=p, sgma=sgma, 
            petsc_opt = {
                "ksp_type": "cg",
                "ksp_rtol": 1e-8,
                "pc_type": "hypre",
                "pc_hypre_type": "boomeramg",
                "pc_hypre_boomeramg_strong_threshold": 0.5,
                "pc_hypre_boomeramg_coarsen_type": "HMIS",
                "pc_hypre_boomeramg_interp_type": "ext+i",
                "ksp_converged_reason": None,
            }
        )
    err_fun = Function(V); err_fun.x.array[:] = uh.x.array - Pi_u_ex.x.array
    plt_fun_3d(err_fun)
    dx_far, _ = trim_meas_mt_lay(mesh, mt, 1, 2)
    dx_close, _ = trim_meas_mt_lay(mesh, mt, 1, 1)
    lmaxerr = norm_fun_Lp(err_fun, mesh, 100, dx=dx_far)
    l2errFar = norm_fun_L2(err_fun, mesh, dx=dx_far)
    l2errClose = norm_fun_L2(err_fun, mesh, dx=dx_close)
    l2err = norm_fun_L2(err_fun, mesh)

    print(lmaxerr, l2errFar, l2errClose, l2err)
