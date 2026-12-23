from dolfinx.fem import Function, functionspace
import numpy as np
import ufl
from ufl import SpatialCoordinate, div, grad, conditional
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

def u_0(x):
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
    return conditional(inside_incl(x), -div(grad(u1_ufl(x))), -div(grad(u0_ufl(x))))


def set_domain_and_functions_incl(h_inv, p):
    mesh = crt_msh_sqre(h_inv, h_inv)
    V = functionspace(mesh, ("DG", p))
    mt = tag_msh_sqre_incl(mesh)
    x = SpatialCoordinate(mesh)

    f_ufl = f_ufl_pieces_incl(x)

    eps_e = Function(functionspace(mesh, ("DG", 0)))
    eps_e.x.array[:] = 2.0

    return mesh, V, mt, f_ufl, eps_e


if __name__ == "__main__":
    p = 1; h_inv = 300
    eta = 40 * p**2
    mesh, V, mt, f, eps_e = set_domain_and_functions_incl(h_inv, p)
    Pi_u_star = Pi(u_star_incl, V)

    uh = crt_form_dirKacz_possLin_sqreMemSqre_v2(
            mesh, mt,
            f=f, g=Pi_u_star, eps_e=eps_e,
            p=p, eta=eta, qdeg=16,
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
    err_fun = Function(V); err_fun.x.array[:] = uh.x.array - Pi_u_star.x.array
    plt_fun_3d(err_fun)
    dx_far, _ = trim_meas_mt_lay(mesh, mt, 1, 2)
    dx_close, _ = trim_meas_mt_lay(mesh, mt, 1, 1)
    lmaxerr = norm_fun_Lp(err_fun, mesh, 100, dx=dx_far)
    l2errFar = norm_fun_L2(err_fun, mesh, dx=dx_far)
    l2errClose = norm_fun_L2(err_fun, mesh, dx=dx_close)
    l2err = norm_fun_L2(err_fun, mesh)

    print(lmaxerr, l2errFar, l2errClose, l2err)
