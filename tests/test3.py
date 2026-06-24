
from dolfinx.fem import Function, functionspace, Expression
import numpy as np
from ufl import SpatialCoordinate, div, grad

from src.assembler import * 
from src.topology import *
from src.visualization import *
from src.postprocess import * 

def u_ex(x):
    return np.exp(x[1] + x[0])*np.sin(x[0])*np.cos(x[1])

def u_ex_ufl(x):
    from ufl import exp, sin, cos
    return exp(x[1] + x[0]) * sin(x[0]) * cos(x[1])

def kpa_fun(x):
    values = 1 + x[0] - x[0]
    return values    

def set_domain_and_functions(h_inv, p):
    mesh = crt_msh_sqre(h_inv, h_inv)
    V = functionspace(mesh, ("DG", p))
    mt = tag_msh_sqre_mdle(mesh)
    bcs = bcs_msh_sqre(V)
    x = SpatialCoordinate(mesh)

    f = Function(V)
    kpa = Function(V)

    kpa.interpolate(kpa_fun)

    f_ufl = -div(kpa_fun(x) * grad(u_ex_ufl(x)))
    f_expr = Expression(f_ufl, V.element.interpolation_points)
    f.interpolate(f_expr)

    return mesh, V, mt, f, kpa

def test3(p, n_max, log_scle=False):

    lmaxerrs = []; h_invs = []; l2errs = []; laerrs = []
    ratio = n_max // 10; sgma = 10

    #make logarythmic map
    if log_scle:
        ln_n_max = int(np.floor(np.log(n_max)))
        h_invs = np.unique(
            np.floor(np.exp(np.arange(0, ln_n_max + 1))).astype(int)
        )
    else:
        h_invs = np.arange(2, n_max).astype(int)

    for h_inv in h_invs:
        if h_inv % ratio == 0:
            print(f"{h_inv/n_max*100}% done")
        if log_scle:
            print(f"{h_inv/n_max*100}% done")

        mesh, V, mt, f, kpa = set_domain_and_functions(h_inv, p)

        #interpolate to V
        Pi_u_ex = Pi(u_ex, V)
    

        uh = crt_form_dirKacz_possLin_sqreMemMid(
        #1. domain
        mesh, mt, bcs=None, 
        #2. functions
        kpa=kpa, f=f, g=Pi_u_ex, 
        #3. parameters
        p=p, sgma=sgma, 
        petsc_opt = {
            "ksp_type": "cg",
            "pc_type": "jacobi",
            "ksp_rtol": 1e-8,
        }
        )
        err_fun = Function(V); err_fun.x.array[:] = uh.x.array - Pi_u_ex.x.array
        lmaxerrs.append(norm_fun_Lmax(err_fun))
    return h_invs, l2errs, lmaxerrs, laerrs, uh

if __name__ == "__main__":
    p = 1; n_max = 20
    h_invs, l2errs, lmaxerrs, laerrs, uh= test3(p, n_max, log_scle=False)
    plt_sclr_log(h_invs, lmaxerrs)
    
