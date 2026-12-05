from dolfinx.fem import Function, functionspace, Expression
import numpy as np
import ufl
from ufl import SpatialCoordinate, div, grad, conditional, gt, le, Measure
# for functions
from ufl import exp, sin, cos, pi
from src.assembler import *
from src.topology import *
from src.visualization import *
from src.postprocess import *
from ufl import And, ge, le

QDEG = 8           # quadrature degree for f and for the error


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
    mt = tag_msh_sqre_incl(mesh)          # <-- the only real change
    bcs = bcs_msh_sqre(V)                 # unchanged
    x = SpatialCoordinate(mesh)

    # f as UFL expression, integrated by quadrature in the assembler (not interpolated)
    f_ufl = f_ufl_pieces_incl(x, kpa_fun(x))

    T = Function(V)
    T.interpolate(T_np)

    return mesh, V, mt, x, f_ufl, T


def conv_h_memSqre_strongBC(p, n_max, log_scle=False):
    lmaxerrs = []; h_invs = []; l2errs = []; laerrs = []; conds = []

    # IMPORTANT: h_inv must be divisible by 4, so that the mesh has
    # vertices exactly at x,y = 0.25 and 0.75 (otherwise tagging
    # will not find the interface facets and the test simply won't work).
    if log_scle:
        ln_n_max = int(np.floor(np.log(n_max)))
        raw = np.unique(np.floor(np.exp(np.arange(0, ln_n_max + 1))).astype(int) + 2)
        h_invs = np.unique(((raw + 3) // 4) * 4)
        h_invs = h_invs[h_invs > 0]
    else:
        h_invs = np.arange(4, n_max, 4).astype(int)

    ratio = max(len(h_invs) // 10, 1); sgma = 20 * p**2

    for idx, h_inv in enumerate(h_invs):
        if idx % ratio == 0:
            print(f"{(idx/len(h_invs))*100:.1f}% done")

        mesh, V, mt, x, f_ufl, T = set_domain_and_functions_incl(h_inv, p)
        Pi_u_ex = Pi(u_ex_incl, V)

        uh, cond = crt_form_dirKacz_possLin_sqreMemSqre(
            mesh, mt,
            f=f_ufl, g=Pi_u_ex, T=T,
            p=p, sgma=sgma, qdeg=QDEG,
            condInfo = True
        )
        conds.append(cond)
        # error against u_ex at quadrature points (inside cells), no layers cut
        dxq = Measure("dx", domain=mesh, metadata={"quadrature_degree": QDEG})
        err = uh - u_ex_ufl_incl(x)
        lmaxerrs.append(norm_fun_Lmax_pts(err, mesh))
        l2errs.append(norm_fun_L2(err, mesh, dx=dxq))

    return h_invs, l2errs, lmaxerrs, laerrs, uh, err, conds


if __name__ == "__main__":
    p = 1; n_max = 200
    h_invs, l2errs, lmaxerrs, laerrs, uh, err, conds = conv_h_memSqre_strongBC(p, n_max, log_scle=True)
    plt_sclr_log(h_invs, l2errs, title='L2 norm of u_h - u', xlabel="h^-1", ylabel="||-||_L2"); plt_sclr_log(h_invs, lmaxerrs, title='Lmax norm of u_h - u', xlabel="h^-1", ylabel="||-||_Lmax")
    l2errs = np.array(l2errs)
    print(f"h_invs : {h_invs}, l2errs : {l2errs}, rates : {np.log(l2errs[:-1] / l2errs[1:]) / np.log(h_invs[1:] / h_invs[:-1])}")