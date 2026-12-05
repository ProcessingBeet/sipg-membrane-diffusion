from dolfinx.fem import Function, functionspace, Expression, Constant
from petsc4py import PETSc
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
    r2 = (x[0] - 0.5) ** 2 + (x[1] - 0.5) ** 2
    mask = r2 < 0.2 ** 2
    r2[mask] += np.exp(-1.0 / (1.0 - r2[mask] / 0.2 ** 2))
    return r2


def u1_ufl(x):
    r2 = (x[0] - 0.5) ** 2 + (x[1] - 0.5) ** 2
    return r2 + ufl.conditional(
        ufl.lt(r2, 0.2 ** 2),
        ufl.exp(-1.0 / (1.0 - r2 / 0.2 ** 2)),
        0.0,
    )


def u_2(x, eps):
    return (x[0] - 0.5) ** 2 + (x[1] - 0.5) ** 2 + eps


def u2_ufl(x, eps):
    return (x[0] - 0.5) ** 2 + (x[1] - 0.5) ** 2 + eps


def T_np(eps, x):
    return 0.5 / eps + x[0] - x[0]


def T_ufl(eps, x):
    return 0.5 / eps + x[0] - x[0]


def kpa_fun(x):
    values = 1 + x[0] - x[0]
    return values


def inside_incl(x, a=0.25, b=0.75):
    return And(And(ge(x[0], a), le(x[0], b)), And(ge(x[1], a), le(x[1], b)))


def inside_incl_np(x, a=0.25, b=0.75):
    return (x[0] >= a) & (x[0] <= b) & (x[1] >= a) & (x[1] <= b)


def u_ex_incl(x, eps):
    return np.where(inside_incl_np(x), u_1(x), u_2(x, eps))


def u_ex_ufl_incl(x, eps):
    return conditional(inside_incl(x), u1_ufl(x), u2_ufl(x, eps))


def f_ufl_pieces_incl(x, kpa_expr, eps):
    f1_ufl = -div(kpa_expr * grad(u1_ufl(x)))
    f2_ufl = -div(kpa_expr * grad(u2_ufl(x, eps)))
    return conditional(inside_incl(x), f1_ufl, f2_ufl)


def build_static_incl(n, p):
    """
    Everything that does NOT depend on eps - built ONCE before the eps loop.
    eps_c is a dolfinx.fem.Constant whose value we update inside the loop
    without triggering a recompilation of the form by FFCX.
    """
    mesh = crt_msh_sqre(n, n)
    V = functionspace(mesh, ("DG", p))
    mt = tag_msh_sqre_incl(mesh)
    bcs = bcs_msh_sqre(V)
    x = SpatialCoordinate(mesh)

    eps_c = Constant(mesh, PETSc.ScalarType(1.0))  # placeholder value, replaced in the loop

    # f as UFL expression, integrated by quadrature in the assembler (not interpolated)
    f_ufl = f_ufl_pieces_incl(x, kpa_fun(x), eps_c)

    T_ufl_expr = T_ufl(eps_c, x)
    T_expr = Expression(T_ufl_expr, V.element.interpolation_points)

    return mesh, V, mt, x, eps_c, f_ufl, T_expr


def update_eps_dependent(V, eps_c, eps, T_expr):
    """Cheap: only replaces the Constant value + interpolation (no recompilation)."""
    eps_c.value = eps

    T = Function(V)
    T.interpolate(T_expr)

    return T


def make_eps_range(eps_min, eps_max, n_points=25, log_scle=False):
    """
    Returns an ascending array of eps values in [eps_min, eps_max].
    log_scle=True -> evenly on a logarithmic scale (good when
    eps_min/eps_max differ by orders of magnitude), otherwise linearly.
    """
    assert eps_min > 0 and eps_max > eps_min, "required 0 < eps_min < eps_max"
    if log_scle:
        eps_vals = np.logspace(np.log10(eps_min), np.log10(eps_max), num=n_points)
    else:
        eps_vals = np.linspace(eps_min, eps_max, num=n_points)
    return eps_vals


def conv_eps_memSqre(p, n, eps_min, eps_max, log_scle=False, n_points=25):
    lmaxerrs = []; l2errs = []; laerrs = []; conds = []

    eps_vals = make_eps_range(eps_min, eps_max, n_points=n_points, log_scle=log_scle)

    ratio = max(len(eps_vals) // 10, 1)
    sgma = 20 * p ** 2

    # build mesh/V/mt/eps_c/f_ufl/T_expr ONLY ONCE
    mesh, V, mt, x, eps_c, f_ufl, T_expr = build_static_incl(n, p)
    dxq = Measure("dx", domain=mesh, metadata={"quadrature_degree": QDEG})

    uh = None
    err = None

    for idx, eps in enumerate(eps_vals):
        if idx % ratio == 0:
            print(f"{(idx / len(eps_vals)) * 100:.1f}% done")

        T = update_eps_dependent(V, eps_c, eps, T_expr)
        Pi_u_ex = Pi(lambda x: u_ex_incl(x, eps), V)

        uh, cond = crt_form_dirKacz_possLin_sqreMemSqre(
            mesh, mt,
            f=f_ufl, g=Pi_u_ex, T=T,
            p=p, sgma=sgma, qdeg=QDEG,
            condInfo=True
        )
        conds.append(cond)
        # error against u_ex at quadrature points (inside cells), no layers cut
        err = uh - u_ex_ufl_incl(x, eps_c)
        lmaxerrs.append(norm_fun_Lmax_pts(err, mesh))
        l2errs.append(norm_fun_L2(err, mesh, dx=dxq))

    return eps_vals, l2errs, lmaxerrs, laerrs, uh, err, conds


if __name__ == "__main__":
    p = 1
    n = 100
    eps_min = 1e-7
    eps_max = 1e20
    eps_vals, l2errs, lmaxerrs, laerrs, uh, err, conds = conv_eps_memSqre(
        p, n, eps_min, eps_max, log_scle=True, n_points=10
    )
    plt_sclr_log(eps_vals, l2errs, title='L2 norm of u_h - u', xlabel="epsilon coefficient", ylabel="||-||_L2")
    plt_sclr_log(eps_vals, lmaxerrs, title='Lmax norm of u_h - u', xlabel="epsilon coefficient", ylabel="||-||_Lmax")
    print(f"epsilons : {eps_vals}, conds : {conds}")