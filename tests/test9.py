from dolfinx.fem import Function, functionspace, Expression, Constant
from petsc4py import PETSc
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

    kpa = Function(V)
    kpa.interpolate(kpa_fun)

    eps_c = Constant(mesh, PETSc.ScalarType(1.0))  # wartosc placeholder, podmieniana w petli

    f_ufl = f_ufl_pieces_incl(x, kpa_fun(x), eps_c)
    f_expr = Expression(f_ufl, V.element.interpolation_points)

    T_ufl_expr = T_ufl(eps_c, x)
    T_expr = Expression(T_ufl_expr, V.element.interpolation_points)

    return mesh, V, mt, kpa, eps_c, f_expr, T_expr


def update_eps_dependent(V, eps_c, eps, f_expr, T_expr):
    """Tanie: tylko podmiana wartosci Constant + interpolacja (bez rekompilacji)."""
    eps_c.value = eps

    f = Function(V)
    f.interpolate(f_expr)

    T = Function(V)
    T.interpolate(T_expr)

    return f, T


def make_eps_range(eps_min, eps_max, n_points=25, log_scle=False):
    """
    Zwraca posortowana rosnaco tablice wartosci eps w [eps_min, eps_max].
    log_scle=True -> rownomiernie na skali logarytmicznej (dobre gdy
    eps_min/eps_max roznia sie o rzedy wielkosci), inaczej liniowo.
    """
    assert eps_min > 0 and eps_max > eps_min, "wymagane 0 < eps_min < eps_max"
    if log_scle:
        eps_vals = np.logspace(np.log10(eps_min), np.log10(eps_max), num=n_points)
    else:
        eps_vals = np.linspace(eps_min, eps_max, num=n_points)
    return eps_vals


def test9(p, n, eps_min, eps_max, log_scle=False, n_points=25):
    lmaxerrs = []; l2errs = []; laerrs = []; conds = []

    eps_vals = make_eps_range(eps_min, eps_max, n_points=n_points, log_scle=log_scle)

    ratio = max(len(eps_vals) // 10, 1)
    sgma = 20 * p ** 2

    # buduj mesh/V/mt/kpa/eps_c/f_expr/T_expr TYLKO RAZ
    mesh, V, mt, kpa, eps_c, f_expr, T_expr = build_static_incl(n, p)
    dx_far, _ = trim_meas_mt_lay(mesh, mt, 1, 2)

    uh = None
    err_fun = None

    for idx, eps in enumerate(eps_vals):
        if idx % ratio == 0:
            print(f"{(idx / len(eps_vals)) * 100:.1f}% done")

        f, T = update_eps_dependent(V, eps_c, eps, f_expr, T_expr)
        Pi_u_ex = Pi(lambda x: u_ex_incl(x, eps), V)

        uh, cond = crt_form_dirKacz_possLin_sqreMemSqre(
            mesh, mt,
            kpa=kpa, f=f, g=Pi_u_ex, T=T,
            p=p, sgma=sgma,
            condInfo=True
        )
        conds.append(cond)
        err_fun = Function(V); err_fun.x.array[:] = uh.x.array - Pi_u_ex.x.array
        lmaxerrs.append(norm_fun_Lp(err_fun, mesh, 100, dx=dx_far))
        l2errs.append(norm_fun_L2(err_fun, mesh, dx=dx_far))

    return eps_vals, l2errs, lmaxerrs, laerrs, uh, err_fun, conds


if __name__ == "__main__":
    p = 1
    n = 100
    eps_min = 1e-7
    eps_max = 1e20
    eps_vals, l2errs, lmaxerrs, laerrs, uh, err, conds = test9(
        p, n, eps_min, eps_max, log_scle=True, n_points=10
    )
    plt_sclr_log(eps_vals[1:], l2errs[1:], title='Norma L2 funkcji Pi u - u_h', xlabel="Wspolczynnik epsilon", ylabel="||-||_L2")
    plt_sclr_log(eps_vals[1:], lmaxerrs[1:], title='Norma Lmax funkcji Pi u - u_h', xlabel="Wspolczynnik epsilon", ylabel="||-||_Lmax")
    print(f"epsilons : {eps_vals}, conds : {conds}")