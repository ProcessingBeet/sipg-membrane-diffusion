from dolfinx.fem import Function, functionspace, Expression
import numpy as np
import ufl
from ufl import SpatialCoordinate, div, grad, conditional, gt
# for functions
from ufl import exp, sin, cos, pi
from src.assembler import *
from src.topology import *
from src.visualization import *
from src.postprocess import *

# ---------------------------------------------------------------------------
# Funkcje testowe per-kompartment.
# Omega_1 = gorna polowa (x[1] > 0.5), Omega_2 = dolna polowa (x[1] < 0.5).
# u_2_star to przedluzenie u_2 na caly kwadrat przez odbicie wzgledem y=0.5,
# tak by zagwarantowac ciaglosc strumienia normalnego na membranie Gamma.
# ---------------------------------------------------------------------------

def u_1(x):
    return 2 + np.exp(x[0]) * np.sin(x[1] * np.pi) * np.cos(x[1] * np.pi)

def u1_ufl(x):
    return 2 + ufl.exp(x[0]) * ufl.sin(ufl.pi * x[1]) * ufl.cos(ufl.pi * x[1])

def u_2(x):
    return 2 + 0.5 * np.exp(x[0]) * np.cos(np.pi * (x[1] - 0.5))

def u2_ufl(x):
    return 2 + 0.5 * ufl.exp(x[0]) * ufl.cos(ufl.pi * (x[1] - 0.5))

def u_2_star(x):
    # odbicie x[1] -> 1 - x[1] w u_2, zlozone z u_1 + C (C=4)
    return u_1(x) - u_2([x[0], 1 - x[1]]) + 4

def u2_star_ufl(x):
    return u1_ufl(x) - u2_ufl((x[0], 1 - x[1])) + 4

def T_np(x):
    return 2 * np.pi * np.exp(x[0]) / (4 - np.exp(x[0]))

def T_ufl(x):
    return 2 * ufl.pi * ufl.exp(x[0]) / (4 - ufl.exp(x[0]))

def kpa_fun(x):
    values = 1 + x[0] - x[0]
    return values

# ---------------------------------------------------------------------------
# g: rozwiazanie dokladne sklejone kawalkami (do warunku Dirichleta i bledu)
# ---------------------------------------------------------------------------

def u_ex(x):
    return np.where(x[1] > 0.5, u_1(x), u_2_star(x))

def u_ex_ufl(x):
    return conditional(gt(x[1], 0.5), u1_ufl(x), u2_star_ufl(x))

# ---------------------------------------------------------------------------
# f: RHS sklejone kawalkami, liczone automatycznie przez UFL (div(kpa*grad(u)))
# osobno na kazdym kawalku, zeby uniknac roznicowania przez 'conditional'
# w punkcie nieciaglosci (na Gamma to nie ma znaczenia, bo to miara zero,
# ale unikamy w ten sposob ew. problemow z roznicowaniem warunku gt()).
# ---------------------------------------------------------------------------

def f_ufl_pieces(x, kpa_expr):
    f1_ufl = -div(kpa_expr * grad(u1_ufl(x)))
    f2_ufl = -div(kpa_expr * grad(u2_star_ufl(x)))
    return conditional(gt(x[1], 0.5), f1_ufl, f2_ufl)


def set_domain_and_functions(h_inv, p):
    mesh = crt_msh_sqre(h_inv, h_inv)
    V = functionspace(mesh, ("DG", p))
    mt = tag_msh_sqre_mdle(mesh)
    bcs = bcs_msh_sqre(V)
    x = SpatialCoordinate(mesh)

    f = Function(V)
    kpa = Function(V)
    kpa.interpolate(kpa_fun)

    f_ufl = f_ufl_pieces(x, kpa_fun(x))
    f_expr = Expression(f_ufl, V.element.interpolation_points)
    f.interpolate(f_expr)

    T = Function(V)
    T.interpolate(T_np)

    return mesh, V, mt, f, kpa, T


def test4(p, n_max, log_scle=False):
    lmaxerrs = []; h_invs = []; l2errs = []; laerrs = []
    ratio = n_max // 10; sgma = 20 * p**2

    # make logarythmic map
    if log_scle:
        ln_n_max = int(np.floor(np.log(n_max)))
        h_invs = np.unique(
            np.floor(np.exp(np.arange(0, ln_n_max + 1))).astype(int)
        )
    else:
        h_invs = np.arange(2, n_max).astype(int)

    for h_inv in h_invs:
        if h_inv % ratio == 0:
            print(f"{h_inv/n_max*100:.1f}% done")
        elif log_scle:
            print(f"{h_inv/n_max*100:.1f}% done")

        mesh, V, mt, f, kpa, T = set_domain_and_functions(h_inv, p)

        # interpolate to V
        Pi_u_ex = Pi(u_ex, V)

        uh = crt_form_dirKacz_possLin_sqreMemMid(
            # 1. domain
            mesh, mt, bcs=None,
            # 2. functions
            kpa=kpa, f=f, g=Pi_u_ex, T=T,
            # 3. parameters
            p=p, sgma=sgma,
            petsc_opt={
                "ksp_type": "cg",
                "pc_type": "jacobi",
                "ksp_rtol": 1e-8,
            }
        )

        err_fun = Function(V); err_fun.x.array[:] = uh.x.array - Pi_u_ex.x.array
        lmaxerrs.append(norm_fun_Lmax(err_fun))
        l2errs.append(norm_fun_L2(err_fun, mesh))

    return h_invs, l2errs, lmaxerrs, laerrs, uh, err_fun



if __name__ == "__main__":
    p = 1; n_max = 100

    h_invs, l2errs, lmaxerrs, laerrs, uh, err = test4(p, n_max, log_scle=True)
    plt_sclr_log(h_invs, l2errs)