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

# ---------------------------------------------------------------------------
# Najprostszy mozliwy test, analogiczny do dzialajacego przykladu:
#
#   u_1(x,y) = x^2 + y^2 + 2   (y > 0.5)
#   u_2(x,y) = x^2 + y^2 + 1   (y < 0.5)
#
# Skok [[u]] = u_1 - u_2 = 1 jest STALY (niezalezny od x), a co WAZNIEJSZE:
# grad(u_1) = grad(u_2) = (2x, 2y) -- gradienty sa identyczne po obu stronach,
# wiec strumien normalny kappa*du/dn jest automatycznie ciagly przez Gamma
# NIEZALEZNIE od T. To znaczy, ze ten test w ogole nie wymaga, by T mial
# jakas szczegolna wartosc zgodna z warunkiem KK -- bierzemy T = 1 (stale),
# tak jak w dzialajacym przykladzie (trans=1.0).
#
# Omega_1 = gorna polowa (x[1] > 0.5), Omega_2 = dolna polowa (x[1] < 0.5).
# ---------------------------------------------------------------------------

def u_1(x):
    return x[0]**2 + x[1]**2 + 2

def u1_ufl(x):
    return x[0]**2 + x[1]**2 + 2

def u_2(x):
    return x[0]**2 + x[1]**2 + 1

def u2_ufl(x):
    return x[0]**2 + x[1]**2 + 1

def kpa_fun(x):
    values = 1 + x[0] - x[0]
    return values

# ---------------------------------------------------------------------------
# u_ex: rozwiazanie dokladne sklejone kawalkami
# ---------------------------------------------------------------------------

def u_ex(x):
    return np.where(x[1] > 0.5, u_1(x), u_2(x))

def u_ex_ufl(x):
    return conditional(gt(x[1], 0.5), u1_ufl(x), u2_ufl(x))

# ---------------------------------------------------------------------------
# f: RHS sklejone kawalkami, liczone automatycznie przez UFL (div(kpa*grad(u)))
# osobno na kazdym kawalku, tak jak w oryginale.
# ---------------------------------------------------------------------------

def f_ufl_pieces(x, kpa_expr):
    f1_ufl = -div(kpa_expr * grad(u1_ufl(x)))
    f2_ufl = -div(kpa_expr * grad(u2_ufl(x)))
    return conditional(gt(x[1], 0.5), f1_ufl, f2_ufl)

# ---------------------------------------------------------------------------
# T: stale, T = 1, tak jak trans=1.0 w dzialajacym przykladzie.
# Nie musi spelniac zadnego "prawdziwego" warunku KK, bo gradient jest
# ciagly z definicji -- to test stabilnosci/zbieznosci samego assemblera,
# nie testu poprawnosci sprzezenia T*(skok).
# ---------------------------------------------------------------------------

def T_np(x):
    return 1.0 + x[0] - x[0]

def T_ufl(x):
    return 1.0 + x[0] - x[0]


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

    # make logarythmic map, or arange linear
    if log_scle:
        ln_n_max = int(np.floor(np.log(n_max)))
        h_invs = np.unique(
            np.floor(np.exp(np.arange(0, ln_n_max + 1))).astype(int) + 2
        )
    else:
        h_invs = np.arange(4, n_max).astype(int)

    for h_inv in h_invs:

        # counter
        if h_inv % ratio == 0:
            print(f"{(h_inv/n_max)**2*100:.1f}% done")
        elif log_scle:
            print(f"{(h_inv/n_max)**2*100:.1f}% done")

        # prepare domain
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
        # error norms
        err_fun = Function(V); err_fun.x.array[:] = uh.x.array - Pi_u_ex.x.array
        dx_far, _ = trim_meas_mt(mesh, mt, 1)
        lmaxerrs.append(norm_fun_Lmax(err_fun))
        l2errs.append(norm_fun_L2(err_fun, mesh, dx=dx_far))

    return h_invs, l2errs, lmaxerrs, laerrs, uh, err_fun



if __name__ == "__main__":
    p = 1; n_max = 200

    h_invs, l2errs, lmaxerrs, laerrs, uh, err = test4(p, n_max, log_scle=True)
    plt_sclr_log(h_invs, l2errs); plt_fun_3d(err)