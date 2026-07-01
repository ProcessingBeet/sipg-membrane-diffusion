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
# Nowe podejscie do funkcji testowych.
# Omega_1 = gorna polowa (x[1] > 0.5), Omega_2 = dolna polowa (x[1] < 0.5).
#
# u(x,y) = (y - 0.5) * g(x) + h(x)
#
# gdzie g(x) jest WSPOLNE dla obu kompartmentow (a wiec u_y = g(x) jest
# ciagle przez membrane Gamma: y=0.5), a h(x) ma rozne wartosci po obu
# stronach (h_plus dla y>0.5, h_minus dla y<0.5) -> caly skok [[u]] na
# membranie pochodzi wylacznie z h_plus - h_minus.
#
# Warunek Kedem-Katchalsky: kpa * u_y |_Gamma = T(x) * (u_plus - u_minus)
# Skoro u_y = g(x) niezaleznie od strony (wspolne g), a kpa = 1 (patrz
# kpa_fun), to z warunku KK:
#
#   T(x) = g(x) / (h_plus(x) - h_minus(x)) ... ale ze znakiem zgodnym
#          z konwencja strumienia "do wewnatrz", tzn:
#
#   T(x) = -u_y / (h_plus(x) - h_minus(x)) = -g(x) / (h_plus(x) - h_minus(x))
#
# Wybrane funkcje:
#   g(x)      = exp(x)
#   h_plus(x) = sin(x)        (strona y > 0.5)
#   h_minus(x)= cos(x) + 2    (strona y < 0.5)
#
# Sprawdzenie dodatniosci T na x w [0,1]:
#   h_plus - h_minus = sin(x) - cos(x) - 2 in [-3, -1.698] < 0 zawsze,
#   -g(x) = -exp(x) < 0 zawsze,
#   => T(x) = (-exp(x)) / (sin(x)-cos(x)-2) > 0 na calym [0,1].
# ---------------------------------------------------------------------------

def g_np(x):
    return np.exp(x[0])

def g_ufl(x):
    return ufl.exp(x[0])

def h_plus_np(x):
    return np.sin(x[0])

def h_plus_ufl(x):
    return ufl.sin(x[0])

def h_minus_np(x):
    return np.cos(x[0]) + 2

def h_minus_ufl(x):
    return ufl.cos(x[0]) + 2

# ---------------------------------------------------------------------------
# u_1 (y > 0.5), u_2 (y < 0.5) -- kawalkami, wspolne g, rozne h
# ---------------------------------------------------------------------------

def u_1(x):
    return (x[1] - 0.5) * g_np(x) + h_plus_np(x)

def u1_ufl(x):
    return (x[1] - 0.5) * g_ufl(x) + h_plus_ufl(x)

def u_2(x):
    return (x[1] - 0.5) * g_np(x) + h_minus_np(x)

def u2_ufl(x):
    return (x[1] - 0.5) * g_ufl(x) + h_minus_ufl(x)

def kpa_fun(x):
    values = 1 + x[0] - x[0]
    return values

# ---------------------------------------------------------------------------
# g_sol: rozwiazanie dokladne sklejone kawalkami (do warunku Dirichleta i bledu)
# uwaga: nazwa zmiennej "g" jest juz zajeta przez wspolny wspolczynnik liniowy
# powyzej, wiec funkcja dokladnego rozwiazania nazywa sie u_ex jak w oryginale.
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
# T: wspolczynnik membranowy Kedem-Katchalsky, wyliczony z warunku
#    kpa * u_y |_Gamma = T(x) * (u_plus - u_minus)  =>  T = g(x)/(h_plus-h_minus)
# Niezalezne od y (bo liczone tylko na Gamma, gdzie x[1]=0.5 z definicji),
# ale piszemy je jako funkcje x[0] zwektoryzowane tak jak T_np w oryginale.
# ---------------------------------------------------------------------------

def T_np(x):
    return g_np(x)/(h_plus_np(x) - h_minus_np(x))

def T_ufl(x): 
    return g_ufl(x)/(h_plus_ufl(x) - h_minus_ufl(x))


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
        
        #parity test
        if h_inv % 2 != 0:
            h_inv = h_inv + 1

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
                "ksp_type": "gmres",
                "pc_type": "hypre",
                "pc_hypre_type": "boomeramg",
                "ksp_rtol": 1e-8,
            }
        )

        err_fun = Function(V); err_fun.x.array[:] = uh.x.array - Pi_u_ex.x.array
        dx_far, _ = trim_meas_mt(mesh, mt, 1)
        lmaxerrs.append(norm_fun_Lmax(err_fun))
        l2errs.append(norm_fun_L2(err_fun, mesh, dx=dx_far))

    return h_invs, l2errs, lmaxerrs, laerrs, uh, err_fun



if __name__ == "__main__":
    p = 1; n_max = 200

    h_invs, l2errs, lmaxerrs, laerrs, uh, err = test4(p, n_max, log_scle=True)
    plt_sclr_log(h_invs, l2errs)
    plt_fun_3d(err)