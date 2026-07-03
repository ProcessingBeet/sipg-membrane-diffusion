"""
Test zbieżności solution-to-solution (bez analitycznego u_ex).

Idea:
    1. Rozwiąż na siatce referencyjnej h_ref (gęstej) -> uh_ref
    2. Dla każdego h_inv < h_ref:
        a. Rozwiąż na grubej siatce -> uh_coarse
        b. Interpoluj uh_ref na grubą siatkę -> uh_ref_coarse
        c. Licz ||uh_coarse - uh_ref_coarse||_{L2, Lmax}
    3. Rysuj log-log błędów vs h = 1/h_inv

Wymaga: src.assembler, src.topology, src.visualization, src.postprocess
dokładnie tak jak test4.
"""

from mpi4py import MPI
import numpy as np
from dolfinx.fem import Function, functionspace, create_interpolation_data
from ufl import SpatialCoordinate, div, grad, conditional, gt
from ufl import exp, sin, cos, pi

from src.assembler import *
from src.topology import *
from src.visualization import *
from src.postprocess import *


# ---------------------------------------------------------------------------
# Funkcje testu – te same co w test4
# ---------------------------------------------------------------------------

def u_1(x):
    return x[0]**2 + x[1]**2 + 2

def u_2(x):
    return x[0]**2 + x[1]**2 + 1

def u_ex(x):
    return np.where(x[1] > 0.5, u_1(x), u_2(x))

def kpa_fun(x):
    return 1.0 + x[0] - x[0]   # stałe 1, ale zachowuje kształt array

def T_np(x):
    return 1.0 + x[0] - x[0]

def f_ufl_pieces(x, kpa_expr):
    from ufl import div, grad
    from ufl import conditional, gt
    f1 = -div(kpa_expr * grad(x[0]**2 + x[1]**2 + 2))
    f2 = -div(kpa_expr * grad(x[0]**2 + x[1]**2 + 1))
    return conditional(gt(x[1], 0.5), f1, f2)


def build_problem(h_inv, p, sgma):
    """Buduje siatkę, interpoluje funkcje, zwraca (mesh, V, mt, f, kpa, T, Pi_u_ex)."""
    from dolfinx.fem import Expression
    mesh = crt_msh_sqre(h_inv, h_inv)
    V    = functionspace(mesh, ("DG", p))
    mt   = tag_msh_sqre_mdle(mesh)
    x    = SpatialCoordinate(mesh)

    kpa  = Function(V); kpa.interpolate(kpa_fun)
    T    = Function(V); T.interpolate(T_np)

    f_ufl  = f_ufl_pieces(x, kpa_fun(x))
    f_expr = Expression(f_ufl, V.element.interpolation_points)
    f      = Function(V); f.interpolate(f_expr)

    Pi_u_ex = Pi(u_ex, V)

    return mesh, V, mt, f, kpa, T, Pi_u_ex


def solve_on(h_inv, p, sgma):
    """Rozwiązuje problem, zwraca (uh, mesh, V, mt)."""
    mesh, V, mt, f, kpa, T, Pi_u_ex = build_problem(h_inv, p, sgma)
    uh = crt_form_dirKacz_possLin_sqreMemMid_v2(
        mesh, mt,
        kpa=kpa, f=f, g=Pi_u_ex, T=T,
        p=p, sgma=sgma,
        petsc_opt={
            "ksp_type":  "cg",
            "pc_type":   "jacobi",
            "ksp_rtol":  1e-10,
        },
    )
    return uh, mesh, V, mt


def interpolate_to(uh_src, V_dst):
    """
    Interpoluje uh_src (zdefiniowane na mesh_src) do przestrzeni V_dst
    (zdefiniowanej na innej siatce) używając dolfinx 0.9/0.10 API:
        create_interpolation_data(V_to, V_from, cells) 
        + interpolate_nonmatching(u0, cells, interp_data)
    """
    mesh_dst  = V_dst.mesh
    V_src     = uh_src.function_space
    tdim      = mesh_dst.topology.dim
    cells     = np.arange(
        mesh_dst.topology.index_map(tdim).size_local, dtype=np.int32
    )

    interp_data = create_interpolation_data(V_dst, V_src, cells, padding=1e-10)

    uh_on_dst = Function(V_dst)
    uh_on_dst.interpolate_nonmatching(uh_src, cells, interp_data)
    return uh_on_dst


# ---------------------------------------------------------------------------
# Główna funkcja testu
# ---------------------------------------------------------------------------

def test_s2s(p=1, h_ref=80, h_coarse_list=None, log_scle=False):
    """
    Parameters
    ----------
    p            - stopień wielomianów DG
    h_ref        - gęstość siatki referencyjnej (h = 1/h_ref)
    h_coarse_list - lista h_inv dla grubych siatek; None -> automatyczna
    log_scle     - czy logarytmicznie rozmieszczać siatki

    Returns
    -------
    h_invs, l2errs, lmaxerrs, uh_ref, err_fun (ostatni z pętli)
    """
    sgma = 20 * p**2

    # --- siatka referencyjna ---
    print(f"Solving reference problem on h_inv={h_ref}...")
    uh_ref, mesh_ref, V_ref, mt_ref = solve_on(h_ref, p, sgma)
    print(f"  dofs_ref = {V_ref.dofmap.index_map.size_global}")

    # --- grube siatki ---
    if h_coarse_list is None:
        if log_scle:
            ln_max = int(np.floor(np.log(h_ref)))
            h_coarse_list = np.unique(
                np.floor(np.exp(np.arange(1, ln_max))).astype(int) + 2
            )
            h_coarse_list = h_coarse_list[h_coarse_list < h_ref]
        else:
            h_coarse_list = np.arange(4, h_ref, max(1, h_ref // 15), dtype=int)

    l2errs   = []
    lmaxerrs = []
    h_invs   = []
    err_fun  = None

    for h_inv in h_coarse_list:
        print(f"  h_inv={h_inv:4d}  ...", end="", flush=True)

        # rozwiąż na grubej siatce
        uh_c, mesh_c, V_c, mt_c = solve_on(h_inv, p, sgma)

        # interpoluj referencję na grubą siatkę
        uh_ref_on_c = interpolate_to(uh_ref, V_c)

        # błąd
        err_fun = Function(V_c)
        err_fun.x.array[:] = uh_c.x.array - uh_ref_on_c.x.array

        dx_far, _ = trim_meas_mt(mesh_c, mt_c, 1)
        l2   = norm_fun_L2(err_fun, mesh_c, dx=dx_far)
        lmax = norm_fun_Lmax(err_fun)

        l2errs.append(l2)
        lmaxerrs.append(lmax)
        h_invs.append(h_inv)
        print(f"  L2={l2:.3e}  Lmax={lmax:.3e}")

    h_invs = np.array(h_invs)

    # --- rząd zbieżności (regresja log-log) ---
    if len(h_invs) > 2:
        log_h  = np.log(1.0 / h_invs)
        log_e2 = np.log(np.array(l2errs)   + 1e-30)
        log_em = np.log(np.array(lmaxerrs) + 1e-30)
        rate_l2,   _ = np.polyfit(log_h, log_e2, 1)
        rate_lmax, _ = np.polyfit(log_h, log_em, 1)
        print(f"\nEstimated convergence rate  L2={rate_l2:.2f}  Lmax={rate_lmax:.2f}")
        print(f"(expected ~{p+1} for L2, ~{p+1} for Lmax in DG-{p})")

    return h_invs, l2errs, lmaxerrs, uh_ref, err_fun


# ---------------------------------------------------------------------------
# Uruchomienie
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    p     = 1
    h_ref = 80      # referencja – ok. 60^2 * 2 trójkąty, powinno się zmieścić
                    # spokojnie w 16 GB dla DG-1

    h_coarse_list = [4, 6, 8, 10, 14, 18, 24, 32, 42]   # < h_ref

    h_invs, l2errs, lmaxerrs, uh_ref, err_fun = test_s2s(
        p=p,
        h_ref=h_ref,
        h_coarse_list=h_coarse_list,
        log_scle=False,
    )

    # wykresy
    plt_sclr_log(h_invs, l2errs,   title="L2 s2s")
    plt_sclr_log(h_invs, lmaxerrs, title="Lmax s2s")
    plt_fun_3d(err_fun)   # błąd ostatniej (najgęstszej grubej) siatki