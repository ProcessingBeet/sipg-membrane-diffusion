from dolfinx.fem import Function, functionspace
import numpy as np
import ufl
from ufl import SpatialCoordinate, div, grad, conditional, Measure
from src.assembler import *
from src.topology import *
from src.visualization import *
from src.postprocess import *
from ufl import And, ge, le

# As conv_h_memSqre_nitsche, but with strong Dirichlet BC (not the method of the thesis, for comparison).
# Results: asst/conv_h_memSqre_strongBC.png, asst/conv_h_memSqre_strongBC_lmax.png, asst/conv_h_memSqre_strongBC_data.txt

QDEG = 16          # quadrature degree for f and for the error
ETA_FAC = 40       # eta = ETA_FAC * p^2
EPS_E = 2.0        # membrane permeability, jump of u* is 1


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
    # u* on Omega_0 (rest of the unit square): u + 1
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

    # f as UFL expression, integrated by quadrature in the assembler (not interpolated)
    f_ufl = f_ufl_pieces_incl(x)

    eps_e = Function(functionspace(mesh, ("DG", 0)))
    eps_e.x.array[:] = EPS_E

    return mesh, V, mt, x, f_ufl, eps_e


def conv_h_memSqre_strongBC(p, h_invs):
    lmaxerrs = []; l2errs = []; conds = []

    # IMPORTANT: h_inv must be divisible by 4, so that the mesh has
    # vertices exactly at x,y = 0.25 and 0.75 (otherwise tagging
    # will not find the interface facets and the test simply won't work).
    h_invs = np.array(h_invs)
    assert np.all(h_invs % 4 == 0)

    ratio = max(len(h_invs) // 10, 1); eta = ETA_FAC * p**2

    for idx, h_inv in enumerate(h_invs):
        if idx % ratio == 0:
            print(f"{(idx/len(h_invs))*100:.1f}% done")

        mesh, V, mt, x, f_ufl, eps_e = set_domain_and_functions_incl(h_inv, p)
        Pi_u_star = Pi(u_star_incl, V)

        uh, cond = crt_form_dirKacz_possLin_sqreMemSqre(
            mesh, mt,
            f=f_ufl, g=Pi_u_star, eps_e=eps_e,
            p=p, eta=eta, qdeg=QDEG,
            condInfo = True
        )
        conds.append(cond)
        # error against u* at quadrature points (inside cells), no layers cut
        dxq = Measure("dx", domain=mesh, metadata={"quadrature_degree": QDEG})
        err = uh - u_star_ufl_incl(x)
        lmaxerrs.append(norm_fun_Lmax_pts(err, mesh))
        l2errs.append(norm_fun_L2(err, mesh, dx=dxq))

    return h_invs, np.array(l2errs), np.array(lmaxerrs), uh, err, np.array(conds)


if __name__ == "__main__":
    p = 1; h_invs = [8, 16, 32, 64, 128]
    h_invs, l2errs, lmaxerrs, uh, err, conds = conv_h_memSqre_strongBC(p, h_invs)
    rate = lambda e: np.log(e[:-1] / e[1:]) / np.log(h_invs[1:] / h_invs[:-1])
    lines = [f"p = {p}, eta = {ETA_FAC * p**2}, eps_e = {EPS_E}, QDEG = {QDEG}, strong BC",
             f"h_invs   : {h_invs}",
             f"l2errs   : {l2errs}, rates : {rate(l2errs)}",
             f"lmaxerrs : {lmaxerrs}, rates : {rate(lmaxerrs)}",
             f"conds    : {conds}"]
    print("\n".join(lines)); sav_txt(lines, "conv_h_memSqre_strongBC_data.txt")
    plt_sclr_log(h_invs, l2errs, title=rf"$L^2$ error, strong BC, $p = {p}$", xlabel=r"$h^{-1}$",
                 ylabel=r"$\|u^* - u_h\|_{L^2}$", fname="conv_h_memSqre_strongBC.png")
    plt_sclr_log(h_invs, lmaxerrs, title=rf"$L^\infty$ error, strong BC, $p = {p}$", xlabel=r"$h^{-1}$",
                 ylabel=r"$\|u^* - u_h\|_{L^\infty}$", fname="conv_h_memSqre_strongBC_lmax.png")