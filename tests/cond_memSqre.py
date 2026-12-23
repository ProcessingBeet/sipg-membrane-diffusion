from dolfinx.fem import Function, functionspace, form
from dolfinx.fem.petsc import assemble_matrix
from ufl import TrialFunction, TestFunction, FacetNormal, FacetArea, Measure
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import eigsh
import numpy as np
from src.formDiscretizations import *
from src.topology import *
from src.visualization import *

# Condition number kappa(A_h) of the system matrix (no solve, f and g play no role).
# Membrane: eps_e = 2 eps (as for u*_eps), eta = ETA_FAC * p^2 on all non-membrane facets.
# Expected: kappa ~ h^-2 (as for plain SIPG), kappa ~ eps for large eps
# (compartment nearly floating, lmin ~ h^2 / eps), kappa ~ 1/(eps h) for small eps (lmax ~ 1/(eps h)).
# Run serially: getValuesCSR returns only the local part of A.
# Results: asst/cond_memSqre_fig.png, asst/cond_memSqre_condVsEps.png, asst/cond_memSqre_data.txt

ETA_FAC = 40       # eta = ETA_FAC * p^2, the same as in the convergence tests


def set_domain_incl(h_inv, eps_e_val):
    mesh = crt_msh_sqre(h_inv, h_inv)
    mt = tag_msh_sqre_incl(mesh)

    eps_e = Function(functionspace(mesh, ("DG", 0)))
    eps_e.x.array[:] = eps_e_val

    return mesh, mt, eps_e


def asm_mat_memSqre(mesh, mt, eps_e, eta, strong=False, p=1):
    """
    Assembles system matrix A_h of the membrane problem, same forms as in assembler.py.
    ----------
    mesh - mesh
    mt - meshtags
        1 for the membrane, 2 for interior facets
    eps_e - Function(V*)
        membrane permeability
    eta - float
        penalty parameter
    strong - bool
        True: strong Dirichlet BC (as crt_form_dirKacz_possLin_sqreMemSqre),
        False: Nitsche (as crt_form_dirKacz_possLin_sqreMemSqre_v2, method of the thesis)
    p - int
        degree of polynomials in DG space

    returns A - scipy csr_matrix
    """
    V = functionspace(mesh, ("DG", p))
    dS = Measure("dS", domain=mesh, subdomain_data=mt)
    u, v = TrialFunction(V), TestFunction(V)
    n = FacetNormal(mesh)
    he = FacetArea(mesh)

    if strong:
        a = form_sipgKacz_poss(u, v, dS(2), dS(1), he, n, eta, eps_e)
        A = assemble_matrix(form(a), bcs=bcs_msh_sqre(V))   # bc rows/cols zeroed, 1 on diagonal
    else:
        ds = Measure("ds", domain=mesh)
        a = form_sipgKacz_poss_Nitche(u, v, dS(2), dS(1), ds, he, n, eta, eps_e)
        A = assemble_matrix(form(a))
    A.assemble()

    return csr_matrix(A.getValuesCSR()[::-1], shape=A.getSize())


def est_cond_mat(A, chk_dense=False):
    """
    Spectral condition number of symmetric A.
    lmax - Lanczos (ARPACK), the faster version of power method,
    lmin - Lanczos in shift-invert mode around 0, i.e. inverse power method with sparse LU.
    lmin < 0 means A is not SPD (penalty too small).
    ----------
    A - scipy sparse matrix
    chk_dense - bool
        compare with full spectrum from numpy (small A only)

    returns lmin, lmax, cond, asym (max |A - A^T|, eigsh assumes asym ~ 0)
    """
    asym = abs(A - A.T).max()
    lmax = eigsh(A, k=1, which="LA", return_eigenvectors=False)[0]
    lmin = eigsh(A.tocsc(), k=1, sigma=0, which="LM", return_eigenvectors=False)[0]

    if chk_dense:
        ev = np.linalg.eigvalsh(A.toarray())
        assert np.isclose(ev[0], lmin) and np.isclose(ev[-1], lmax), (ev[0], lmin, ev[-1], lmax)

    return lmin, lmax, abs(lmax / lmin), asym


def cond_h_memSqre(p, h_invs, eps=1.0, strong=False):
    h_invs = np.array(h_invs)
    assert np.all(h_invs % 4 == 0)
    eta = ETA_FAC * p**2; conds = []; lines = []

    for idx, h_inv in enumerate(h_invs):
        mesh, mt, eps_e = set_domain_incl(h_inv, 2 * eps)
        A = asm_mat_memSqre(mesh, mt, eps_e, eta, strong, p)
        lmin, lmax, cond, asym = est_cond_mat(A, chk_dense=(idx == 0))
        lines.append(f"h_inv {h_inv:4d}, N {A.shape[0]:7d} : lmin {lmin:.3e}, lmax {lmax:.3e}, cond {cond:.3e}, asym {asym:.1e}")
        print(lines[-1])
        conds.append(cond)

    return h_invs, np.array(conds), lines


def cond_eps_memSqre(p, h_inv, eps_vals, strong=False):
    eta = ETA_FAC * p**2; conds = []; lines = []

    for eps in eps_vals:
        mesh, mt, eps_e = set_domain_incl(h_inv, 2 * eps)
        A = asm_mat_memSqre(mesh, mt, eps_e, eta, strong, p)
        lmin, lmax, cond, asym = est_cond_mat(A)
        lines.append(f"eps {eps:.1e} (eps_e {2*eps:.1e}) : lmin {lmin:.3e}, lmax {lmax:.3e}, cond {cond:.3e}")
        print(lines[-1])
        conds.append(cond)

    return np.array(conds), lines


if __name__ == "__main__":
    p = 1; h_invs = [8, 16, 32, 64, 128]
    rate = lambda c, x: np.log(c[1:] / c[:-1]) / np.log(x[1:] / x[:-1])
    out = [f"p = {p}, eta = {ETA_FAC * p**2}"]

    out.append("strong BC"); print(out[-1]); h_invs, conds_s, lines = cond_h_memSqre(p, h_invs, strong=True); out += lines
    out.append("Nitsche");   print(out[-1]); h_invs, conds_n, lines = cond_h_memSqre(p, h_invs); out += lines
    out.append(f"rates (expected 2) strong BC : {rate(conds_s, h_invs)}, Nitsche : {rate(conds_n, h_invs)}"); print(out[-1])
    plt_sclr_logCmp(h_invs, [conds_s, conds_n], ["strong BC", "Nitsche"],
                    title=r"$\kappa(A_h)$, $\varepsilon = 1$", xlabel=r"$h^{-1}$", ylabel=r"$\kappa(A_h)$",
                    tempo=2, fname="cond_memSqre_fig.png")

    # eps > 1e8: lmin ~ h^2 / eps drops to round-off level of A, estimate is meaningless
    eps_vals = np.logspace(-7, 8, 16)
    out.append("Nitsche, h = 1/32"); print(out[-1]); conds_eps, lines = cond_eps_memSqre(p, 32, eps_vals); out += lines
    sav_txt(out, "cond_memSqre_data.txt")
    plt_sclr_logCmp(eps_vals, [conds_eps], ["Nitsche"],
                    title=r"$\kappa(A_h)$, $h^{-1} = 32$", xlabel=r"$\varepsilon$", ylabel=r"$\kappa(A_h)$",
                    fname="cond_memSqre_condVsEps.png")
