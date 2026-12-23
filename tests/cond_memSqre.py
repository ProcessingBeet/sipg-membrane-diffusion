from dolfinx.fem import Function, functionspace, form
from dolfinx.fem.petsc import assemble_matrix
from ufl import TrialFunction, TestFunction, FacetNormal, CellDiameter, Measure
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import eigsh
import numpy as np
from src.formDiscretizations import *
from src.topology import *
from src.visualization import *

# Condition number of the system matrix A (no solve, f and g play no role).
# Membrane: T = 1/eps_12 = 0.5/eps (eps_12 = 2 eps, as for u*_eps in the thesis).
# Expected: cond ~ h^-2 (as for plain SIPG), cond ~ 1/T ~ eps for large eps
# (inclusion nearly floating, lmin ~ T h^2), cond ~ T/h for small eps (lmax ~ T h).
# Run serially: getValuesCSR returns only the local part of A.


def set_domain_incl(h_inv, T_val, p):
    mesh = crt_msh_sqre(h_inv, h_inv)
    mt = tag_msh_sqre_incl(mesh)

    T = Function(functionspace(mesh, ("DG", p)))
    T.x.array[:] = T_val

    return mesh, mt, T


def asm_mat_memSqre(mesh, mt, T, sgma, gma=None, p=1):
    """
    Assembles system matrix of the membrane problem, same forms as in assembler.py.
    ----------
    mesh - mesh
    mt - meshtags
        1 for the membrane, 2 for interior facets
    T - Function(V*)
        transmission coefficient
    sgma - float
        SIPG penalty parameter for interior facets
    gma - float | None
        None: strong Dirichlet BC (as crt_form_dirKacz_possLin_sqreMemSqre),
        float: Nitsche penalty (as crt_form_dirKacz_possLin_sqreMemSqre_v2)
    p - int
        degree of polynomials in DG space

    returns A - scipy csr_matrix
    """
    V = functionspace(mesh, ("DG", p))
    dS = Measure("dS", domain=mesh, subdomain_data=mt)
    u, v = TrialFunction(V), TestFunction(V)
    n = FacetNormal(mesh)
    h = CellDiameter(mesh)

    if gma is None:
        a = form_sipgKacz_poss(u, v, dS(2), dS(1), h, n, sgma, T)
        A = assemble_matrix(form(a), bcs=bcs_msh_sqre(V))   # bc rows/cols zeroed, 1 on diagonal
    else:
        ds = Measure("ds", domain=mesh)
        a = form_sipgKacz_poss_Nitche(u, v, dS(2), dS(1), ds, h, n, sgma, gma, T)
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


def cond_h_memSqre(p, h_invs, T_val=0.5, gma=None):
    h_invs = np.array(h_invs)
    assert np.all(h_invs % 4 == 0)
    sgma = 20 * p**2; conds = []

    for idx, h_inv in enumerate(h_invs):
        mesh, mt, T = set_domain_incl(h_inv, T_val, p)
        A = asm_mat_memSqre(mesh, mt, T, sgma, gma, p)
        lmin, lmax, cond, asym = est_cond_mat(A, chk_dense=(idx == 0))
        print(f"h_inv {h_inv:4d}, N {A.shape[0]:7d} : lmin {lmin:.3e}, lmax {lmax:.3e}, cond {cond:.3e}, asym {asym:.1e}")
        conds.append(cond)

    return h_invs, np.array(conds)


def cond_eps_memSqre(p, h_inv, eps_vals, gma=None):
    sgma = 20 * p**2; conds = []

    for eps in eps_vals:
        mesh, mt, T = set_domain_incl(h_inv, 0.5 / eps, p)
        A = asm_mat_memSqre(mesh, mt, T, sgma, gma, p)
        lmin, lmax, cond, asym = est_cond_mat(A)
        print(f"eps {eps:.1e} (T {0.5/eps:.1e}) : lmin {lmin:.3e}, lmax {lmax:.3e}, cond {cond:.3e}")
        conds.append(cond)

    return np.array(conds)


if __name__ == "__main__":
    p = 1; h_invs = [8, 16, 32, 64, 128]; gma = 500.0
    rate = lambda c, x: np.log(c[1:] / c[:-1]) / np.log(x[1:] / x[:-1])

    print("strong BC"); h_invs, conds_s = cond_h_memSqre(p, h_invs)
    print("Nitsche");   h_invs, conds_n = cond_h_memSqre(p, h_invs, gma=gma)
    print(f"rates (expected 2) strong BC : {rate(conds_s, h_invs)}, Nitsche : {rate(conds_n, h_invs)}")
    plt_sclr_logCmp(h_invs, [conds_s, conds_n], ["strong BC", "Nitsche"],
                    title="cond(A), eps = 1 (T = 0.5)", xlabel="h^-1", ylabel="cond", tempo=2)

    # eps > 1e8: lmin ~ T h^2 drops to round-off level of A, estimate is meaningless
    eps_vals = np.logspace(-7, 8, 16)
    print("Nitsche, h = 1/32"); conds_eps = cond_eps_memSqre(p, 32, eps_vals, gma=gma)
    plt_sclr_logCmp(eps_vals, [conds_eps], ["Nitsche"],
                    title="cond(A), h = 1/32", xlabel="eps", ylabel="cond")
