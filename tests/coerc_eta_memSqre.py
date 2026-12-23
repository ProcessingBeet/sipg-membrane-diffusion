from dolfinx.fem import Function, functionspace, form
from dolfinx.fem.petsc import assemble_matrix
from ufl import TrialFunction, TestFunction, FacetNormal, FacetArea, Measure
from scipy.sparse import csr_matrix
import scipy.linalg as sla
import basix
import numpy as np
import matplotlib.pyplot as plt
from src.formDiscretizations import *
from src.topology import *
from src.postprocess import *

# For which penalty eta is B_sipg coercive on V_h (Theorem 1: sufficient eta > 4 C_T).
# B_sipg(eta) = grad + mem + cons + eta * jmp1 (jmp1 = penalty part with eta = 1), so all
# matrices are assembled once and eta only scales one of them (no recompilation in eta).
#   eta_crit   - smallest eta with B_sipg positive definite (bisection, Cholesky as test),
#   alpha_*    - lambda_min(A, M_*),    largest alpha with B(v,v) >= alpha ||v||_*^2 on V_h,
#   alpha_sipg - lambda_min(A, M_sipg), the same for ||.||_sipg.
# Dense algebra, so only small meshes; eta_crit should not depend on h (uniform mesh).
# Run serially: getValuesCSR returns only the local part of A.


def inside_incl_np(x, a=0.25, b=0.75):
    return (x[0] >= a) & (x[0] <= b) & (x[1] >= a) & (x[1] <= b)


def est_CT(p):
    """
    Sharp constant of the inverse trace inequality used in Theorem 1,
        ||grad v||_{L2(dK)}^2 <= C_T h_K^{-1} ||grad v||_{L2(K)}^2,   grad v in [P_{p-1}(K)]^2,
    for the triangle of crt_msh_sqre (right isosceles, h_K = sqrt(2) * leg; scale invariant).
    ----------
    p - int
        degree of polynomials in V_h

    returns C_T
    """
    pws = [(i, j) for i in range(p) for j in range(p - i)]              # monomials of P_{p-1}
    phi = lambda X: np.array([X[:, 0]**i * X[:, 1]**j for i, j in pws])

    qp, qw = basix.make_quadrature(basix.CellType.triangle, 2 * p)
    Mv = (phi(qp) * qw) @ phi(qp).T

    t, w = np.polynomial.legendre.leggauss(p + 1); t = 0.5 * (t + 1); w = 0.5 * w
    Mb = np.zeros_like(Mv)
    for xa, xb in [((0, 0), (1, 0)), ((0, 0), (0, 1)), ((1, 0), (0, 1))]:
        xa, xb = np.array(xa, float), np.array(xb, float)
        X = xa[None, :] + t[:, None] * (xb - xa)[None, :]
        Mb += (phi(X) * w * np.linalg.norm(xb - xa)) @ phi(X).T

    return np.sqrt(2) * sla.eigh(Mb, Mv, eigvals_only=True)[-1]


def crt_mat_dense(a):
    A = assemble_matrix(form(a)); A.assemble()
    return csr_matrix(A.getValuesCSR()[::-1], shape=A.getSize()).toarray()


def asm_mats_memSqre(h_inv, eps, p, eta_chk=10.0):
    """
    Assembles dense matrices of grad, jmp1, mem, avg, cons and checks that
    grad + eta * jmp1 + mem + cons is exactly the matrix of the method (form_sipgKacz_poss_Nitche,
    with h = h_e and sigma = gamma = eta) for eta = eta_chk.
    ----------
    h_inv - int, divisible by 4
    eps - float, membrane permeability, T = 1 / eps
    p - int

    returns dict of dense matrices
    """
    mesh = crt_msh_sqre(h_inv, h_inv)
    mt = tag_msh_sqre_incl(mesh)
    V = functionspace(mesh, ("DG", p))
    T = Function(functionspace(mesh, ("DG", 0))); T.x.array[:] = 1.0 / eps
    u, v = TrialFunction(V), TestFunction(V)

    mats = {k: crt_mat_dense(F) for k, F in crt_form_normSipg_cmps(u, v, mesh, mt, T, 1.0).items()}

    dS = Measure("dS", domain=mesh, subdomain_data=mt); ds = Measure("ds", domain=mesh)
    A_mtd = crt_mat_dense(form_sipgKacz_poss_Nitche(u, v, dS(2), dS(1), ds, FacetArea(mesh), FacetNormal(mesh), eta_chk, eta_chk, T))
    A_cmp = mats["grad"] + eta_chk * mats["jmp"] + mats["mem"] + mats["cons"]
    chk = np.abs(A_mtd - A_cmp).max() / np.abs(A_mtd).max()
    assert chk < 1e-12, f"norm components do not match the method, rel. diff {chk:.1e}"

    return mats


def is_spd(A):
    try:
        np.linalg.cholesky(A)
        return True
    except np.linalg.LinAlgError:
        return False


def est_eta_crit(mats, eta_lo=1e-2, eta_hi=1e3, rtol=1e-4):
    """
    Smallest eta with grad + mem + cons + eta * jmp1 positive definite.
    lambda_min is nondecreasing in eta (jmp1 is positive semidefinite), so bisection works.
    """
    A0 = mats["grad"] + mats["mem"] + mats["cons"]
    assert is_spd(A0 + eta_hi * mats["jmp"]) and not is_spd(A0 + eta_lo * mats["jmp"])
    while eta_hi - eta_lo > rtol * eta_hi:
        eta = np.sqrt(eta_lo * eta_hi)
        if is_spd(A0 + eta * mats["jmp"]):
            eta_hi = eta
        else:
            eta_lo = eta
    return eta_hi


def est_alpha(mats, eta):
    """
    lambda_min of B_sipg w.r.t. ||.||_* and ||.||_sipg, i.e. sharp coercivity constants on V_h.
    Negative value - B_sipg not coercive for this eta.
    """
    A = mats["grad"] + mats["mem"] + mats["cons"] + eta * mats["jmp"]
    M_sipg = mats["grad"] + mats["mem"] + eta * mats["jmp"]
    M_star = M_sipg + mats["avg"]
    a_star = sla.eigh(A, M_star, eigvals_only=True, subset_by_index=[0, 0])[0]
    a_sipg = sla.eigh(A, M_sipg, eigvals_only=True, subset_by_index=[0, 0])[0]
    lmin = np.linalg.eigvalsh(A)[0]
    return a_star, a_sipg, lmin


def alpha_theory(eta, CT):
    # Theorem 1, valid only for eta > 4 C_T
    return min(0.5, 1 - 4 * CT / eta, 1 / (4 * CT))


if __name__ == "__main__":
    ps = [1, 2]; h_invs = [4, 8, 16]; eps_vals = [1e-3, 1.0, 1e3]
    eta_fac = np.array([0.5, 1, 2, 3, 5, 10, 20, 40, 80, 160, 320])     # eta = eta_fac * p^2

    for p in ps:
        CT = est_CT(p)
        print(f"\n===== p = {p}: C_T = {CT:.4f}, 4 C_T = {4*CT:.3f} (Theorem 1, sufficient)")

        print("eta_crit (B_sipg positive definite):")
        for eps in eps_vals:
            row = []
            for h_inv in h_invs:
                mats = asm_mats_memSqre(h_inv, eps, p)
                row.append(est_eta_crit(mats))
            print(f"  eps {eps:.0e} : " + ", ".join(f"h_inv {h}: {e:.4f}" for h, e in zip(h_invs, row))
                  + f"   4 C_T / eta_crit = {4*CT/row[-1]:.1f}")

        mats = asm_mats_memSqre(8, 1.0, p)
        etas = eta_fac * p**2; res = np.array([est_alpha(mats, eta) for eta in etas])
        print("coercivity constants, h_inv = 8, eps = 1:")
        print("       eta    alpha_*  alpha_sipg   lambda_min(A)  alpha_theory")
        for eta, (a_s, a_g, lm) in zip(etas, res):
            a_t = alpha_theory(eta, CT)
            print(f"  {eta:8.1f}  {a_s: .4f}   {a_g: .4f}    {lm: .3e}     " + (f"{a_t:.4f}" if a_t > 0 else "  -"))

        plt.figure()
        plt.semilogx(etas, res[:, 0], marker='o', label="alpha_* (numerical)")
        plt.semilogx(etas, res[:, 1], marker='s', label="alpha_sipg (numerical)")
        eta_t = etas[etas > 4 * CT]
        plt.semilogx(eta_t, [alpha_theory(e, CT) for e in eta_t], 'k--', label="alpha (Theorem 1)")
        plt.axvline(4 * CT, c='gray', ls=':', label="4 C_T")
        plt.axhline(0, c='k', lw=0.5)
        plt.ylim(-0.5, 1.05)
        plt.xlabel("eta"); plt.ylabel("alpha"); plt.title(f"coercivity constant, p = {p}, h = 1/8, eps = 1")
        plt.legend(); plt.grid(True, which="both", linestyle="--", linewidth=0.5)
        plt.show()
