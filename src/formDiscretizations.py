from ufl import inner, grad, jump, avg, dx

''' 
Naming: [obj]_[subtype_obj]_[var]

obj:
    form - form;
    rhs - right hand side of variational problem;

subtypes:
    sipgKacz - symmetric interior penalty, Kedem-Katchalsky membrane;

variations:
    poss - Poisson problem, -Δu = f;
    Nitche - enforcing boundary conditions via Nitche method;

Parameters order: 

1. trial function + test function 2. domain parameters 3. model parameters 4. discretization parameters

Notation (as in the thesis):
    he    - h_e, facet length (ufl.FacetArea),
    eta   - penalty parameter, the same on interior non-membrane facets and on the exterior boundary,
    eps_e - membrane permeability, the membrane term is eps_e^{-1} [u].[v] on Gamma_i,
    dS_int, dS_mem, ds_ext - facets of E_h^0 - E_i, E_i and E_h^boundary (meshtags 2, 1, untagged).
'''




def form_sipgKacz_poss(
    # 1.
        u, v, 
    # 2.
        dS_int, dS_mem, he, n,
    # 3. 
        eta, eps_e=None
    ):
    """
    SIPG bilinear form a(u, v).

    Parameters
    ----------
    u, v      - trial / test functions
    dS_int    - interior facet measure (dS(2) - non-membrane interfaces)
    dS_mem    - membrane facet measure  (dS(1))
    he        - facet length h_e (FacetArea)
    n         - FacetNormal
    eta       - SIPG penalty parameter
    eps_e     - membrane permeability; if None, membrane treated as plain SIPG

    returns a : ufl form
    """
    # volume term
    a = inner(grad(u), grad(v)) * dx

    # interior interfaces (non-membrane)
    a += (
          (eta / avg(he)) * inner(jump(u, n), jump(v, n)) * dS_int
        - inner(jump(u, n), avg(grad(v))) * dS_int
        - inner(avg(grad(u)), jump(v, n)) * dS_int
    )

    if eps_e is None:
        # membrane without transmission – plain SIPG
        a += (
              (eta / avg(he)) * inner(jump(u, n), jump(v, n)) * dS_mem
            - inner(jump(u, n), avg(grad(v))) * dS_mem
            - inner(avg(grad(u)), jump(v, n)) * dS_mem
        )
    else:
        # membrane with transmission – replace SIPG penalty by Kedem-Katchalsky term
        a += (1.0 / eps_e('+')) * inner(jump(u, n), jump(v, n)) * dS_mem

    return a


def form_sipgKacz_poss_Nitche(
    # 1.
    u, v,
    # 2.
    dS_int, dS_mem, ds_ext,
    he, n,
    # 3.
    eta, eps_e=None,
    ):
    """
    SIPG bilinear form B_sipg(u, v), with weak (Nitsche) imposition of the
    exterior Dirichlet condition, one penalty eta on all non-membrane facets.

    Parameters
    ----------
    u, v      - trial / test functions
    dS_int    - interior facet measure (dS(2) - non-membrane interfaces)
    dS_mem    - membrane facet measure  (dS(1))
    ds_ext    - exterior boundary measure (ds)
    he        - facet length h_e (FacetArea)
    n         - FacetNormal
    eta       - penalty parameter (interior facets and exterior boundary)
    eps_e     - membrane permeability; if None, membrane treated as plain SIPG
    returns a : ufl form
    """
    a = form_sipgKacz_poss(u, v, dS_int, dS_mem, he, n, eta, eps_e)

    # exterior boundary – weak (Nitsche) Dirichlet imposition
    a += (
          (eta / he) * inner(u, v) * ds_ext
        - inner(inner(grad(u), n), v) * ds_ext
        - inner(inner(grad(v), n), u) * ds_ext
    )

    return a


def lhs_sipgKacz_poss(
    #1. 
        v, 
    #2. 
        dS_int, dS_mem, he, n, 
    #3. 
        f, eps_e, g,
    #4. 
        eta, qdeg=None
    ):
    """
    Linear form L(v) for form_sipgKacz_poss() function.

    Parameters
    ----------
    v         - test function
    dS_int, dS_mem, he, n, eps_e, eta - as in form_sipgKacz_poss()
    f         - source term (volume)
    g         - Dirichlet lift; if None, only volume term
    qdeg      - quadrature degree for f term; None lets UFL estimate it

    returns L
    """
    dx_f = dx if qdeg is None else dx(metadata={"quadrature_degree": qdeg})
    L = inner(f, v) * dx_f

    if g is not None:
        L -= form_sipgKacz_poss(g, v, dS_int, dS_mem, he, n, eta, eps_e)

    return L

def lhs_sipgKacz_poss_Nitche(
    # 1.
    v,
    # 2.
    ds_ext, he, n,
    # 3.
    f, g,
    # 4.
    eta, qdeg=None,
    ):
    """
    Linear form F(v) = (f, v) + int_{dOmega} g (eta h_e^{-1} v - grad v . n)
    for form_sipgKacz_poss_Nitche().

    Parameters
    ----------
    v         - test function
    ds_ext    - exterior boundary measure (ds)
    he, n     - facet length / facet normal (must match a())
    f         - source term (volume)
    g         - Dirichlet data on exterior boundary; None -> homogeneous
    eta       - penalty parameter (must match a())
    qdeg      - quadrature degree for f term; None lets UFL estimate it
    returns L
    """
    dx_f = dx if qdeg is None else dx(metadata={"quadrature_degree": qdeg})
    L = inner(f, v) * dx_f

    if g is not None:
        L += (
              (eta / he) * inner(g, v) * ds_ext
            - inner(inner(grad(v), n), g) * ds_ext
        )

    return L
