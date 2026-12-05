from ufl import (
    inner, grad, jump, avg, dx, dS,
    TestFunction, TrialFunction, Measure
)

''' 
Naming: [obj]_[subtype_obj]_[var]

obj:
    form - form;
    rhs - right hand side of variational problem;

subtypes:
    sipgKacz - symmetrical internal penalty;

variations:
    poss - Poisson problem, -Δu = f;
    Nitche - enforcing boundary conditions via Nitche method;

Parameters order: 

1. trial function + test function 2. domain parameters 3. model parameters 4. discretization parameters
'''




def form_sipgKacz_poss(
    # 1.
        u, v, 
    # 2.
        dS_int, dS_mem, h, n,
    # 3. 
        sigma, T=None
    ):
    """
    SIPG bilinear form a(u, v).

    Parameters
    ----------
    u, v      - trial / test functions
    dx        - volume measure
    dS_int    - interior facet measure (dS(2) - non-membrane interfaces)
    dS_mem    - membrane facet measure  (dS(1))
    h         - cell size (CellDiameter or similar)
    n         - FacetNormal
    sigma     - SIPG penalty parameter
    T         - transmission coefficient; if None, membrane treated as plain SIPG

    returns a : uhl 
    """
    # volume term
    a = inner(grad(u), grad(v)) * dx

    # interior interfaces (non-membrane)
    a += (
          (sigma / avg(h)) * inner(jump(u, n), jump(v, n)) * dS_int
        - inner(jump(u, n), avg(grad(v))) * dS_int
        - inner(avg(grad(u)), jump(v, n)) * dS_int
    )

    if T is None:
        # membrane without transmission – plain SIPG
        a += (
              (sigma / avg(h)) * inner(jump(u, n), jump(v, n)) * dS_mem
            - inner(jump(u, n), avg(grad(v))) * dS_mem
            - inner(avg(grad(u)), jump(v, n)) * dS_mem
        )
    else:
        # membrane with transmission – replace SIPG penalty by Kaczalski
        a += T('+') * inner(jump(u, n), jump(v, n)) * dS_mem

    return a


def form_sipgKacz_poss_Nitche(
    # 1.
    u, v,
    # 2.
    dS_int, dS_mem, ds_ext,
    h, n,
    # 3.
    sigma, gamma, T=None,
    ):
    """
    SIPG bilinear form a(u, v), with weak (Nitsche) imposition of the
    exterior Dirichlet condition.

    Parameters
    ----------
    u, v      - trial / test functions
    dS_int    - interior facet measure (dS(2) - non-membrane interfaces)
    dS_mem    - membrane facet measure  (dS(1))
    ds_ext    - exterior boundary measure (ds(3) - outer Dirichlet boundary)
    h         - cell size (CellDiameter or similar)
    n         - FacetNormal
    sigma     - SIPG penalty parameter (interior facets)
    gamma     - Nitsche penalty parameter (exterior boundary)
    T         - transmission coefficient; if None, membrane treated as plain SIPG
    returns a : ufl form
    """
    # volume term
    a = inner(grad(u), grad(v)) * dx

    # interior interfaces (non-membrane)
    a += (
          (sigma / avg(h)) * inner(jump(u, n), jump(v, n)) * dS_int
        - inner(jump(u, n), avg(grad(v))) * dS_int
        - inner(avg(grad(u)), jump(v, n)) * dS_int
    )

    if T is None:
        # membrane without transmission – plain SIPG
        a += (
              (sigma / avg(h)) * inner(jump(u, n), jump(v, n)) * dS_mem
            - inner(jump(u, n), avg(grad(v))) * dS_mem
            - inner(avg(grad(u)), jump(v, n)) * dS_mem
        )
    else:
        # membrane with transmission – replace SIPG penalty by Kaczalski
        a += T('+') * inner(jump(u, n), jump(v, n)) * dS_mem

    # exterior boundary – weak (Nitsche) Dirichlet imposition
    a += (
          (gamma / h) * inner(u, v) * ds_ext
        - inner(inner(grad(u), n), v) * ds_ext
        - inner(inner(grad(v), n), u) * ds_ext
    )

    return a


def lhs_sipgKacz_poss(
    #1. 
        v, 
    #2. 
        dS_int, dS_mem, h, n, 
    #3. 
        f, T, g,
    #4. 
        sigma, qdeg=None
    ):
    """
    Linear form L(v) for form_sipgKacz_poss() function.

    Parameters
    ----------
    v         - test function
    f         - source term (volume)
    dx        - volume measure
    g         - Neumann / Robin boundary data; if None, only volume term
    ds_ext    - exterior boundary measure (required when g is not None)
    sigma, h, n - needed for SIPG boundary flux when g is Dirichlet lift
    qdeg      - quadrature degree for f term; None lets UFL estimate it

    returns L
    """
    dx_f = dx if qdeg is None else dx(metadata={"quadrature_degree": qdeg})
    L = inner(f, v) * dx_f

    if g is not None:
        L -= form_sipgKacz_poss(g, v, dS_int, dS_mem, h, n, sigma, T)

    return L

def lhs_sipgKacz_poss_Nitche(
    # 1.
    v,
    # 2.
    ds_ext, h, n,
    # 3.
    f, g,
    # 4.
    gamma, qdeg=None,
    ):
    """
    Linear form L(v) for form_sipgKacz_poss(), with weak (Nitsche)
    imposition of the exterior Dirichlet condition g.

    Parameters
    ----------
    v         - test function
    ds_ext    - exterior boundary measure (ds(3))
    h, n      - cell size / facet normal (must match a())
    f         - source term (volume)
    g         - Dirichlet data on exterior boundary; None -> homogeneous
    gamma     - Nitsche penalty parameter (must match a())
    qdeg      - quadrature degree for f term; None lets UFL estimate it
    returns L
    """
    dx_f = dx if qdeg is None else dx(metadata={"quadrature_degree": qdeg})
    L = inner(f, v) * dx_f

    if g is not None:
        L += (
              (gamma / h) * inner(g, v) * ds_ext
            - inner(inner(grad(v), n), g) * ds_ext
        )

    return L