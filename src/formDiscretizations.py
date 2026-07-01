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
    poss - Poisson problem with constant diffusion parametar;

Parameters order: 

1. trial function + test function 2. domain parameters 3. model parameters 4. discretization parameters
'''




def form_sipgKacz_poss(
    # 1.
        u, v, 
    # 2.
        dS_int, dS_mem, h, n,
    # 3. 
        kappa, sigma, T=None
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
    kappa     - diffusion coefficient
    sigma     - SIPG penalty parameter
    T         - transmission coefficient; if None, membrane treated as plain SIPG

    returns a : uhl 
    """
    # volume term
    a = inner(kappa * grad(u), grad(v)) * dx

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


def lhs_sipgKacz_poss(
    #1. 
        v, 
    #2. 
        dS_int, dS_mem, h, n, 
    #3. 
        f, kappa, T, g,
    #4. 
        sigma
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
    kappa, sigma, h, n - needed for SIPG boundary flux when g is Dirichlet lift

    returns L
    """
    L = inner(f, v) * dx

    if g is not None:
        L -= form_sipgKacz_poss(g, v, dS_int, dS_mem, h, n, kappa, sigma, T) #to chyba jest błąd! 

    return L


def lhs_sipgKacz_poss_v2(
    #1. 
        v, 
    #2. 
        dS_int, dS_mem, h, n, 
    #3. 
        f, kappa, T, g,
    #4. 
        sigma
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
    kappa, sigma, h, n - needed for SIPG boundary flux when g is Dirichlet lift

    returns L
    """
    L = inner(f, v) * dx

    if g is not None:
        L -= form_sipgKacz_poss(g, v, dS_int, dS_mem, h, n, kappa, sigma, T)

        # membrane with transmission changes.
        # it is important to notice, that lifting induces diffrent terms since 
        # lifting of g, r(g) does not have to be Kaczalski function, ergo 
        # usually -n\nabla r(g) != T(r(g)+ - r(g)-). 

        L -= inner(avg(grad(g)), jump(v, n)) * dS_mem + inner(jump(grad(g), n), avg(v)) * dS_mem

    return L