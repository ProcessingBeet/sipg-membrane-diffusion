import numpy as np
from dolfinx.fem import (
    functionspace,
    Function
)
from dolfinx.fem.petsc import LinearProblem
from ufl import (
    TrialFunction, TestFunction, FacetNormal, FacetArea,
    Measure
)
from ufl.core.expr import Expr

from src.formDiscretizations import *
from src.topology import bcs_msh_sqre

''' 
Naming: [action]_[obj]_[subtype_obj]_[var1]_[var2]_.._[ver]

actions:
    crt - create;

obj:
    form - form;

subtypes:
    dirKacz - with general dirichlet boundary condition, Kaczalski membrane;

variations:
    possLin - linear Poisson problem, -Δu = f;
    sqreMemMid - square domain with single membrane in the middle (y=0.5);
    sqreMemSqre - square domain with square membrane on 


Parameters order:

1. domain 2. model parameters 3. discretization parameters 4. numerical parameters 5. implementation parameters

'''

def Pi(fun, V):
        '''
        Projection to V functionspace. 
        Has to be local due to fenics functionspace identification.
        -----------
        fun - callable | Function(V') obj
        
        returns Function(V)
        '''
        Pi_fun = Function(V)
        if callable(fun):
            Pi_fun.interpolate(fun)
        elif fun is None:
            Pi_fun = None
        else:
            Pi_fun.interpolate(fun._cpp_object)
        
        return Pi_fun

def crt_form_dirKacz_possLin_sqreMemSqre(
    # 1. 
        mesh, mt,
    # 2. 
        f, g = None, eps_e = None, 
    # 3. 
        eta = 40.0, p = 1, qdeg = None,
    # 4.
        petsc_opt={
                "ksp_type": "preonly",
                "pc_type": "lu",
                "pc_factor_mat_solver_type": "mumps",
        },
    # 5.
        verbalize = False,
        condInfo=False
    ):
    """
    Builds and solves DG for:

        -∇·(∇u) = f  in Ω
        u = g           on ∂Ω

    ----------
    mesh - mesh
    mt - meshtags 
        2 for inner facets, not the membrane. 1, for the membrane
    bcs - dirchletbcs
        dirchlets boundary conditions
    f - callable | Function(V*) | ufl expression
        flux function; callable and Function are interpolated to V (Pi),
        ufl expression is integrated directly with quadrature of degree qdeg
    g - callable | Function(V*) | None
    dirichlet boundary condition, None yields 0 dirichlet condition.
    eps_e - Function(V*)
        membrane permeability, None treats the membrane as plain SIPG facets
    eta - float
        SIPG penalty parameter for interior facets, penalty eta / h_e
    petsc_opt - dict
        options for linear solver
    p - int
        degree of polynomials in DG space
    qdeg - int | None
        quadrature degree for f term; None lets UFL estimate it
    verbalize - bool
        printing additional informations

    returns solution uh
    -----------
    TODOs:
    1. Only squares are valid domains due to problem with boundary conditions and funtion space identification.
    I would like to make modular code, so boundary is found by diffrent functions, but it would require giving here V
    space as input, so its the same. Or leave searching boundary function here like it is now, but this is nontrivial 
    problem, and I think it should be handled externally.
    """
    # space handling
    V = functionspace(mesh, ("DG", p))
    dS = Measure("dS", domain=mesh, subdomain_data=mt)

    u, v = TrialFunction(V), TestFunction(V)
    n = FacetNormal(mesh)
    he = FacetArea(mesh)

    # bcs have to be here due to fenics functionspace identification 

    #1.ToDo underneath
    bcs = bcs_msh_sqre(V)

    # function handling, ufl expression of f is not interpolated, but integrated in form
    Pi_f = f if (isinstance(f, Expr) and not isinstance(f, Function)) else Pi(f, V)
        
    # form definition, search disctretizations.py for further definitions
    a = form_sipgKacz_poss(u, v, dS(2), dS(1), he, n, eta, eps_e)
    L = lhs_sipgKacz_poss(v, dS(2), dS(1), he, n, Pi_f, eps_e, g, eta, qdeg)

    problem = LinearProblem(
        a, L, bcs=bcs,
        petsc_options=petsc_opt,
        petsc_options_prefix="form_dirKacz_sipg",
    )

    uh = problem.solve()
    
    # getting condition number approx
    cond = None 
    if condInfo:
        A = problem.A
        A.assemble()

        from scipy.sparse import csr_matrix
        from scipy.sparse.linalg import eigsh

        Asp = csr_matrix(A.getValuesCSR()[::-1], shape=A.size)

        lmax = eigsh(Asp, k=1, which="LA", return_eigenvectors=False)[0]
        lmin = eigsh(Asp, k=1, sigma=0, which="LM", return_eigenvectors=False)[0]

        cond = lmax / lmin

    # add lifting of g to zero solution
    if g is not None:
        uh.x.array[:] += g.x.array

    if verbalize:
        print(f"max u : {uh.x.array.max():.6f}")
        print(f"NaN?  : {np.any(np.isnan(uh.x.array))}")

    return uh, cond


def crt_form_dirKacz_possLin_sqreMemSqre_v2(
    # 1.
    mesh, mt,
    # 2.
    f, g = None, eps_e = None,
    # 3.
    eta = 40.0, p = 1, qdeg = None,
    # 4.
    petsc_opt = {
        "ksp_type": "preonly",
        "pc_type": "lu",
        "pc_factor_mat_solver_type": "mumps",
        },
    # 5.
    verbalize = False
    ):
    """
    Builds and solves DG for:
        -Δu = f  in Ω
        u = g               on ∂Ω    (imposed weakly, Nitsche method)
    i.e. B_sipg(u_h, v) = (f, v) + int_{∂Ω} g (eta h_e^{-1} v - ∇v·n)  for all v in V_h.
    ----------
    mesh - mesh
    mt - meshtags
        1 for the membrane (E_i), 2 for other interior facets; exterior facets untagged
    f - callable | Function(V*) | ufl expression
        source term; callable and Function are interpolated to V (Pi),
        ufl expression is integrated directly with quadrature of degree qdeg
    g - callable | Function(V*) | None
        Dirichlet boundary data; None yields homogeneous condition
    eps_e - Function(V*)
        membrane permeability, None treats the membrane as plain SIPG facets
    eta - float
        penalty parameter, eta / h_e on interior facets and on the exterior boundary
    petsc_opt - dict
        options for linear solver
    p - int
        degree of polynomials in DG space
    qdeg - int | None
        quadrature degree for f term; None lets UFL estimate it
    verbalize - bool
        printing additional informations
    returns solution uh
    -----------
    """
    # space handling
    V = functionspace(mesh, ("DG", p))
    dS = Measure("dS", domain=mesh, subdomain_data=mt)
    ds = Measure("ds", domain=mesh)
    u, v = TrialFunction(V), TestFunction(V)
    n = FacetNormal(mesh)
    he = FacetArea(mesh)

    # function handling, ufl expression of f is not interpolated, but integrated in form
    Pi_f = f if (isinstance(f, Expr) and not isinstance(f, Function)) else Pi(f, V)
    Pi_g = Pi(g, V) if g is not None else None

    # form definition, search disctretizations.py for further definitions
    a = form_sipgKacz_poss_Nitche(u, v, dS(2), dS(1), ds, he, n, eta, eps_e)
    L = lhs_sipgKacz_poss_Nitche(v, ds, he, n, Pi_f, Pi_g, eta, qdeg)

    problem = LinearProblem(
        a, L,
        petsc_options=petsc_opt,
        petsc_options_prefix="form_dirKacz_nitsche",
    )
    uh = problem.solve()

    if verbalize:
        print(f"max u : {uh.x.array.max():.6f}")
        print(f"NaN?  : {np.any(np.isnan(uh.x.array))}")

    return uh

