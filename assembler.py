import numpy as np
from dolfinx import default_scalar_type
from dolfinx.fem import (
    functionspace, Constant,
    Function
)
from dolfinx.fem.petsc import LinearProblem
from ufl import (
    TrialFunction, TestFunction, FacetNormal, CellDiameter,
    inner, grad, avg, jump, dx, Measure, div
)

from formDiscretizations import *

''' 
Naming: [action]_[obj]_[subtype_obj]_[var]

actions:
    crt - create;

obj:
    form - form;

subtypes:
    dirKacz - with general dirichlet boundary condition, Kaczalski membrane;

variations:
    possLin - linear Poisson problem with constant diffusion paramter;

Parameters order:

1. domain 2. model parameters 3. discretization parameters 4. numerical parameters 5. implementation parameters

'''

def crt_form_dirKacz_possLin(
    # 1. 
        mesh, mt, bcs, 
    # 2. 
        kappa, f, g = None, T = None, 
    # 3. 
        sigma = 10.0, p = 1,
    # 4.
        petsc_opt = {
            "ksp_type": "cg",
            "pc_type": "jacobi",
            "ksp_rtol": 1e-8,
        },
    # 5.
        verbalize = False
    ):
    """
    Builds and solves DG for:

        -∇·(∇u) = f  na Ω
        u = g           na ∂Ω

    ----------
    mesh - mesh
    mt - meshtags 2 for inner, not membrane 1, for membrane
    bcs - dirchlets boundary conditions
    kappa - difussion parameter
    f - flux function
    g - dirichlet boundary condition, None yields 0 dirichlet condition.
    T - transmission function
    sigma - penalty parameter for inner facets (DG)
    petsc_opt - options for linear solver
    p - degree of polynomials in DG space
    verbalize - printing additional informations

    returns solution uh
    """
    V = functionspace(mesh, ("DG", p))
    fdim = mesh.topology.dim - 1
    dS = Measure("dS", domain=mesh, subdomain_data=mt)

    u, v = TrialFunction(V), TestFunction(V)
    n = FacetNormal(mesh)
    h = CellDiameter(mesh)

    # form definition, search disctretizations.py for further definitions
    a = form_sipgKacz_poss(u, v, dS(2), dS(1), h, n, kappa, sigma, T)
    L = lhs_sipgKacz_poss(v, dS(2), dS(1), h, n, f, kappa, T, g, sigma)

    problem = LinearProblem(
        a, L, bcs=bcs,
        petsc_options=petsc_opt,
        petsc_options_prefix="sub",
    )

    uh = problem.solve()

    # add lifting of g to zero solution
    if g is not None:
        uh.x.array[:] += g.x.array

    if verbalize:
        print(f"max u : {uh.x.array.max():.6f}")
        print(f"NaN?  : {np.any(np.isnan(uh.x.array))}")

    return uh

