import numpy as np
from ufl import SpatialCoordinate, Measure
from dolfinx.fem import assemble_scalar, form

''' 
For integrating with respect to diffrent norms, etc.

Naming: [action]_[obj]_[subtype_obj]_[var]

actions:
    norm - calculate norm,
obj:
    fun - function,

subtypes:
    L2 - L2 norm,
    Lmax - Lmax norm

variations:

Parameters order:

1. domain & domain-dependend obj 2. model parameters 3. discretization parameters 4. numerical parameters 5. implementation parameters

'''

def norm_fun_Lmax(uh):
    return max(abs(uh.x.array))

def norm_fun_L2(uh, mesh):
    dx = Measure("dx", domain=mesh, metadata={"quadrature_degree": 6})
    err2 = assemble_scalar(form((uh) ** 2 * dx))
    return np.sqrt(err2)