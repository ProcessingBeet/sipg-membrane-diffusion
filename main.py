
from dolfinx.fem import Function, functionspace
from dolfinx.fem import Expression
import numpy as np

from assembler import * 
from topology import *
from visualization import *

def f_fun(x):
    values = 1 + x[0] - x[0]
    return values

def kappa_fun(x):
    values = 1 + x[0] - x[0]
    return values    

def main():
    # topology, functionspace
    mesh = crt_msh_sqre(10, 10)
    V = functionspace(mesh, ("DG", 1))
    mt = tag_msh_sqre_mdle(mesh); bcs = bcs_msh_sqre(V)

    # functions
    f = Function(V); kappa = Function(V)
    f.interpolate(f_fun); kappa.interpolate(kappa_fun)

    uh = crt_form_dirKacz_possLin(mesh, mt, bcs, kappa, f, verbalize=True)

    print(f.x.array)

    plot_solution_flat(uh)
    plot_solution_warped(uh, factor=1.0)

if __name__ == "__main__":
    main()
