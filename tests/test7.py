from dolfinx.fem import Function, functionspace, Expression
import numpy as np
import ufl
from ufl import SpatialCoordinate, div, grad, conditional, gt, le
# for functions
from ufl import exp, sin, cos, pi
from src.assembler import *
from src.topology import *
from src.visualization import *
from src.postprocess import *


def set_domain_and_functions(h_inv, p):
    mesh = crt_msh_sqre(h_inv, h_inv)
    V = functionspace(mesh, ("DG", p))
    mt = tag_msh_sqre_incl(mesh)
    bcs = bcs_msh_sqre(V)
    x = SpatialCoordinate(mesh)

    return mesh, V, mt

if __name__ == '__main__':
    p = 1; n_max = 10
    for i in range(2,n_max):
        mesh, V, mt  = set_domain_and_functions(10*i, p)
        plt_fcts_byTag(mesh, mt)