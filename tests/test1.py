
from dolfinx.fem import Function, functionspace
from dolfinx.fem import Expression
import numpy as np

from src.assembler import * 
from src.topology import *
from src.visualization import *

def f_fun(x):
    values = np.sin(3 * x[0]) * np.cos(5 * x[1]) * np.exp(-((x[0]-0.5)**2 + (x[1]-0.5)**2))
    return values

def kpa_fun(x):
    values = 0.1 + x[0] - x[0]
    return values    

def test1():
    # topology, functionspace
    mesh = crt_msh_sqre(10, 10)
    V = functionspace(mesh, ("DG", 2))
    mt = tag_msh_sqre_mdle(mesh); bcs = bcs_msh_sqre(V)

    # functions
    f = Function(V); kpa = Function(V)
    f.interpolate(f_fun); kpa.interpolate(kpa_fun)

    for sgma in range(2, 20):
        sgma = sgma * 10.0
        uh = crt_form_dirKacz_possLin_sqreMemMid(mesh, mt, bcs, kpa, f, p=2, sgma=sgma)
        title = "test1, sgma=" + str(sgma) + '.png'
        plt_fun_3d(uh, factor=1.0)

if __name__ == "__main__":
    test1()
