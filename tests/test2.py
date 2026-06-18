
from dolfinx.fem import Function, functionspace
from dolfinx.fem import Expression
import numpy as np

from src.assembler import * 
from src.topology import *
from src.visualization import *
from src.postprocess import * 

def f_fun(x):
    values = np.sin(3 * x[0]) * np.cos(5 * x[1]) * np.exp(-((x[0]-0.5)**2 + (x[1]-0.5)**2))
    return values

def kpa_fun(x):
    values = 0.1 + x[0] - x[0]
    return values    

def test2(n_max):
    # topology, functionspace
    mesh = crt_msh_sqre(10, 10)
    V = functionspace(mesh, ("DG", 2))
    mt = tag_msh_sqre_mdle(mesh); bcs = bcs_msh_sqre(V)

    # functions
    f = Function(V); kpa = Function(V)
    f.interpolate(f_fun); kpa.interpolate(kpa_fun)

    max_val = []; sgmas = []
    ratio = n_max // 10

    for sgma in range(2, n_max):
        if sgma % ratio == 0:
            print(f"{sgma/n_max*100}% done")
        sgma = sgma * 2.0
        sgmas.append(sgma)
        uh = crt_form_dirKacz_possLin_sqreMemMid(mesh, mt, bcs, kpa, f, p=2, sgma=sgma)
        max_val.append(norm_fun_Lmax(uh))
    return sgmas, max_val

if __name__ == "__main__":
    n_max = 300
    sgmas, res = test2(n_max)
    plt_sclr_log(sgmas, res, title="uh Lmax of sigma")
    
