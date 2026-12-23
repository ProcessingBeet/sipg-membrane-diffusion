from dolfinx.fem import functionspace
from src.assembler import *
from src.topology import *
from src.visualization import *
from src.postprocess import *


def set_domain_and_functions(h_inv, p):
    mesh = crt_msh_sqre(h_inv, h_inv)
    V = functionspace(mesh, ("DG", p))
    mt = tag_msh_sqre_incl(mesh)

    return mesh, V, mt

if __name__ == '__main__':
    # h_inv % 4 == 0, otherwise there are no mesh vertices at 0.25, 0.75 and tagging misses the membrane
    p = 1; h_inv = 16
    mesh, V, mt = set_domain_and_functions(h_inv, p)
    plt_fcts_byTag(mesh, mt, fname="plt_tags_memSqre.png")
