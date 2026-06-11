import numpy as np
from mpi4py import MPI
from dolfinx import default_scalar_type
from dolfinx.mesh import (
    create_unit_square,
    locate_entities,
    meshtags,
    CellType,
)

from dolfinx.fem import (
    locate_dofs_geometrical, dirichletbc
)

''' 
For defining topology, tags, facets etc.

Naming: [action]_[obj]_[subtype_obj]_[var]

actions:
    crt - create,
    tag - tag,

obj:
    mesh - msh,

subtypes:
    sqre - square,

variations:
    mdle - make tag in the middle of square,
'''

def crt_msh_sqre(nx = 8, ny = 8):
    """
    Produces mesh for unit square.

    ----------
    nx - number of elements in Ox,
    ny - number of elements in Oy.

    returns mesh
    """
    mesh = create_unit_square(MPI.COMM_WORLD, nx, ny, CellType.triangle)
    tdim = mesh.topology.dim
    fdim = tdim - 1

    mesh.topology.create_entities(fdim) # make entities for facets 
    mesh.topology.create_connectivity(tdim, fdim) # create conections between simplexes and facets 
    mesh.topology.create_connectivity(fdim, tdim) # and facets - simplexes
    mesh.topology.create_connectivity(fdim, 0) # also facets - points

    return mesh

def tag_msh_sqre_mdle(mesh):
    """
    Tags facets of mesh:
      0 - exterior 
      1 - middle interfaces (y ≈ 0.5, interior)
      2 - other
    --------------
    mesh - mesh.

    returns meshtags
    """
    fdim = mesh.topology.dim - 1
    edge_to_vertex = mesh.topology.connectivity(fdim, 0) # fetch points 
    coords = mesh.geometry.x

    nmbr_facets = mesh.topology.index_map(fdim).size_local
    tags_array = np.zeros(nmbr_facets, dtype=np.int32)

    for i in range(nmbr_facets):
        verts = edge_to_vertex.links(i)
        xs = coords[verts, 0]; ys = coords[verts, 1]
        x_mid = 0.5 * (xs[0] + xs[1]) ; y_mid = 0.5 * (ys[0] + ys[1]) # check if middle point is close to y = 0.5

        on_mid = np.isclose(y_mid, 0.5)

        on_ext = (
            np.isclose(x_mid, 0) or np.isclose(x_mid, 1)
            or np.isclose(y_mid, 0) or np.isclose(y_mid, 1)
        ) and not on_mid

        if on_ext:
            tags_array[i] = 0
        elif on_mid:
            tags_array[i] = 1
        else:
            tags_array[i] = 2

    interior_indices = np.where(tags_array > 0)[0].astype(np.int32)
    mt = meshtags(mesh, fdim, interior_indices, tags_array[interior_indices])

    return mt

def bcs_msh_sqre(V):

    # Dirichlet 0 for square, g is considered in form in L.
    def is_boundary(x):
        return (
            np.isclose(x[0], 0) | np.isclose(x[0], 1)
            | np.isclose(x[1], 0) | np.isclose(x[1], 1)
        )

    dofs = locate_dofs_geometrical(V, is_boundary); bcs  = [dirichletbc(default_scalar_type(0), dofs, V)]
    return bcs