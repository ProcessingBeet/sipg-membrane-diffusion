import numpy as np
from mpi4py import MPI
from dolfinx import default_scalar_type
from dolfinx.mesh import (
    create_unit_square,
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
    incl - include smaller square inside bigger one [0,1]x[0,1]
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

def tag_msh_sqre_incl(mesh, a=0.25, b=0.75):
    """
    Tags facets of mesh (Omega_1 = [a,b]^2 compartment, Omega_0 the rest):
      1 - membrane Gamma_i = ∂Omega_1, facets E_i
      2 - other interior facets, E_h^0 - E_i
      exterior facets (∂Ω) are left untagged, use ds without subdomain_data
    Requires a, b to fall exactly on mesh gridlines (e.g. h_inv % 4 == 0
    for a=0.25, b=0.75) or facets on the interface will be missed.
    """
    fdim = mesh.topology.dim - 1
    edge_to_vertex = mesh.topology.connectivity(fdim, 0)
    coords = mesh.geometry.x
    nmbr_facets = mesh.topology.index_map(fdim).size_local
    tags_array = np.zeros(nmbr_facets, dtype=np.int32)

    tol = 1e-10
    for i in range(nmbr_facets):
        verts = edge_to_vertex.links(i)
        xs = coords[verts, 0]; ys = coords[verts, 1]
        x_mid = 0.5 * (xs[0] + xs[1]); y_mid = 0.5 * (ys[0] + ys[1])

        on_ext = (
            np.isclose(x_mid, 0) or np.isclose(x_mid, 1)
            or np.isclose(y_mid, 0) or np.isclose(y_mid, 1)
        )

        # facet lies on one of the 4 edges of the inner square [a,b]^2
        on_vert_edge = (np.isclose(x_mid, a) or np.isclose(x_mid, b)) and (a - tol <= y_mid <= b + tol)
        on_horz_edge = (np.isclose(y_mid, a) or np.isclose(y_mid, b)) and (a - tol <= x_mid <= b + tol)
        on_incl = (on_vert_edge or on_horz_edge) and not on_ext

        if on_ext:
            tags_array[i] = 0
        elif on_incl:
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