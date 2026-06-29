import numpy as np
from ufl import SpatialCoordinate, Measure
from dolfinx.fem import assemble_scalar, form
from dolfinx.mesh import meshtags

''' 
For integrating with respect to diffrent norms, etc.

Naming: [action]_[obj]_[subtype_obj]_[var]

actions:
    norm - calculate norm,
    trim - trim membrane from measure 
obj:
    fun - function,
    meas - measure

subtypes:
    L2 - L2 norm,
    Lmax - Lmax norm

variations:
    mt - by meshtagged facets

Parameters order:

1. domain & domain-dependend obj 2. model parameters 3. discretization parameters 4. numerical parameters 5. implementation parameters

'''

def norm_fun_Lmax(uh):
    return max(abs(uh.x.array))

def norm_fun_L2(uh, mesh, dx=None):
    """
    Calculates L2 norm of a function

    ----------
    uh - function on mesh
    mesh - mesh on which you calculate norm
    dx - measure with respect to which you want to calculate stuff, if None standard volume measure is taken (optional)

    returns float
    """
    if dx is None:
        dx = Measure("dx", domain=mesh, metadata={"quadrature_degree": 6})
    err2 = assemble_scalar(form((uh) ** 2 * dx))
    return np.sqrt(err2)


def trim_meas_mt(mesh, facet_tags, tag, marker=1):
    """
    Return a dx measure over cells not adjacent to facets with the given tag.
 
    ----------
    mesh : dolfinx.mesh.Mesh
    facet_tags : dolfinx.mesh.MeshTags
        facet tags (dim = tdim - 1) containing the interface of interest.
    tag : int
        tag value identifying the facets whose adjacent cell layer is excluded.
    marker : int, optional
        subdomain id used internally for the returned measure (default 1).
 
    Returns
    -------
    dx_far : ufl.Measure
        dx measure already restricted to the "far" cells, e.g.:
            error_form = fem.form((u_h - u_exact)**2 * dx_far)
    far_cell_tags : dolfinx.mesh.MeshTags
        Tags backing dx_far; useful for export/visualization or reuse.
 
    Notes
    -----
    Excludes one layer of cells on both sides of the tagged facets (an
    interior facet has two adjacent cells). To exclude only one side,
    filter the result against subdomain cell_tags before building
    far_cell_tags.
    """
    tdim = mesh.topology.dim
    fdim = tdim - 1
 
    interface_facets = facet_tags.find(tag)
 
    mesh.topology.create_connectivity(fdim, tdim)
    facet_to_cell = mesh.topology.connectivity(fdim, tdim)
 
    near_cells = set()
    for f in interface_facets:
        near_cells.update(facet_to_cell.links(f))
    near_cells = np.array(sorted(near_cells), dtype=np.int32)
 
    n_cells = mesh.topology.index_map(tdim).size_local
    far_cells = np.setdiff1d(np.arange(n_cells, dtype=np.int32), near_cells)
 
    far_cell_tags = meshtags(
        mesh, tdim, far_cells, np.full(len(far_cells), marker, dtype=np.int32)
    )
    dx_far = Measure("dx", domain=mesh, subdomain_data=far_cell_tags)(marker)
 
    return dx_far, far_cell_tags
