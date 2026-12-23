import numpy as np
import basix
from mpi4py import MPI
from collections import deque
from ufl import Measure, FacetArea, FacetNormal, inner, grad, jump, avg
from dolfinx.fem import assemble_scalar, form, Expression
from dolfinx.mesh import meshtags

''' 
For integrating with respect to diffrent norms, etc.

Naming: [action]_[obj]_[subtype_obj]_[var]

actions:
    norm - calculate norm,
    trim - trim membrane from measure,
    crt - create
obj:
    fun - function,
    meas - measure,
    form - ufl form

subtypes:
    L2 - L2 norm,
    Lp - Lp norm,
    Lmax - Lmax norm,
    normSipg / sipg - ||.||_sipg and ||.||_* norms, split into components

variations:
    cmps - separately every component of the norm
    mt - by meshtagged facets
    lay - how many layers should be removed
    pts - evaluated at points inside cells

Parameters order:

1. domain & domain-dependend obj 2. model parameters 3. discretization parameters 4. numerical parameters 5. implementation parameters

'''

def norm_fun_Lmax(uh):
    return max(abs(uh.x.array))

def norm_fun_Lmax_pts(uh, mesh, n_lat=10):
    """
    Calculates Lmax norm as max of abs over lattice points strictly inside cells.
    Points on cell boundary are skipped, so piecewise expressions (conditional)
    are always evaluated on the correct side of the membrane.

    ----------
    uh - function or ufl expression on mesh
    mesh - mesh on which you calculate norm
    n_lat - lattice size in each cell, (n_lat-1)(n_lat-2)/2 interior points on triangle

    returns float
    """
    pts = basix.create_lattice(mesh.basix_cell(), n_lat, basix.LatticeType.equispaced, False)
    cells = np.arange(mesh.topology.index_map(mesh.topology.dim).size_local, dtype=np.int32)
    vals = Expression(uh, pts).eval(mesh, cells)
    return mesh.comm.allreduce(np.max(np.abs(vals)), op=MPI.MAX)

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

def norm_fun_Lp(uh, mesh, p=2, dx=None):
    """
    Calculates Lp norm of a function

    ----------
    uh - function on mesh
    mesh - mesh on which you calculate norm
    p - type of norm
    dx - measure with respect to which you want to calculate stuff, if None standard volume measure is taken (optional)

    returns float
    """
    if dx is None:
        dx = Measure("dx", domain=mesh, metadata={"quadrature_degree": 6})
    errp = assemble_scalar(form(abs(uh) ** p * dx))
    return np.power(errp, 1 / p)


def crt_form_normSipg_cmps(u, v, mesh, mt, T, eta, qdeg=None):
    """
    Components of ||.||_sipg and ||.||_* (thesis, Def. 8 and 9) as ufl forms, h_e = facet length.
    For u = v = e gives squares of the components, for trial / test functions gives matrices.

        ||e||_sipg^2 = grad + jmp + mem,   ||e||_*^2 = ||e||_sipg^2 + avg,
        B_sipg(e, e) = ||e||_sipg^2 + cons   (eta = sigma = gamma in the forms)

    ----------
    u, v - functions, ufl expressions or trial / test functions
    mesh - mesh
    mt - meshtags
        1 for the membrane (E_i), 2 for other interior facets; exterior facets untagged
    T - Function(V*)
        transmission coefficient, T = 1 / eps_e
    eta - float
        penalty parameter (eta = 1 gives the penalty part alone)
    qdeg - int | None
        quadrature degree, None lets UFL estimate it

    returns dict of ufl forms: grad, jmp, mem, avg, cons
    """
    md = {} if qdeg is None else {"quadrature_degree": qdeg}
    dx = Measure("dx", domain=mesh, metadata=md)
    dS = Measure("dS", domain=mesh, subdomain_data=mt, metadata=md)
    ds = Measure("ds", domain=mesh, metadata=md)
    he = FacetArea(mesh); n = FacetNormal(mesh)

    return {
        # broken gradient
        "grad": inner(grad(u), grad(v)) * dx,
        # penalty on E_h without membrane, exterior facets included ([v] = v n there)
        "jmp": eta / avg(he) * inner(jump(u, n), jump(v, n)) * dS(2) + eta / he * u * v * ds,
        # membrane
        "mem": T('+') * inner(jump(u, n), jump(v, n)) * dS(1),
        # traces of gradient, only in ||.||_* ({grad v} = grad v on exterior facets)
        "avg": avg(he) * inner(avg(grad(u)), avg(grad(v))) * dS(2) + he * inner(grad(u), grad(v)) * ds,
        # consistency terms of B_sipg
        "cons": - (inner(jump(u, n), avg(grad(v))) + inner(avg(grad(u)), jump(v, n))) * dS(2)
                - (u * inner(grad(v), n) + v * inner(grad(u), n)) * ds,
    }

def norm_fun_sipg_cmps(e, mesh, mt, T, eta, qdeg=None):
    """
    ||e||_sipg, ||e||_* and sqrt(B_sipg(e, e)) with squares of every component.

    ----------
    e - function or ufl expression (e.g. u_ex - uh)
    mesh, mt, T, eta, qdeg - as in crt_form_normSipg_cmps

    returns dict: squares of components (grad, jmp, mem, avg, cons) and norms sipg, star, B
        B is nan when B_sipg(e, e) < 0 (possible for e outside V_h or eta below threshold)
    """
    frms = crt_form_normSipg_cmps(e, e, mesh, mt, T, eta, qdeg)
    res = {k: mesh.comm.allreduce(assemble_scalar(form(F)), op=MPI.SUM) for k, F in frms.items()}
    sipg2 = res["grad"] + res["jmp"] + res["mem"]
    res["sipg"] = np.sqrt(sipg2)
    res["star"] = np.sqrt(sipg2 + res["avg"])
    res["B"] = np.sqrt(sipg2 + res["cons"]) if sipg2 + res["cons"] >= 0 else np.nan
    return res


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


def trim_meas_mt_lay(mesh, facet_tags, tag, layers=1, marker=1):
    """
    Return a dx measure over cells at least `layers` cell-layers away
    from facets with the given tag.

    Parameters
    ----------
    mesh : dolfinx.mesh.Mesh
    facet_tags : dolfinx.mesh.MeshTags
        Facet tags (dim = tdim - 1).
    tag : int
        Facet tag identifying the interface.
    layers : int, optional
        Number of adjacent cell layers to exclude (default: 1).
    marker : int, optional
        Marker used internally for the returned measure.

    Returns
    -------
    dx_far : ufl.Measure
        Measure over the remaining ("far") cells.
    far_cell_tags : dolfinx.mesh.MeshTags
        Cell tags backing dx_far.
    """
    tdim = mesh.topology.dim
    fdim = tdim - 1

    interface_facets = facet_tags.find(tag)

    mesh.topology.create_connectivity(fdim, tdim)
    mesh.topology.create_connectivity(tdim, fdim)

    facet_to_cell = mesh.topology.connectivity(fdim, tdim)
    cell_to_facet = mesh.topology.connectivity(tdim, fdim)

    # Initial layer: cells touching tagged facets
    excluded = set()
    frontier = deque()

    for facet in interface_facets:
        for cell in facet_to_cell.links(facet):
            if cell not in excluded:
                excluded.add(cell)
                frontier.append((cell, 1))

    # Expand through neighbouring cells
    while frontier:
        cell, depth = frontier.popleft()

        if depth >= layers:
            continue

        for facet in cell_to_facet.links(cell):
            for neigh in facet_to_cell.links(facet):
                if neigh not in excluded:
                    excluded.add(neigh)
                    frontier.append((neigh, depth + 1))

    excluded = np.array(sorted(excluded), dtype=np.int32)

    n_cells = mesh.topology.index_map(tdim).size_local
    far_cells = np.setdiff1d(np.arange(n_cells, dtype=np.int32), excluded)

    far_cell_tags = meshtags(
        mesh,
        tdim,
        far_cells,
        np.full(len(far_cells), marker, dtype=np.int32),
    )

    dx_far = Measure(
        "dx",
        domain=mesh,
        subdomain_data=far_cell_tags,
    )(marker)

    return dx_far, far_cell_tags
