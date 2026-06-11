"""
visualization.py – wizualizacja siatki, poddziedzin i rozwiązania przez pv.
"""

import numpy as np
import pyvista as pv
from dolfinx.mesh import locate_entities
from dolfinx.plot import vtk_mesh
import matplotlib.pyplot as plt



def plot_subdomains(mesh):
    """
    Wyświetla siatkę z oznaczonymi poddziedzinami
    (dół y ≤ 0.5 → marker=1, góra y ≥ 0.5 → marker=2).
    """
    tdim = mesh.topology.dim
    num_cells_local = mesh.topology.index_map(tdim).size_local

    cells_0 = locate_entities(mesh, tdim, lambda x: x[1] <= 0.5 + 1e-10)
    cells_1 = locate_entities(mesh, tdim, lambda x: x[1] >= 0.5 - 1e-10)
    cells_0 = cells_0[cells_0 < num_cells_local]
    cells_1 = cells_1[cells_1 < num_cells_local]

    marker = np.zeros(num_cells_local, dtype=np.int32)
    marker[cells_0] = 1
    marker[cells_1] = 2

    mesh.topology.create_connectivity(tdim, tdim)
    topology, cell_types, x = vtk_mesh(
        mesh, tdim, np.arange(num_cells_local, dtype=np.int32)
    )

    p = pv.Plotter(window_size=[800, 800])
    grid = pv.UnstructuredGrid(topology, cell_types, x)
    grid.cell_data["Marker"] = marker
    grid.set_active_scalars("Marker")
    p.add_mesh(grid, show_edges=True)

    if pv.OFF_SCREEN:
        p.screenshot("subdomains.png")
    else:
        p.show()


def plot_solution_flat(uh):
    """Wyświetla rozwiązanie uh jako mapę kolorów (widok z góry)."""
    from dolfinx.fem import FunctionSpace  # noqa – tylko typ

    V = uh.function_space
    mesh = V.mesh

    p = pv.Plotter(window_size=[800, 800])
    grid = pv.UnstructuredGrid(*vtk_mesh(V))
    grid.point_data["u"] = uh.x.array.real
    grid.set_active_scalars("u")
    p.add_mesh(grid, show_edges=True)

    if pv.OFF_SCREEN:
        p.screenshot("solution_flat.png")
    else:
        p.show()


def plot_solution_warped(uh, factor: float = 1.0):
    """Wyświetla rozwiązanie uh jako powierzchnię 3-D (warp by scalar)."""
    V = uh.function_space

    p = pv.Plotter(window_size=[800, 800])
    grid = pv.UnstructuredGrid(*vtk_mesh(V))
    grid.point_data["u"] = uh.x.array.real
    grid.set_active_scalars("u")
    warped = grid.warp_by_scalar("u", factor=factor)
    p.add_mesh(warped, show_edges=True)

    if pv.OFF_SCREEN:
        p.screenshot("solution_warped.png")
    else:
        p.show()
    
def plot_solution_difference(uh1, uh2, warp=False, factor=1.0, absl=False):
    """
    Wizualizuje różnicę: uh1 - uh2.

    Parameters
    ----------
    uh1, uh2 : dolfinx.fem.Function
        Funkcje z tej samej przestrzeni V.
    warp : bool
        Jeśli True, stosuje warp_by_scalar.
    factor : float
        Skala deformacji (dla warp).
    """
    V = uh1.function_space
    mesh = V.mesh

    # różnica (lokalnie w DOF)
    diff = uh1.x.array.real - uh2.x.array.real

    if absl:
        diff = abs(diff)

    p = pv.Plotter(window_size=[800, 800])
    grid = pv.UnstructuredGrid(*vtk_mesh(V))

    grid.point_data["diff"] = diff
    grid.set_active_scalars("diff")

    if warp:
        warped = grid.warp_by_scalar("diff", factor=factor)
        p.add_mesh(warped, show_edges=True)
    else:
        p.add_mesh(grid, show_edges=True)

    if pv.OFF_SCREEN:
        p.screenshot("solution_difference.png")
    else:
        p.show()

def plot_convergence(hs, errors, title="Convergence", xlabel="h", ylabel="Error", tempo=None):
    """
    Rysuje wykres zbieżności w skali log-log.

    Parameters
    ----------
    hs : array-like
        Rozmiary siatki (h).
    errors : array-like
        Błędy (np. L2).
    """
    plt.figure()
    plt.loglog(hs, errors, marker='o')
    if tempo is not None:
        plt.loglog(hs, hs**(tempo), marker='o', c='r')
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.title(title)
    plt.grid(True, which="both", linestyle="--", linewidth=0.5)
    plt.show()

def plot_facets_by_tag(mesh, mt):
    fdim = mesh.topology.dim - 1

    # create facet geometry for plotting
    tdim = mesh.topology.dim

    topology, cell_types, geometry = vtk_mesh(mesh, fdim)
    grid = pv.UnstructuredGrid(topology, cell_types, geometry)

    # init all facets as -1
    tags = -np.ones(grid.n_cells, dtype=np.int32)

    # mt.indices = facet indices
    tags[mt.indices] = mt.values

    grid.cell_data["tag"] = tags

    plotter = pv.Plotter()
    plotter.add_mesh(grid, scalars="tag", show_edges=True, cmap="viridis")
    plotter.show()
