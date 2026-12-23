import numpy as np
import pyvista as pv
import os
from dolfinx.plot import vtk_mesh
from datetime import date
import matplotlib.pyplot as plt

"""
Naming: [action]_[obj]_[var]

actions:
    plt - plot;
    sav - save to asst/ (fname is a file name only, asst/ is found from this file's location);
objects:
    fun - function;
    sclr - scalar, usually error;
    fcts - facets;
    fig - current matplotlib figure;
    txt - lines of text (tables printed by tests);
variation:
    3d - warped in 3d;
    diff - plots difference;
    log - loglog plot;
    logCmp - loglog plot comparing several results;
    byTag - visualization by meshtags of facets;

Parameters order:

1. function 2. implementation parameters

"""

ASST = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "asst")


def sav_fig(fname):
    """
    Saves current matplotlib figure to asst/fname.
    """
    os.makedirs(ASST, exist_ok=True)
    plt.savefig(os.path.join(ASST, fname), dpi=200, bbox_inches="tight")


def sav_txt(lines, fname):
    """
    Saves lines (list of strings) to asst/fname, one per line.
    """
    os.makedirs(ASST, exist_ok=True)
    with open(os.path.join(ASST, fname), "w") as fl:
        fl.write("\n".join(lines) + "\n")

def plt_fun_3d(uh, factor=1.0, title=None, path=None):
    """
    Shows function in 3d warped. If off screen, saves figure with title.
    ------------
    uh     - Function(V)
    factor - float
    title  - string, filename (default: fun_plot_DD.MM.YYYY.png)
    path   - string, directory to save (default: current directory)
    """
    today = date.today().strftime("%d.%m.%Y")
    
    V = uh.function_space
    p = pv.Plotter(window_size=[800, 800])
    grid = pv.UnstructuredGrid(*vtk_mesh(V))
    grid.point_data["u"] = uh.x.array.real
    grid.set_active_scalars("u")
    warped = grid.warp_by_scalar("u", factor=factor)
    p.add_mesh(warped, show_edges=True)
    
    if title is None:
        title = f"fun_plot_{today}.png"
    
    save_path = os.path.join(path, title) if path is not None else title
    
    if pv.OFF_SCREEN:
        p.screenshot(save_path)
    else:
        p.show()
        if path is not None:
            p.screenshot(save_path)
    
def plt_fun_diff(uh1, uh2=None, absl=False, title=None):
    """
    Plots difference uh1 - uh2. 

    Parameters
    ----------
    uh1, uh2 - dolfinx.fem.Function
        functions from *the same* space. if uh2 = None, then plots flat uh1
    absl - bool 
        if True, takes absolute value
    """
    V = uh1.function_space

    # difference in dofs
    if uh2 is None:
        diff = uh1.x.array.real
    else:
        diff = uh1.x.array.real - uh2.x.array.real

    if absl:
        diff = abs(diff)

    p = pv.Plotter(window_size=[800, 800])
    grid = pv.UnstructuredGrid(*vtk_mesh(V))

    grid.point_data["diff"] = diff
    grid.set_active_scalars("diff")

    if pv.OFF_SCREEN:
        today = date.today().strftime("%d.%m.%Y")
        title = "fun_diff_plot" + today + ".png"
        p.screenshot(title)
    else:
        p.show()

def plt_sclr_log(param, res, title="Convergence", xlabel=r"$h^{-1}$", ylabel="Error", tempo=None, fname=None):
    """
    Plots scalar in log-log, usually error.

    Parameters
    ----------
    param - array-like
        parameter
    res - array-like
        result of tests, usually error.
    tempo - float | None
        slope of reference line param**tempo, drawn through the first point of res.
    fname - string | None
        if given, figure is saved to asst/fname
    """
    param = np.asarray(param, dtype=float)
    plt.figure()
    plt.loglog(param, res, marker='o')
    if tempo is not None:
        plt.loglog(param, res[0] * (param / param[0])**tempo, linestyle='--', c='k')
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.title(title)
    plt.grid(True, which="both", linestyle="--", linewidth=0.5)
    if fname is not None:
        sav_fig(fname)
    plt.show()

def plt_sclr_logCmp(param, ress, labels, title="Convergence", xlabel=r"$h^{-1}$", ylabel="Error", tempo=None, fname=None):
    """
    Plots several scalars in one log-log figure, usually errors to compare.

    Parameters
    ----------
    param - array-like
        parameter
    ress - list of array-like
        results of tests, usually errors, one per curve.
    labels - list of strings
        legend labels, one per curve.
    tempo - float | None
        slope of reference line param**tempo, drawn through the first point of ress[0].
    fname - string | None
        if given, figure is saved to asst/fname
    """
    param = np.asarray(param, dtype=float)
    plt.figure()
    for res, label in zip(ress, labels):
        plt.loglog(param, res, marker='o', label=label)
    if tempo is not None:
        plt.loglog(param, ress[0][0] * (param / param[0])**tempo, linestyle='--', c='k', label=f"$h^{{{-tempo:g}}}$")
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.title(title)
    plt.legend()
    plt.grid(True, which="both", linestyle="--", linewidth=0.5)
    if fname is not None:
        sav_fig(fname)
    plt.show()

def plt_sclr(param, res, title="Convergence", xlabel="h", ylabel="Error", tempo=None):
    """
    Plots scalar in log-log.

    Parameters
    ----------
    param - array-like
        parameter
    res - array-like
        error
    """
    plt.figure()
    plt.plot(param, res)
    if tempo is not None:
        plt.plot(param, res[0] * (np.asarray(param, dtype=float) / param[0])**tempo, linestyle='--', c='k')
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.title(title)
    plt.grid(True, which="both", linestyle="--", linewidth=0.5)
    plt.show()    

def plt_fcts_byTag(mesh, mt, fname=None):
    '''
        Plots facets in mesh, tagged by meshtags mt.
        ----------
        mesh - mesh
        mt - meshtags
            For facets, one dimension lower than mesh dim.
        fname - string | None
            if given, screenshot is saved to asst/fname when the window is closed
    '''
    fdim = mesh.topology.dim - 1
    # create facet geometry for plotting

    topology, cell_types, geometry = vtk_mesh(mesh, fdim)
    grid = pv.UnstructuredGrid(topology, cell_types, geometry)

    # init all facets as -1
    tags = np.zeros(grid.n_cells, dtype=np.int32)

    # mt.indices = facet indices
    tags[mt.indices] = mt.values

    grid.cell_data["tag"] = tags

    plotter = pv.Plotter()
    plotter.add_mesh(grid, scalars="tag", show_edges=True, cmap="viridis", categories=True)
    plotter.view_xy()
    if fname is not None:
        os.makedirs(ASST, exist_ok=True)
    plotter.show(screenshot=None if fname is None else os.path.join(ASST, fname))
